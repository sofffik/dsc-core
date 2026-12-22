"""Matrix SGD updates for the stock single-device GPT-2 language model."""
from contextlib import contextmanager

import torch


def _autocast():
    return torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda")


def _projections(model, allow_training=False, allow_bf16=False):
    from transformers import GPT2LMHeadModel
    from transformers.pytorch_utils import Conv1D

    if type(model) is not GPT2LMHeadModel or model.config.add_cross_attention:
        raise ValueError("direct requires a stock GPT2LMHeadModel without cross attention")
    if not allow_training and (any(m.training for m in model.modules()) or model.is_gradient_checkpointing):
        raise ValueError("direct requires eval mode without gradient checkpointing")
    if _autocast():
        raise ValueError("direct does not support autocast")
    devices = {p.device for p in model.parameters()}
    if (len(devices) != 1 or next(iter(devices)).type not in ("cpu", "cuda")
            or any(not p.requires_grad or p.dtype not in (torch.float32, torch.float64)
                   + ((torch.bfloat16,) if allow_bf16 else ()) for p in model.parameters())
            or len({p.dtype for p in model.parameters()}) != 1):
        raise ValueError("direct requires fully trainable float32 or float64 parameters "
                         "on one CPU or CUDA device")
    head, embedding = model.lm_head, model.transformer.wte
    if (type(head) is not torch.nn.Linear or type(embedding) is not torch.nn.Embedding
            or head.weight is not embedding.weight or embedding.padding_idx is not None
            or embedding.scale_grad_by_freq or embedding.max_norm is not None):
        raise ValueError("direct requires the original tied GPT-2 embedding and output weights")
    layers = [m for block in model.transformer.h for m in
              (block.attn.c_attn, block.attn.c_proj, block.mlp.c_fc, block.mlp.c_proj)]
    if (any(type(m) is not Conv1D for m in layers)
            or len({id(m.weight) for m in [*layers, head]}) != len(layers) + 1):
        raise ValueError("direct requires the original GPT-2 projections")
    return layers, head, embedding


@contextmanager
def _direct_step(model, lr, *, direct_head=True):
    """Apply SGD after backward, retaining the two factors of each matrix gradient.

    For Y = X W, dW = X.T @ dY. Autograd still computes dX, bias and
    normalization gradients. Only the materialization of dense dW is skipped.
    """
    layers, head, embedding = _projections(model)
    # Consume the large vocabulary gradient first so it can be freed early.
    # The benchmark can leave the tied weight to ordinary autograd + SGD.
    matrices = [head, *layers] if direct_head else layers
    captured = [*matrices, embedding] if direct_head else matrices
    handles = []
    pending = {}

    def capture(module, inputs, output):
        if not torch.is_grad_enabled():
            return
        if _autocast():
            raise ValueError("direct does not support autocast")
        # The input and output weights are one parameter. Collect dEmbedding
        # from its output, then add its contribution to the same weight.
        if module is embedding:
            output = output.detach().requires_grad_(True)
        x = inputs[0].detach()

        def save(grad):
            nonlocal x
            if module in pending or x is None:
                raise RuntimeError("direct expects one forward per update")
            pending[module] = (x, grad.detach().flatten(0, 1))
            # An output hook can outlive the backward pass through the loss.
            x = None

        output.register_hook(save)
        return output

    @torch.no_grad()
    def apply():
        if len(pending) != len(captured):
            raise RuntimeError("incomplete GPT-2 backward pass")
        if direct_head:
            # Reduce repeated IDs before touching the embedding matrix.
            ids, grad = pending.pop(embedding)
            unique, indices = torch.unique(ids.reshape(-1), return_inverse=True)
            contributions = grad.new_zeros((len(unique), grad.shape[1]))
            contributions.index_add_(0, indices, grad)
        for layer in matrices:
            x, dy = pending.pop(layer)
            x = x.flatten(0, 1)
            # HF Conv1D stores [in, out]. The LM head stores [out, in].
            left, right = (dy.T, x) if layer is head else (x.T, dy)
            layer.weight.addmm_(left, right, alpha=-lr)
            del x, dy, left, right
        if direct_head:
            embedding.weight.index_add_(0, unique, contributions, alpha=-lr)
        for p in model.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-lr)

    def step(loss):
        try:
            loss.backward()
            apply()
        finally:
            pending.clear()
            model.zero_grad(set_to_none=True)

    model.zero_grad(set_to_none=True)
    try:
        for layer in matrices:
            layer.weight.requires_grad_(False)
        for layer in captured:
            handles.append(layer.register_forward_hook(capture))
        yield step
    finally:
        for handle in handles:
            handle.remove()
        for layer in matrices:
            layer.weight.requires_grad_(True)
        pending.clear()
        model.zero_grad(set_to_none=True)


_SR_BLOCK = 1 << 24  # elements rounded at a time: bounds the fp32 / random-bits temporaries


def _round_into(dest, value, generator=None):
    """Write fp32 `value` into `dest`. bfloat16 rounds stochastically (unbiased: E[result] = value): add 16 random
    low bits to the fp32 pattern and truncate. Other dtypes copy."""
    if dest.dtype != torch.bfloat16:
        dest.copy_(value)
        return
    bits = value.contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, device=bits.device, generator=generator)
    dest.copy_(((bits + noise) & -65536).view(torch.float32))  # low 16 bits are zero: the cast is exact


@torch.no_grad()
def _sr_addmm_(weight, left, right, alpha):
    """weight += alpha * left @ right, rounded stochastically when weight is bfloat16 (row blocks)."""
    if weight.dtype != torch.bfloat16:
        weight.addmm_(left, right, alpha=alpha)
        return
    rows = max(1, _SR_BLOCK // weight.shape[1])
    for r in range(0, weight.shape[0], rows):
        part = weight[r:r + rows]
        value = torch.addmm(part.float(), left[r:r + rows].float(), right.float(), alpha=alpha)
        _round_into(part, value)


@torch.no_grad()
def _sr_add_(weight, delta, alpha):
    """weight += alpha * delta (any shape), stochastic rounding for bfloat16."""
    if weight.dtype != torch.bfloat16:
        weight.add_(delta, alpha=alpha)
        return
    flat, d = weight.view(-1), delta.reshape(-1)
    for r in range(0, flat.numel(), _SR_BLOCK):
        part = flat[r:r + _SR_BLOCK]
        _round_into(part, part.float().add_(d[r:r + _SR_BLOCK].float(), alpha=alpha))


class _Tap(torch.autograd.Function):
    """Identity on a projection output. Saves the projection input like any autograd node, so gradient
    checkpointing frees and recomputes it, and hands (input, output gradient) to the projection's queue."""

    @staticmethod
    def forward(ctx, y, x, queue):
        ctx.save_for_backward(x)
        ctx.queue = queue
        return y.view_as(y)

    @staticmethod
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        ctx.queue(x, dy)
        return dy, None, None


class _Gate(torch.autograd.Function):
    """Identity on a projection input. Its backward runs once the projection's input gradient exists,
    that is, once the old weight is no longer needed by this backward pass."""

    @staticmethod
    def forward(ctx, x, done):
        ctx.done = done
        return x.view_as(x)

    @staticmethod
    def backward(ctx, dx):
        ctx.done()
        return dx, None


@contextmanager
def _stream_step(model, lr):
    """Exact plain SGD that updates each GPT-2 matrix as soon as backward has finished with it.

    For Y = X W the update is W -= lr X^T dY, applied right after dX = dY W^T is computed, so at most the
    factors of the projections in flight are held and no dense matrix gradient is built. The tied
    embedding/output weight gets its head part after the head's input gradient and its embedding rows at the
    end. Works with gradient checkpointing and with a projection called several times per step (for example a
    chunked loss): its update waits for the last call's backward.
    """
    layers, head, embedding = _projections(model, allow_training=True, allow_bf16=True)
    # bfloat16 weights: no fp32 master copy; every update is rounded stochastically (unbiased), computed in fp32.
    matrices = [head, *layers]
    calls = {m: 0 for m in matrices}
    queued = {m: [] for m in matrices}
    dense = {}  # summed X^T dY of earlier calls of a projection used several times (one weight-sized buffer)
    state = dict(backward=False, embedding=False)
    handles = []

    def factors(module, x, dy):
        x, dy = x.flatten(0, -2), dy.flatten(0, -2)
        if x.dtype == torch.bfloat16:  # accumulate the update in fp32
            x, dy = x.float(), dy.float()
        # HF Conv1D stores [in, out]. The LM head stores [out, in].
        return (dy.T, x) if module is head else (x.T, dy)

    @torch.no_grad()
    def queue(module, x, dy):
        if calls[module] > 1:
            # Not the last call: the old weight is still needed, so the update must wait. Holding these factors
            # (for the head, a vocabulary-wide dY per call) can cost more than one weight-sized sum.
            left, right = factors(module, x, dy)
            if module in dense:
                dense[module].addmm_(left, right)
            else:
                dense[module] = left @ right
        else:
            queued[module].append((x, dy))

    @torch.no_grad()
    def flush(module):
        weight = module.weight
        if module in dense:
            _sr_add_(weight, dense.pop(module), alpha=-lr)
        for x, dy in queued[module]:
            left, right = factors(module, x, dy)
            if left.shape[0] * right.shape[1] > _SR_BLOCK and weight.dtype == torch.bfloat16:
                _sr_addmm_(weight, left, right, alpha=-lr)  # row blocks of the weight
            elif weight.dtype == torch.bfloat16:
                _sr_add_(weight, left @ right, alpha=-lr)
            else:
                weight.addmm_(left, right, alpha=-lr)
        queued[module].clear()

    def gate(module):
        def done():
            calls[module] -= 1
            if calls[module] < 0:
                raise RuntimeError("direct stream: more backward calls than forward calls")
            if calls[module] == 0:
                flush(module)
        return done

    @torch.no_grad()
    def embedding_rows(ids, grad):
        if calls[head] or queued[head] or head in dense:
            raise RuntimeError("direct stream: embedding gradient arrived before the output head finished")
        unique, inverse = torch.unique(ids.reshape(-1), return_inverse=True)
        acc = torch.float32 if grad.dtype == torch.bfloat16 else grad.dtype
        rows = grad.new_zeros((len(unique), grad.shape[-1]), dtype=acc)
        rows.index_add_(0, inverse, grad.reshape(-1, grad.shape[-1]).to(acc))
        w = embedding.weight
        if w.dtype == torch.bfloat16:
            new = w[unique].float().add_(rows, alpha=-lr)
            part = torch.empty_like(w[unique])
            _round_into(part, new)
            w[unique] = part
        else:
            w.index_add_(0, unique, rows, alpha=-lr)
        state["embedding"] = True

    def before(module, args):
        if not torch.is_grad_enabled() or _autocast():
            if _autocast():
                raise ValueError("direct does not support autocast")
            return None
        if not state["backward"]:  # recomputation during backward is not a new call
            calls[module] += 1
        return (_Gate.apply(args[0], gate(module)), *args[1:])

    def after(module, args, output):
        if not torch.is_grad_enabled():
            return None
        if module is embedding:
            ids = args[0]
            out = output.detach().requires_grad_(True)
            return _Tap.apply(out, ids, lambda x, dy: embedding_rows(x, dy))
        return _Tap.apply(output, args[0].detach(), lambda x, dy: queue(module, x, dy))

    def step(loss):
        try:
            state["backward"], state["embedding"] = True, False
            loss.backward()
            if any(calls.values()) or any(queued.values()) or dense or not state["embedding"]:
                raise RuntimeError("incomplete GPT-2 backward pass")
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        _sr_add_(p, p.grad, alpha=-lr)
        finally:
            state["backward"] = False
            for m in matrices:
                calls[m] = 0
                queued[m].clear()
            dense.clear()
            model.zero_grad(set_to_none=True)

    model.zero_grad(set_to_none=True)
    try:
        for layer in matrices:
            layer.weight.requires_grad_(False)
        for layer in matrices:
            handles.append(layer.register_forward_pre_hook(before))
        for layer in [*matrices, embedding]:
            handles.append(layer.register_forward_hook(after))
        yield step
    finally:
        for handle in handles:
            handle.remove()
        for layer in matrices:
            layer.weight.requires_grad_(True)
        model.zero_grad(set_to_none=True)
