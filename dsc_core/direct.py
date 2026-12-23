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


_SR_BLOCK = 1 << 22  # elements rounded at a time: bounds the fp32 / random-bits temporaries (~16 MB each)


def _round_into(dest, value, generator=None):
    """Write fp32 `value` into `dest`. bfloat16 rounds stochastically (unbiased: E[result] = value): add 16 random
    low bits to the fp32 pattern and truncate. Other dtypes copy. generator None draws from the global RNG; the
    package's callers always pass their own generator."""
    if dest.dtype != torch.bfloat16:
        dest.copy_(value)
        return
    bits = value.contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, device=bits.device, generator=generator)
    rounded = ((bits + noise) & -65536).view(torch.float32)  # low 16 bits are zero: the cast is exact
    # The integer sum wraps only for NaN patterns with high mantissa bits (they would turn into -0 or tiny
    # numbers and hide a divergence): keep every NaN a NaN.
    dest.copy_(torch.where(value.isnan(), value, rounded))


@torch.no_grad()
def _sr_addmm_(weight, left, right, alpha, generator=None):
    """weight += alpha * left @ right, rounded stochastically when weight is bfloat16 (row blocks)."""
    if weight.dtype != torch.bfloat16:
        weight.addmm_(left, right, alpha=alpha)
        return
    rows = max(1, _SR_BLOCK // weight.shape[1])
    for r in range(0, weight.shape[0], rows):
        part = weight[r:r + rows]
        # The product runs on bfloat16 tensor cores (fp32 accumulation inside), like autograd's own weight
        # gradient; only the update itself is formed in fp32 and rounded stochastically.
        value = part.float().add_((left[r:r + rows] @ right).float(), alpha=alpha)
        _round_into(part, value, generator)


@torch.no_grad()
def _sr_add_(weight, delta, alpha, generator=None):
    """weight += alpha * delta (any shape), stochastic rounding for bfloat16."""
    if weight.dtype != torch.bfloat16:
        weight.add_(delta, alpha=alpha)
        return
    flat, d = weight.view(-1), delta.reshape(-1)
    for r in range(0, flat.numel(), _SR_BLOCK):
        part = flat[r:r + _SR_BLOCK]
        _round_into(part, part.float().add_(d[r:r + _SR_BLOCK].float(), alpha=alpha), generator)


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
