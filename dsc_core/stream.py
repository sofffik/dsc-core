"""Exact plain SGD for any PyTorch model that updates each weight matrix as soon as backward is done with it.

For a projection Y = X W the update is W -= lr X^T dY. It is applied right after the projection's input gradient
dX = dY W^T exists, so no dense matrix gradient is ever built and only the factors of projections in flight are
held. Embedding rows are updated from their output gradient. Every other parameter (biases, norms, positions) is
updated in backward as soon as its gradient has accumulated.

Supported matrix modules: torch.nn.Linear, torch.nn.Embedding (plain: no padding_idx, max_norm,
scale_grad_by_freq or sparse) and the transformers Conv1D of GPT-2. A weight shared by several of them (tied
input/output embeddings) is one group: its matrix updates wait for the last call's backward, and embedding rows
are added after that. Works with non-reentrant gradient checkpointing and with a module called several times per
step (a chunked loss). bfloat16 parameters are kept without an fp32 copy: every update is formed in fp32 and
rounded stochastically (unbiased).

Exactness needs every use of a streamed weight to go through its module. A weight that is also read directly
(for example F.linear(x, module.weight) elsewhere) would be updated before that read's backward: such models are
not supported, and the module types above are the only ones streamed.
"""
from contextlib import contextmanager

import torch

from .direct import _Gate, _Tap, _autocast, _round_into, _sr_add_, _sr_addmm_


def _conv1d_type():
    try:
        from transformers.pytorch_utils import Conv1D
    except ImportError:  # transformers is optional
        return None
    return Conv1D


def _kind(module, conv1d):
    if type(module) is torch.nn.Linear:
        return "linear"
    if type(module) is torch.nn.Embedding:
        plain = (module.padding_idx is None and module.max_norm is None
                 and not module.scale_grad_by_freq and not module.sparse)
        return "embedding" if plain else None
    if conv1d is not None and type(module) is conv1d:
        return "conv1d"
    return None


def stream_groups(model):
    """Map id(weight) -> (weight, [(module, kind)]) for the weights that can be streamed."""
    conv1d = _conv1d_type()
    groups, refused = {}, set()
    for module in model.modules():
        w = getattr(module, "weight", None)
        if not isinstance(w, torch.nn.Parameter):
            continue
        kind = _kind(module, conv1d)
        if kind is None or not w.requires_grad or w.dim() != 2:
            refused.add(id(w))
            continue
        groups.setdefault(id(w), (w, []))[1].append((module, kind))
    return {k: v for k, v in groups.items() if k not in refused}


@contextmanager
def stream_step(model, lr):
    """Yield step(loss): one backward pass and one exact plain SGD update, streamed per weight."""
    params = list(model.parameters())
    if not params or not all(p.requires_grad for p in params):
        raise ValueError("direct-stream needs every parameter trainable")
    if len({p.device for p in params}) != 1:
        raise ValueError("direct-stream needs all parameters on one device")
    if {p.dtype for p in params} - {torch.float32, torch.float64, torch.bfloat16}:
        raise ValueError("direct-stream needs float32, float64 or bfloat16 parameters")
    groups = stream_groups(model)
    if not groups:
        raise ValueError("direct-stream found no Linear, Embedding or Conv1D weight")
    streamed = {id(w) for w, _ in groups.values()}
    calls = {k: 0 for k in groups}       # forward calls of the group's matrix modules this step
    queued = {k: [] for k in groups}     # factors of the last call, applied at once
    dense = {}                           # summed products of earlier calls of a reused module
    rows = {k: [] for k in groups}       # embedding (ids, output gradient) waiting for the matrix calls
    state = dict(backward=False)
    handles = []
    # Stochastic rounding draws from its own generator, so it does not shift dropout or data sampling.
    rng = torch.Generator(device=params[0].device)
    rng.manual_seed(0x5D5C)

    def factors(kind, x, dy):
        x, dy = x.flatten(0, -2), dy.flatten(0, -2)
        # nn.Linear stores [out, in]; GPT-2 Conv1D stores [in, out]
        return (dy.T, x) if kind == "linear" else (x.T, dy)

    @torch.no_grad()
    def add_rows(weight, ids, grad):
        acc = torch.float32 if grad.dtype == torch.bfloat16 else grad.dtype
        unique, inverse = torch.unique(ids.reshape(-1), return_inverse=True)
        total = grad.new_zeros((len(unique), grad.shape[-1]), dtype=acc)
        total.index_add_(0, inverse, grad.reshape(-1, grad.shape[-1]).to(acc))
        if weight.dtype == torch.bfloat16:
            part = torch.empty_like(weight[unique])
            _round_into(part, weight[unique].float().add_(total, alpha=-lr), rng)
            weight[unique] = part
        else:
            weight.index_add_(0, unique, total, alpha=-lr)

    @torch.no_grad()
    def flush(key):
        weight = groups[key][0]
        if key in dense:
            # One rounding per step: the last call joins the sum of the earlier ones.
            total = dense.pop(key)
            for kind, x, dy in queued[key]:
                left, right = factors(kind, x, dy)
                total.add_(left @ right)
            _sr_add_(weight, total, alpha=-lr, generator=rng)
        else:
            for kind, x, dy in queued[key]:
                left, right = factors(kind, x, dy)
                if weight.dtype == torch.bfloat16:
                    _sr_addmm_(weight, left, right, alpha=-lr, generator=rng)
                else:
                    weight.addmm_(left, right, alpha=-lr)
        queued[key].clear()
        for ids, grad in rows[key]:
            add_rows(weight, ids, grad)
        rows[key].clear()

    def finish_call(key):
        calls[key] -= 1
        if calls[key] < 0:
            raise RuntimeError("direct-stream: more backward than forward calls (reentrant checkpointing?)")
        if calls[key] == 0:
            flush(key)

    @torch.no_grad()
    def matrix_grad(key, kind, x, dy):
        if calls[key] > 1:
            # Not the last call: the old weight is still needed. Sum into one weight-sized buffer instead of
            # holding these factors (for an output head, a vocabulary-wide dY per call).
            left, right = factors(kind, x, dy)
            # Summed in the weight's own dtype: for bfloat16 the same precision as autograd's own gradient
            # accumulation, and half the memory of an fp32 buffer (206 MB for GPT-2 medium's head).
            product = left @ right
            if key in dense:
                dense[key].add_(product)
            else:
                dense[key] = product
        else:
            queued[key].append((kind, x, dy))

    def embedding_grad(key, ids, grad):
        if calls[key]:
            rows[key].append((ids, grad))  # a tied matrix use is still pending: wait for it
        else:
            add_rows(groups[key][0], ids, grad)

    def before(key):
        def hook(module, args):
            if not torch.is_grad_enabled():
                return None
            if _autocast():
                raise ValueError("direct-stream does not support autocast; use bfloat16 parameters")
            if not state["backward"]:  # recomputation during backward is not a new call
                calls[key] += 1
            x = args[0]
            if not x.requires_grad:
                return None  # no input gradient: the Tap finishes this call itself
            return (_Gate.apply(x, lambda: finish_call(key)), *args[1:])
        return hook

    def after(key, kind):
        def hook(module, args, output):
            if not torch.is_grad_enabled():
                return None
            x = args[0]
            if kind == "embedding":
                out = output.detach().requires_grad_(True)
                return _Tap.apply(out, x, lambda ids, dy: embedding_grad(key, ids, dy))
            gated = x.requires_grad

            def take(xx, dy):
                matrix_grad(key, kind, xx, dy)
                if not gated:
                    finish_call(key)
            return _Tap.apply(output, x.detach(), take)
        return hook

    @torch.no_grad()
    def in_backward(p):
        _sr_add_(p, p.grad, alpha=-lr, generator=rng)
        p.grad = None

    def step(loss):
        try:
            state["backward"] = True
            loss.backward()
            if any(calls.values()) or any(queued.values()) or dense or any(rows.values()):
                raise RuntimeError("direct-stream: incomplete backward pass")
            with torch.no_grad():
                for p in params:
                    if p.grad is not None:
                        _sr_add_(p, p.grad, alpha=-lr, generator=rng)
        finally:
            state["backward"] = False
            for k in groups:
                calls[k] = 0
                queued[k].clear()
                rows[k].clear()
            dense.clear()
            model.zero_grad(set_to_none=True)

    model.zero_grad(set_to_none=True)
    try:
        for key, (w, modules) in groups.items():
            w.requires_grad_(False)
            for module, kind in modules:
                if kind != "embedding":
                    handles.append(module.register_forward_pre_hook(before(key)))
                handles.append(module.register_forward_hook(after(key, kind)))
        for p in params:
            if id(p) not in streamed:
                handles.append(p.register_post_accumulate_grad_hook(in_backward))
        yield step
    finally:
        for handle in handles:
            handle.remove()
        for w, _ in groups.values():
            w.requires_grad_(True)
        model.zero_grad(set_to_none=True)
