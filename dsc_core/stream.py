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

Inside its module's forward a streamed weight is replaced by a detached alias (no dense gradient); anywhere else
the real Parameter is seen and still requires grad, so a read outside the module (for example
F.linear(x, emb.weight)) produces a gradient for it, and that raises instead of giving a wrong update. On an error
the step is not atomic: parameters whose backward had finished are already updated.
"""
from contextlib import contextmanager
import itertools
import math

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


_BLOCK = 1 << 22  # elements of a transient gradient block (16 MB in fp32)
_CONTEXTS = itertools.count()  # stream_step entries in this process (seeds stochastic rounding)


class Adafactor:
    """Adafactor without momentum, the same update as transformers.optimization.Adafactor(lr=lr,
    relative_step=False, scale_parameter=False, warmup_init=False, beta1=None): factored second moments for
    matrices, a full one for vectors, update clipping at RMS `clip_threshold`.

    The update needs three passes over a matrix's gradient G = sum dY^T X: the row/column mean squares, the
    update RMS for clipping, and the update D_r^-1/2 G D_c^-1/2 itself. G of one matrix at a time is built once
    and kept for the three passes when it takes at most `cache_bytes` (default 320 MiB in fp32: every projection
    up to 7B-class models, e.g. the 18944 x 3584 MLP of Qwen2.5-7B); the passes read it in row blocks, so the
    extra memory is about one such gradient (plus half of it while a bf16 product is added). A larger matrix is
    rebuilt from the held factors in row blocks for each pass, three weight-gradient products instead of one.
    Gradients of other matrices are never stored. Parameters with more than two dimensions that the stream
    does not handle (e.g. a convolution) get the reference's factored update over their last two dimensions. A tied input/output embedding (and a reused module) is
    summed into one weight-sized buffer first, as for SGD.
    """
    linear = False

    def __init__(self, eps=1e-30, clip_threshold=1.0, decay_rate=-0.8, weight_decay=0.0, cache_bytes=320 << 20):
        self.eps, self.clip, self.decay, self.wd = eps, clip_threshold, decay_rate, weight_decay
        self.cache_bytes = cache_bytes
        self.state = {}

    def _begin(self, p):
        st = self.state.setdefault(id(p), {"step": 0})
        st["step"] += 1
        return st, 1.0 - math.pow(st["step"], self.decay)

    @torch.no_grad()
    def vector(self, p, grad, lr, apply):
        st, beta = self._begin(p)
        g = grad.float() if grad.dtype == torch.bfloat16 else grad
        if p.dim() == 2:  # a matrix the stream does not handle: dense factored update
            return self.matrix(p, lambda r0, r1: g[r0:r1].clone(), lr, apply, st, beta)
        if p.dim() > 2:  # factored over the last two dimensions, as transformers' Adafactor
            g2 = g * g + self.eps
            r = st.setdefault("row", torch.zeros(g.shape[:-1], dtype=g.dtype, device=g.device))
            c = st.setdefault("col", torch.zeros(g.shape[:-2] + g.shape[-1:], dtype=g.dtype, device=g.device))
            r.mul_(beta).add_(g2.mean(-1), alpha=1.0 - beta)
            c.mul_(beta).add_(g2.mean(-2), alpha=1.0 - beta)
            u = g * (r / r.mean(-1, keepdim=True)).rsqrt().unsqueeze(-1) * c.rsqrt().unsqueeze(-2)
            u.div_((u.norm() / math.sqrt(u.numel()) / self.clip).clamp_(min=1.0))
            return apply(p, u, lr)
        v = st.setdefault("v", torch.zeros_like(g))
        v.mul_(beta).add_(g * g + self.eps, alpha=1.0 - beta)
        u = v.rsqrt().mul_(g)
        u.div_((u.norm() / math.sqrt(u.numel()) / self.clip).clamp_(min=1.0))
        apply(p, u, lr)

    @torch.no_grad()
    def matrix(self, w, block, lr, apply, st=None, beta=None):
        """block(r0, r1) -> rows r0:r1 of the gradient (fp32 or fp64)."""
        if st is None:
            st, beta = self._begin(w)
        rows_n, cols_n = w.shape
        acc = torch.float64 if w.dtype == torch.float64 else torch.float32
        step = max(1, _BLOCK // cols_n)
        spans = [(r0, min(rows_n, r0 + step)) for r0 in range(0, rows_n, step)]
        if rows_n * cols_n * torch.finfo(acc).bits // 8 <= self.cache_bytes:
            whole = block(0, rows_n)  # built once; the passes read row blocks of it, the last one in place
            block = lambda r0, r1, reuse=False: whole[r0:r1] if reuse else whole[r0:r1].clone()  # noqa: E731
        else:
            rebuild = block  # rebuilt from the held factors in each pass
            block = lambda r0, r1, reuse=False: rebuild(r0, r1)  # noqa: E731
        row_sq = torch.empty(rows_n, dtype=acc, device=w.device)
        col_sq = torch.zeros(cols_n, dtype=acc, device=w.device)
        for r0, r1 in spans:
            g2 = block(r0, r1, reuse=True).square()  # reuse: read only, or the last pass
            row_sq[r0:r1] = g2.sum(1)
            col_sq += g2.sum(0)
        r = st.setdefault("row", torch.zeros(rows_n, dtype=acc, device=w.device))
        c = st.setdefault("col", torch.zeros(cols_n, dtype=acc, device=w.device))
        r.mul_(beta).add_(row_sq / cols_n + self.eps, alpha=1.0 - beta)
        c.mul_(beta).add_(col_sq / rows_n + self.eps, alpha=1.0 - beta)
        rf = (r / r.mean()).rsqrt_().unsqueeze(1)
        cf = c.rsqrt().unsqueeze(0)
        sq = torch.zeros((), dtype=acc, device=w.device)
        for r0, r1 in spans:
            sq += block(r0, r1).mul_(rf[r0:r1]).mul_(cf).square().sum()
        scale = 1.0 / max(1.0, math.sqrt(sq.item() / w.numel()) / self.clip)
        for r0, r1 in spans:
            apply(w, block(r0, r1, reuse=True).mul_(rf[r0:r1]).mul_(cf).mul_(scale), lr, r0)


class SGD:
    """Plain SGD for stream_step, optionally with a per-layer step guard.

    max_change None is exact plain SGD. Otherwise each update of a weight is scaled down, when needed, so that
    RMS(step) <= max_change * max(RMS(weight), 1e-3): no layer changes by more than that fraction in one step
    (the clipping mode of LARC, applied per weight). The gradient norm it needs is formed inside the stream: for
    a projection from its held factors (a token-by-token Gram product when that is cheaper, else row blocks of
    the gradient, never the whole gradient at once), for embedding rows over the touched rows (relative to those
    rows' norm), for other parameters from their gradient. A weight updated in several pieces in one step (the
    rows and the head of a tied embedding) is guarded per piece."""
    linear = True

    def __init__(self, max_change=None):
        if max_change is not None and not max_change > 0:
            raise ValueError("max_change must be positive or None")
        self.max_change = max_change
        self.clipped = 0  # pieces scaled down so far (for monitoring)
        self.pieces = 0


_SGD = SGD


def _sq(t):
    """Sum of squares in at least fp32, in blocks (no fp32 copy of a whole bf16 matrix)."""
    acc = torch.float64 if t.dtype == torch.float64 else torch.float32
    flat = t.reshape(-1)
    total = torch.zeros((), dtype=acc, device=t.device)
    for r in range(0, flat.numel(), _BLOCK):
        total += flat[r:r + _BLOCK].to(acc).square().sum()
    return total


def _sq_product(left, right, token_block=2048):
    """||left @ right||_F^2 without forming the product when a Gram form is cheaper."""
    acc = torch.float64 if left.dtype == torch.float64 else torch.float32
    a, n = left.shape
    b = right.shape[1]
    total = torch.zeros((), dtype=acc, device=left.device)
    if n * (a + b) < a * b:  # sum((L^T L) * (R R^T)) over token blocks
        lt, step = left.T, max(1, min(n, token_block))
        for i in range(0, n, step):
            li, ri = lt[i:i + step].to(acc), right[i:i + step].to(acc)
            for j in range(i, n, step):
                part = (li @ lt[j:j + step].to(acc).T).mul_(ri @ right[j:j + step].to(acc).T).sum()
                total += part if j == i else 2 * part
        return total
    step = max(1, _BLOCK // b)
    for r in range(0, a, step):
        total += (left[r:r + step].to(acc) @ right.to(acc)).square().sum()
    return total


@contextmanager
def stream_step(model, lr, optimizer=None):
    """Yield step(loss): one backward pass and one optimizer update, streamed per weight.

    optimizer None (or SGD()) is exact plain SGD; SGD(max_change=...) adds a per-layer step guard; an Adafactor() instance (keep it across contexts to keep its state)
    gives the factored adaptive update without storing matrix gradients."""
    rule = optimizer if optimizer is not None else SGD()
    cap = getattr(rule, "max_change", None) if rule.linear else None

    def guard(w_sq, g_sq, numel, lr_):
        """Factor (<= 1) that keeps RMS(lr_ * g) within cap * max(RMS(w), 1e-3)."""
        if cap is None:
            return 1.0
        rule.pieces += 1
        limit = cap * max(math.sqrt(float(w_sq) / numel), 1e-3)
        size = lr_ * math.sqrt(float(g_sq) / numel)
        if size <= limit:
            return 1.0
        rule.clipped += 1
        return limit / size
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
    # Stochastic rounding draws from its own generator, so it does not shift dropout or data sampling. Each
    # context gets a new seed (a process-wide counter): one context per step must not reuse the same noise per
    # element, or a steady sub-ulp update would move an element every step or never. Reproducibility: the noise
    # depends on how many contexts the process opened before, so a run resumed from a checkpoint (counter back at
    # 0) draws different noise than the uninterrupted run; the expected update is the same.
    rng = torch.Generator(device=params[0].device)
    rng.manual_seed(0x5D5C + 0x9E3779B97F4A7C15 * next(_CONTEXTS) % (1 << 62))
    alias = {k: w.detach() for k, (w, _) in groups.items()}  # shares storage and version counter
    # A non-linear rule needs the whole gradient of a tied weight before it can update it.
    tied = {k for k, (_, mods) in groups.items() if any(kd == "embedding" for _, kd in mods)
            and any(kd != "embedding" for _, kd in mods)}

    @torch.no_grad()
    def apply(w, u, lr_, r0=None):
        """w[r0:r0+len(u)] (all of w if r0 is None) -= lr_ * (u + weight_decay * w)."""
        part = w if r0 is None else w[r0:r0 + u.shape[0]]
        wd = getattr(rule, "wd", 0.0)
        if w.dtype == torch.bfloat16:
            value = part.float()
            if wd:
                u = u.add(value, alpha=wd)
            _round_into(part, value.sub_(u, alpha=lr_), rng)
        else:
            if wd:
                part.mul_(1.0 - lr_ * wd)
            part.sub_(u.to(part.dtype), alpha=lr_)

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
        step_lr = lr
        if cap is not None:
            step_lr = lr * guard(_sq(weight[unique]), _sq(total), total.numel(), lr)
        if weight.dtype == torch.bfloat16:
            part = torch.empty_like(weight[unique])
            _round_into(part, weight[unique].float().add_(total, alpha=-step_lr), rng)
            weight[unique] = part
        else:
            weight.index_add_(0, unique, total, alpha=-step_lr)

    @torch.no_grad()
    def flush_rule(key):
        weight = groups[key][0]
        acc = torch.float64 if weight.dtype == torch.float64 else torch.float32
        pairs = [factors(kind, x, dy) for kind, x, dy in queued[key]]
        buf = dense.pop(key, None)
        sparse = []
        for ids, grad in rows[key]:
            unique, inverse = torch.unique(ids.reshape(-1), return_inverse=True)
            total = grad.new_zeros((len(unique), grad.shape[-1]), dtype=acc)
            total.index_add_(0, inverse, grad.reshape(-1, grad.shape[-1]).to(acc))
            sparse.append((unique, total))

        def block(r0, r1):
            g = torch.zeros((r1 - r0, weight.shape[1]), dtype=acc, device=weight.device)
            if buf is not None:
                g += buf[r0:r1]
            for left, right in pairs:
                if left.dtype == acc:
                    g.addmm_(left[r0:r1], right)  # no product-sized temporary
                else:
                    g.add_(left[r0:r1] @ right)  # a bf16 product, half the size of g
            for unique, total in sparse:
                keep = (unique >= r0) & (unique < r1)
                g.index_add_(0, unique[keep] - r0, total[keep])
            return g
        rule.matrix(weight, block, lr, apply)
        queued[key].clear()
        rows[key].clear()

    @torch.no_grad()
    def flush(key):
        if not rule.linear:
            return flush_rule(key)
        weight = groups[key][0]
        if key in dense:
            # One rounding per step: the last call joins the sum of the earlier ones.
            total = dense.pop(key)
            for kind, x, dy in queued[key]:
                left, right = factors(kind, x, dy)
                total.addmm_(left, right)
            step_lr = lr if cap is None else lr * guard(_sq(weight), _sq(total), weight.numel(), lr)
            _sr_add_(weight, total, alpha=-step_lr, generator=rng)
        elif queued[key]:
            pairs = [factors(kind, x, dy) for kind, x, dy in queued[key]]
            step_lr = lr
            if cap is not None:
                if len(pairs) == 1:
                    g_sq = _sq_product(*pairs[0])
                else:  # sum of products = one product of the factors joined along tokens
                    g_sq = _sq_product(torch.cat([l for l, _ in pairs], 1), torch.cat([r for _, r in pairs], 0))
                step_lr = lr * guard(_sq(weight), g_sq, weight.numel(), lr)
            for left, right in pairs:
                if weight.dtype == torch.bfloat16:
                    _sr_addmm_(weight, left, right, alpha=-step_lr, generator=rng)
                else:
                    weight.addmm_(left, right, alpha=-step_lr)
        queued[key].clear()
        for ids, grad in rows[key]:
            add_rows(weight, ids, grad)
        rows[key].clear()

    def finish_call(key):
        calls[key] -= 1
        if calls[key] < 0:
            raise RuntimeError("direct-stream: more backward than forward calls (reentrant checkpointing?)")
        if calls[key] == 0 and (rule.linear or key not in tied):
            flush(key)

    @torch.no_grad()
    def matrix_grad(key, kind, x, dy):
        if calls[key] > 1 or (not rule.linear and key in tied):
            # Not the last call: the old weight is still needed. Sum into one weight-sized buffer instead of
            # holding these factors (for an output head, a vocabulary-wide dY per call).
            left, right = factors(kind, x, dy)
            # Summed in the weight's own dtype: for bfloat16 the same precision as autograd's own gradient
            # accumulation, and half the memory of an fp32 buffer (206 MB for GPT-2 medium's head).
            if key in dense:
                dense[key].addmm_(left, right)
            else:
                dense[key] = left @ right
        else:
            queued[key].append((kind, x, dy))

    def embedding_grad(key, ids, grad):
        if calls[key] or not rule.linear:  # a non-linear rule needs every row first
            rows[key].append((ids, grad))  # a tied matrix use is still pending: wait for it
        else:
            add_rows(groups[key][0], ids, grad)

    def before(key, kind):
        def hook(module, args):
            if not torch.is_grad_enabled():
                return None
            if _autocast():
                raise ValueError("direct-stream does not support autocast; use bfloat16 parameters")
            module._parameters["weight"] = alias[key]
            if kind == "embedding":
                return None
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
            module._parameters["weight"] = groups[key][0]
            x = args[0]
            if kind == "embedding":
                out = output.detach().requires_grad_(True)
                return _Tap.apply(out, x, lambda ids, dy: embedding_grad(key, ids, dy))
            gated = x.requires_grad
            if not output.requires_grad:  # no bias and no input gradient: tap a fresh leaf
                output = output.detach().requires_grad_(True)

            def take(xx, dy):
                matrix_grad(key, kind, xx, dy)
                if not gated:
                    finish_call(key)
            return _Tap.apply(output, x.detach(), take)
        return hook

    def outside(p):
        raise RuntimeError("direct-stream: a streamed weight was read outside its Linear/Embedding/Conv1D "
                           "module; this model needs update='in-backward' or 'standard'")

    @torch.no_grad()
    def in_backward(p):
        if rule.linear:
            step_lr = lr if cap is None else lr * guard(_sq(p), _sq(p.grad), p.numel(), lr)
            _sr_add_(p, p.grad, alpha=-step_lr, generator=rng)
        else:
            rule.vector(p, p.grad, lr, apply)
        p.grad = None

    def step(loss):
        try:
            state["backward"] = True
            loss.backward()
            for key in groups:
                if calls[key] and queued[key] and key not in tied:
                    raise RuntimeError("direct-stream: incomplete backward pass")
                if calls[key] or key in dense or rows[key] or queued[key]:
                    # Calls whose output never reached the loss contribute zero: apply what did arrive.
                    calls[key] = 0
                    flush(key)
            with torch.no_grad():
                for p in params:
                    if p.grad is not None:
                        in_backward(p)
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
            handles.append(w.register_post_accumulate_grad_hook(outside))
            for module, kind in modules:
                handles.append(module.register_forward_pre_hook(before(key, kind)))
                handles.append(module.register_forward_hook(after(key, kind)))
        for p in params:
            if id(p) not in streamed:
                handles.append(p.register_post_accumulate_grad_hook(in_backward))
        yield step
    finally:
        for handle in handles:
            handle.remove()
        for w, modules in groups.values():
            for module, _ in modules:
                module._parameters["weight"] = w
        model.zero_grad(set_to_none=True)
