"""Mean cross-entropy training with exact reuse inside a single minibatch."""
import numpy as np

from .model import WINDOW, _byte_ids, _contexts, forward, initialise


METHODS = ("baseline", "grouped", "auto", "fast", "adaptive")
SAMPLING = ("random", "aligned")


class _AdaptiveGate:
    """Remember only how many low-reuse batches to skip in this training run."""

    def __init__(self):
        self.skip = 0

    def probe(self, x):
        if len(x) < 16:
            return x, None, None
        if self.skip:
            self.skip -= 1
            return x, None, None
        grouped = _groups(x, "grouped")
        # Conservative heuristic for the cheaper CPU backward pass.
        # Probe every batch while at least one row in eight can be removed.
        if len(grouped[0]) * 8 <= len(x) * 7:
            return grouped
        self.skip = 15
        return x, None, None


def _groups(x, method, gate=None):
    """Choose the forward rows. A void key compares every byte, including zeros."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if method == "adaptive":
        return (gate if gate is not None else _AdaptiveGate()).probe(x)
    if method in ("baseline", "fast") or (method == "auto" and len(x) < 16):
        return x, None, None
    keys = x.view(np.dtype((np.void, WINDOW))).ravel()
    _, first, inverse, counts = np.unique(
        keys, return_index=True, return_inverse=True, return_counts=True
    )
    # A heuristic for this CPU example. Avoid scatter and reordered reductions
    # when grouping would eliminate less than 5% of the original rows.
    if method == "auto" and len(first) * 20 > len(x) * 19:
        return x, None, None
    return x[first], inverse.ravel(), counts


def _sum_by_byte(ids, values):
    """Accumulate vectors by byte ID in a single weighted histogram."""
    width = values.shape[1]
    bins = ids.astype(np.intp)[:, None] * width + np.arange(width)
    return np.bincount(bins.ravel(), values.ravel(), minlength=256 * width).reshape(256, width)


def _fast_embeddings(q, k, x, scaled, w, dh, ds):
    """Collect position weights by (example, byte) before multiplying by vectors.

    Repeated bytes contribute at every position. The matrix products can
    round differently from indexed addition. Each histogram has 256
    float64 entries per context, independent of the embedding dimension.
    """
    last = x[:, -1]
    bins = (np.arange(len(x))[:, None] * 256 + x).ravel()

    def by_context(values):
        return np.bincount(bins, values.ravel(), minlength=len(x) * 256).reshape(len(x), 256)

    # Finish with one histogram before allocating the next.
    dv = by_context(w).T @ dh
    score_weights = by_context(scaled)
    dq = _sum_by_byte(last, score_weights @ k)
    dk = score_weights.T @ q[last]
    return dq, dk, dv, _sum_by_byte(last, dh), _sum_by_byte(last, ds)


def gradients(params, x, target, method="auto", *, _gate=None):
    """Differentiate the original minibatch mean, including every target.

    For a context repeated k times the summed logit derivative is k*p minus
    the histogram of its targets. The entire group shares one backward pass.
    All intermediate results are local to this call and its current weights.
    Fast uses weighted histograms for float64 embeddings. Adaptive also
    checks for repeated contexts. A standalone call starts with a fresh gate.
    """
    x = _contexts(x)
    target = _byte_ids(target)
    if target.shape != (len(x),):
        raise ValueError("expected one target byte per context")
    x, inverse, counts = _groups(x, method, _gate)
    q, k, v, _, _, out, _ = params
    last = x[:, -1]
    delta, h, w = forward(params, x)
    if inverse is None:
        delta[np.arange(len(x)), target] -= 1
    else:
        delta *= counts[:, None]
        np.add.at(delta, (inverse, target), -1.0)
    delta /= len(target)
    dh = (delta @ out.T) * (1 - h * h)
    dw = np.einsum("bd,btd->bt", dh, v[x])
    ds = w * (dw - (w * dw).sum(axis=1, keepdims=True))
    scaled = ds / np.sqrt(q.shape[1])
    if method in ("fast", "adaptive") and all(p.dtype == np.float64 for p in params):
        dq, dk, dv, dr, db = _fast_embeddings(q, k, x, scaled, w, dh, ds)
    else:
        dq, dk, dv, dr, db = [np.zeros_like(p) for p in params[:5]]
        np.add.at(dq, last, np.einsum("bt,btd->bd", scaled, k[x]))
        np.add.at(dk, x, scaled[:, :, None] * q[last, None, :])
        np.add.at(dv, x, w[:, :, None] * dh[:, None, :])
        np.add.at(dr, last, dh)
        np.add.at(db, last, ds)
    return dq, dk, dv, dr, db, h.T @ delta, delta.sum(axis=0)


def batches(corpus, steps, batch_size, rng, sampling="random"):
    """Sample valid windows with replacement. No window crosses a file boundary.

    Random sampling is uniform over all valid targets of all files.
    Aligned sampling draws one byte offset for a group of versions and
    includes one example per version at that offset. A partial final group
    uses a fresh offset and a uniform subset of files. Offsets stop at the
    shortest file. This ignores longer suffixes and does not realign edits.
    """
    if sampling not in SAMPLING:
        raise ValueError(f"sampling must be one of {SAMPLING}")
    for name, value in (("steps", steps), ("batch_size", batch_size)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    files = []
    for data in corpus:
        if not isinstance(data, bytes):
            raise TypeError("corpus must be an iterable of byte strings")
        if len(data) <= WINDOW and sampling == "aligned":
            raise ValueError(f"aligned sampling requires every file to exceed {WINDOW} bytes")
        if len(data) > WINDOW:
            files.append(data)
    if not files:
        raise ValueError(f"need at least one file longer than {WINDOW} bytes")
    ends = np.cumsum([len(data) - WINDOW for data in files], dtype=np.int64)
    raw = np.frombuffer(b"".join(files), np.uint8)
    offsets = np.arange(WINDOW)
    if sampling == "aligned":
        lengths = np.array([len(data) for data in files], dtype=np.int64)
        origins = np.cumsum(lengths) - lengths
        valid = lengths.min() - WINDOW
        groups, extra = divmod(batch_size, len(files))
        for _ in range(steps):
            choices = rng.integers(valid, size=groups + int(extra > 0))
            start = (choices[:groups, None] + origins).ravel()
            if extra:
                subset = rng.choice(origins, size=extra, replace=False)
                start = np.concatenate((start, choices[-1] + subset))
            yield raw[start[:, None] + offsets], raw[start + WINDOW]
        return

    for _ in range(steps):
        choice = rng.integers(ends[-1], size=batch_size)
        # Each previous file has WINDOW leading bytes that cannot be targets.
        start = choice + WINDOW * np.searchsorted(ends, choice, side="right")
        yield raw[start[:, None] + offsets], raw[start + WINDOW]


def train(corpus, steps=200, batch_size=256, seed=42, method="adaptive", lr=0.01, sampling="random",
          *, on_step=None):
    """Fit with Adam. Keep seed and sampling fixed when comparing reuse methods.

    If supplied, on_step(step, params) observes the live arrays after each update.
    Do not modify them. Copy them to keep a snapshot.
    Aligned sampling uses common byte offsets only up to the shortest input.
    See batches() for the resulting sampling distribution.

    Fast uses the optimized backward pass without grouping. Adaptive adds
    exact grouping for batches of at least 16 rows with at least 1/8 duplicates.
    After a low-reuse batch it skips the next 15 checks. This never changes
    which examples are sampled, their targets or the number of Adam updates.
    """
    if isinstance(lr, bool) or not isinstance(lr, (int, float, np.integer, np.floating)):
        raise ValueError("learning rate must be a positive finite number")
    if not np.isfinite(lr) or lr <= 0:
        raise ValueError("learning rate must be a positive finite number")
    rng = np.random.default_rng(seed)
    params = initialise(rng)
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    gate = _AdaptiveGate() if method == "adaptive" else None
    for step, (x, target) in enumerate(batches(corpus, steps, batch_size, rng, sampling), 1):
        for i, g in enumerate(gradients(params, x, target, method=method, _gate=gate)):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] -= lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
        if on_step is not None:
            on_step(step, params)
    return params
