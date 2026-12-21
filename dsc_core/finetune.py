"""Adapt the predictor's output layer while keeping its attention encoder fixed."""
import numpy as np

from .model import WINDOW, hidden_states, softmax, validate_params


def tune_head(params, corpus, epochs=3, batch_size=256, seed=42, lr=0.01,
              cache=True, max_cache_bytes=64 * 1024 * 1024):
    """Return independent weights with just the output matrix and bias tuned.

    Every epoch visits each valid next-byte target once in shuffled order.
    Contexts never cross file boundaries. The encoder is deterministic and
    frozen throughout this call, so its outputs can be computed once per
    target and reused in every epoch. No features survive the call.

    The budget limits only the retained feature matrix. For the default
    model it needs 24 * 8 bytes per target. Input bytes, shuffle indices,
    weights, optimizer state and per-batch buffers also consume memory.
    Set cache=False to recompute features without allocating that matrix.
    """
    validate_params(params)
    for name, value, minimum in (("epochs", epochs, 1), ("batch_size", batch_size, 1),
                                 ("max_cache_bytes", max_cache_bytes, 0)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")
    if not isinstance(cache, bool):
        raise TypeError("cache must be a boolean")
    if (isinstance(lr, bool) or not isinstance(lr, (int, float, np.integer, np.floating))
            or not np.isfinite(lr) or lr <= 0):
        raise ValueError("learning rate must be a positive finite number")

    files = []
    for data in corpus:
        if not isinstance(data, bytes):
            raise TypeError("corpus must be an iterable of byte strings")
        if len(data) > WINDOW:
            files.append(data)
    count = sum(len(data) - WINDOW for data in files)
    if count == 0:
        raise ValueError(f"need at least one file longer than {WINDOW} bytes")

    dtype = np.result_type(np.float64, *params)
    dim = params[0].shape[1]
    required = count * dim * dtype.itemsize
    if cache and required > max_cache_bytes:
        raise ValueError(f"feature cache needs {required} bytes, limit is {max_cache_bytes} bytes")

    tuned = [p.copy() for p in params[:5]] + [p.astype(dtype) for p in params[5:]]
    head = tuned[5:]
    m, v = [[np.zeros_like(p) for p in head] for _ in range(2)]
    rng = np.random.default_rng(seed)
    raw = np.frombuffer(b"".join(files), np.uint8)
    ends = np.cumsum([len(data) - WINDOW for data in files], dtype=np.int64)
    offsets = np.arange(-WINDOW, 0)

    def positions(rows):
        # The first WINDOW bytes of each file are context only.
        return rows + WINDOW * (1 + np.searchsorted(ends, rows, side="right"))

    def encode(pos):
        x = raw[pos[:, None] + offsets]
        return hidden_states(tuned, x)[0].astype(dtype, copy=False)

    features = None
    if cache:
        features = np.empty((count, dim), dtype=dtype)
        for start in range(0, count, batch_size):
            stop = min(start + batch_size, count)
            features[start:stop] = encode(positions(np.arange(start, stop)))

    step = 0
    for _ in range(epochs):
        order = rng.permutation(count)
        for start in range(0, count, batch_size):
            rows = order[start:start + batch_size]
            pos = positions(rows)
            h = encode(pos) if features is None else features[rows]
            delta = softmax(h @ head[0] + head[1])
            delta[np.arange(len(rows)), raw[pos]] -= 1
            delta /= len(rows)
            step += 1
            for i, grad in enumerate((h.T @ delta, delta.sum(axis=0))):
                m[i] = 0.9 * m[i] + 0.1 * grad
                v[i] = 0.999 * v[i] + 0.001 * grad * grad
                head[i] -= lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
    validate_params(tuned)
    return tuned
