"""A local next-byte predictor with one attention head and learned relative biases.

Adapted from Sofia Budman's MLCodec trained DSC example. See LICENSE.md.
"""
import numpy as np


WINDOW = 16


def initialise(rng, dim=24):
    """Return query, key, value, residual, relative bias, output and output bias arrays."""
    if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or dim < 1:
        raise ValueError("dim must be a positive integer")
    return [rng.normal(0, 0.2, (256, dim)) for _ in range(4)] + [
        np.zeros((256, WINDOW)), rng.normal(0, 0.1, (dim, 256)), np.zeros(256)
    ]


def validate_params(params):
    """Check a weight snapshot once before loading it into a scorer."""
    if not isinstance(params, (list, tuple)) or len(params) != 7:
        raise ValueError("expected seven parameter arrays")
    if not all(isinstance(p, np.ndarray) and p.dtype.kind == "f" for p in params):
        raise ValueError("expected floating-point parameter arrays")
    if params[0].ndim != 2 or params[0].shape[1] == 0:
        raise ValueError("invalid query embedding shape")
    dim = params[0].shape[1]
    expected = [(256, dim)] * 4 + [(256, WINDOW), (dim, 256), (256,)]
    if any(p.shape != shape for p, shape in zip(params, expected)):
        raise ValueError("inconsistent parameter shapes")
    if not all(np.isfinite(p).all() for p in params):
        raise ValueError("non-finite model parameter")


def _byte_ids(values):
    """Validate before conversion so an out-of-range index cannot wrap."""
    a = np.asarray(values)
    if a.dtype.kind not in "iu" or a.size == 0:
        raise ValueError("expected a nonempty array of integer byte IDs")
    if a.dtype != np.uint8 and (a.min() < 0 or a.max() > 255):
        raise ValueError("byte IDs must be between 0 and 255")
    return np.ascontiguousarray(a, dtype=np.uint8)


def _contexts(x):
    x = _byte_ids(x)
    if x.ndim != 2 or x.shape[1] != WINDOW:
        raise ValueError(f"expected contexts with shape (batch, {WINDOW})")
    return x


def softmax(logits):
    exps = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exps / exps.sum(axis=1, keepdims=True)


def hidden_states(params, x):
    """Encode independent contexts using only the first five parameter arrays."""
    x = _contexts(x)
    q, k, v, residual, relative = params[:5]
    last = x[:, -1]
    scores = np.einsum("bd,btd->bt", q[last], k[x]) / np.sqrt(q.shape[1])
    weights = softmax(scores + relative[last])
    hidden = np.tanh(residual[last] + np.einsum("bt,btd->bd", weights, v[x]))
    return hidden, weights


def forward(params, x):
    """Predict a distribution over the next byte for each independent context.

    The other two outputs are the hidden states and attention weights used
    during backpropagation. There is no dropout or cross-example interaction.
    """
    hidden, weights = hidden_states(params, x)
    out, bias = params[5:]
    return softmax(hidden @ out + bias), hidden, weights
