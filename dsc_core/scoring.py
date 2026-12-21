"""Incremental next-byte scoring for one frozen local-attention model.

Adapted from Sofia Budman's MLCodec attention examples. See LICENSE.md.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .model import WINDOW, forward, validate_params


@dataclass(frozen=True, eq=False)
class Score:
    """Row i predicts data[i + WINDOW]. Loss is in natural log units."""

    predictions: np.ndarray
    losses: np.ndarray
    reused: int
    computed: int
    strategy: str = "full"

    @property
    def mean_loss(self) -> Optional[float]:
        """An input with no complete context and target has no mean loss."""
        return float(self.losses.mean()) if self.losses.size else None


def _snapshot(data):
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("data must be bytes-like")
    return bytes(data)


def _prefix(a, b):
    length = min(len(a), len(b))
    if not length or a[0] != b[0]:
        return 0
    different = a[:length] != b[:length]
    first = int(different.argmax())
    return first if different[first] else length


def _probe_middle(previous, data, prefix, suffix):
    """Skip simple edits. Sample at most eight complete interior windows.

    A missed match only costs recomputation. Even after a positive sample,
    every reused row must be covered by an exact match in _matching_rows.
    """
    available = min(len(previous), len(data)) - prefix - suffix
    if available <= WINDOW:
        return False
    count = len(data) - prefix - suffix - WINDOW
    probes = min(8, count)
    for i in range(probes):
        start = prefix + (2 * i + 1) * count // (2 * probes)
        if data[start:start + WINDOW + 1] in previous:
            return True
    return False


def _matching_rows(previous, data, prefix, stop):
    """Yield disjoint destination and source slices of complete, equal examples."""
    old = np.frombuffer(previous, np.uint8)
    new = np.frombuffer(data, np.uint8)
    # A matching context alone cannot justify reusing a target's loss.
    span = WINDOW + 1
    stride = max(1, (stop - prefix + 255) // 256)
    end = prefix
    for i in range(prefix, stop - span + 1, stride):
        if i < end:
            continue
        j = previous.find(data[i:i + span])
        if j < 0:
            continue
        left = _prefix(old[:j][::-1], new[end:i][::-1])
        right = _prefix(old[j + span:], new[i + span:stop])
        end = i + span + right
        yield slice(i - left, end - WINDOW), slice(j - left, j + 1 + right)


class Scorer:
    """Score successive versions of one file. Use a new instance after training.

    The scorer copies its model once. It retains the latest input bytes and the
    predictions and losses for that version until the next call or clear().
    """

    __slots__ = ("_params", "_previous")
    batch_size = 2048

    def __init__(self, params):
        validate_params(params)
        # Immutable backing buffers isolate this model from subsequent updates.
        self._params = tuple(np.frombuffer(p.tobytes(), p.dtype).reshape(p.shape) for p in params)
        self._previous = None

    def clear(self):
        """Discard the latest version and its scores while keeping the model."""
        self._previous = None

    def restore(self, data: bytes, score: Score):
        """Seed the cache from a trusted prior result for these bytes and model.

        The caller must check model and input identities before calling. Shape
        and value checks alone cannot establish the origin of saved results.
        """
        data = _snapshot(data)
        size = max(0, len(data) - WINDOW)
        if not isinstance(score, Score):
            raise TypeError("expected a Score")
        for array, dtype in ((score.predictions, np.uint8), (score.losses, np.float64)):
            if not isinstance(array, np.ndarray) or array.dtype != dtype or array.shape != (size,):
                raise ValueError("invalid score array type or length")
        counts = (score.reused, score.computed)
        if (any(type(n) is not int or n < 0 for n in counts) or sum(counts) != size):
            raise ValueError("invalid score counts")
        if not np.isfinite(score.losses).all() or np.any(score.losses < 0):
            raise ValueError("invalid score losses")
        self._previous = (data, score.predictions.tobytes(), score.losses.tobytes())

    def _predict_rows(self, tokens, rows):
        """Return one prediction and loss per context start index, in row order."""
        x = tokens[rows[:, None] + np.arange(WINDOW)]
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            probs = forward(self._params, x)[0]
            predictions = probs.argmax(axis=1).astype(np.uint8)
            losses = -np.log(probs[np.arange(len(rows)), tokens[rows + WINDOW]])
        return predictions, losses

    def score(self, data: bytes, method: str = "local") -> Score:
        """Score every complete example, retaining the result for the next call.

        'full' recomputes everything. 'prefix' keeps an identical start and
        'ends' also keeps a matching suffix. 'local' searches the middle too.
        'auto' tries the middle only if both changed spans exceed WINDOW and
        a sample matches. Score.strategy reports the actual choice, including
        'identical' when all saved results can be returned directly.
        """
        if method not in ("full", "prefix", "ends", "local", "auto"):
            raise ValueError("method must be 'full', 'prefix', 'ends', 'local' or 'auto'")
        data = _snapshot(data)
        size = max(0, len(data) - WINDOW)
        cached = self._previous if method != "full" else None
        if cached is not None and cached[0] == data:
            return Score(np.frombuffer(cached[1], np.uint8), np.frombuffer(cached[2], np.float64),
                         size, 0, "identical")

        tokens = np.frombuffer(data, np.uint8)
        predicted = np.empty(size, np.uint8)
        losses = np.empty(size, np.float64)
        needed = np.ones(size, dtype=bool)
        strategy = "full"
        if cached is not None and size and len(cached[0]) > WINDOW:
            previous, pred_buffer, loss_buffer = cached
            old_pred = np.frombuffer(pred_buffer, np.uint8)
            old_loss = np.frombuffer(loss_buffer, np.float64)
            old = np.frombuffer(previous, np.uint8)
            prefix = _prefix(old, tokens)
            suffix = 0 if method == "prefix" else _prefix(old[::-1], tokens[::-1])
            kept = max(0, prefix - WINDOW)
            # Equal ends may overlap on repeated bytes. Each destination row
            # counts once, even when multiple source positions are equivalent.
            tail = min(size - kept, max(0, suffix - WINDOW))
            strategy = method
            if method == "auto":
                if _probe_middle(previous, data, prefix, suffix):
                    strategy = "local"
                else:
                    strategy = "ends" if kept or tail else "full"
            if kept:
                predicted[:kept] = old_pred[:kept]
                losses[:kept] = old_loss[:kept]
                needed[:kept] = False
            if tail:
                predicted[-tail:] = old_pred[-tail:]
                losses[-tail:] = old_loss[-tail:]
                needed[-tail:] = False
            if strategy == "local" and prefix < len(previous):
                stop = len(data) - suffix if tail else len(data)
                for dest, source in _matching_rows(previous, data, prefix, stop):
                    predicted[dest] = old_pred[source]
                    losses[dest] = old_loss[source]
                    needed[dest] = False

        missing = np.flatnonzero(needed)
        for start in range(0, len(missing), self.batch_size):
            rows = missing[start:start + self.batch_size]
            predicted[rows], losses[rows] = self._predict_rows(tokens, rows)

        # Keep immutable bytes, not user-visible array objects with mutable shape.
        pred_buffer, loss_buffer = predicted.tobytes(), losses.tobytes()
        self._previous = (data, pred_buffer, loss_buffer)
        return Score(np.frombuffer(pred_buffer, np.uint8), np.frombuffer(loss_buffer, np.float64),
                     size - len(missing), len(missing), strategy)
