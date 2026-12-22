"""Deterministic Python source workloads for token-level GPT benchmarks."""
from pathlib import Path

import numpy as np
CORPUS = Path(__file__).resolve().parent / "corpus"  # the 0.9.0 sources, frozen as benchmark text


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("dsc_core/model.py", "dsc_core/scoring.py",
           "dsc_core/training.py", "dsc_core/torch_backend.py")
REVISION_SOURCE = "dsc_core/training.py"


def corpus() -> dict[str, list[str]]:
    """Read four real files and construct four variants of one of them.

    UTF-8 text mode normalizes checkout line endings. The revisions change
    only the default seed literal and are constructed, not Git snapshots.
    """
    sources = {name: (CORPUS / name).read_text(encoding="utf-8") for name in SOURCES}
    base = sources[REVISION_SOURCE]
    if base.count("seed=42") != 1:
        raise ValueError(f"expected one seed=42 in {REVISION_SOURCE}")
    revisions = [base.replace("seed=42", f"seed={n}") for n in range(42, 46)]
    return {"varied": list(sources.values()), "revisions": revisions}


def _tokens(values):
    if isinstance(values, bytes):
        values = np.frombuffer(values, dtype=np.uint8)
    ids = np.asarray(values)
    if ids.ndim != 1 or (ids.size and (ids.dtype.kind not in "iu" or
                                      ids.min() < 0 or ids.max() > np.iinfo(np.int64).max)):
        raise ValueError("encode must return a sequence of nonnegative int64 token IDs")
    return ids.astype(np.int64, copy=False)


def token_batches(texts, encode, sampling, *, batch_size, length, steps, seed):
    """Yield int64 arrays of shape (batch_size, length + 1) including the last target.

    Varied samples uniformly with replacement from all valid within-file
    starts. Revisions share a token offset per group, limited by the shortest
    version. A partial group samples versions without replacement. Equal byte
    lengths do not imply equal token counts or corresponding token boundaries.
    """
    if sampling not in ("varied", "revisions"):
        raise ValueError("sampling must be varied or revisions")
    for name, n in (("batch_size", batch_size), ("length", length), ("steps", steps)):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError(f"{name} must be a positive integer")
    files = [_tokens(encode(text)) for text in texts]
    if sampling == "varied":
        files = [ids for ids in files if len(ids) > length]
    if not files or any(len(ids) <= length for ids in files):
        raise ValueError(f"need at least {length + 1} tokens per sampled file")

    rng = np.random.default_rng(seed)
    tokens = np.concatenate(files)
    counts = np.array([len(ids) - length for ids in files], dtype=np.int64)
    positions = np.arange(length + 1)
    if sampling == "varied":
        ends = counts.cumsum()
        for _ in range(steps):
            chosen = rng.integers(ends[-1], size=batch_size)
            # Skip the final length invalid starts in each preceding file.
            starts = chosen + length * np.searchsorted(ends, chosen, side="right")
            yield tokens[starts[:, None] + positions]
        return

    origins = np.cumsum(counts + length) - (counts + length)
    groups, remainder = divmod(batch_size, len(files))
    for _ in range(steps):
        offsets = rng.integers(counts.min(), size=groups + int(remainder > 0))
        starts = (offsets[:groups, None] + origins).ravel()
        if remainder:
            subset = rng.choice(origins, size=remainder, replace=False)
            starts = np.concatenate((starts, subset + offsets[-1]))
        yield tokens[starts[:, None] + positions]
