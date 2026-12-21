"""Pack several independent training batches for one host-to-device copy."""
from itertools import chain, islice

import numpy as np
import torch

from .model import WINDOW
from .training import batches


def _compact(x):
    """Apply the Transformer auto policy to one batch of contiguous byte rows."""
    if len(x) >= 16:
        keys = x.view(np.dtype((np.void, WINDOW))).ravel()
        _, keep, inverse = np.unique(keys, return_index=True, return_inverse=True)
        if len(keep) * 8 <= len(x) * 7:
            return x[keep], inverse.reshape(-1)
    return x, None


def packed_batches(corpus, steps, batch_size, seed, sampling, device,
                   grouped=True, chunk_steps=32):
    """Yield contiguous long tensors (contexts, targets, inverse) on device.

    With grouping enabled, duplicate contexts within a batch are combined
    only if the Transformer auto threshold is met. Applying index_select(0,
    inverse) to the logits then restores the original order. Targets are
    never reordered. Uncombined batches have inverse=None.

    Each chunk holds up to chunk_steps optimizer steps. The returned views
    share storage within their chunk. CUDA copies run on the current stream
    from a fresh pinned allocation that the generator never writes to again.
    """
    if (isinstance(chunk_steps, bool) or not isinstance(chunk_steps, (int, np.integer))
            or chunk_steps < 1):
        raise ValueError("chunk_steps must be a positive integer")
    if not isinstance(grouped, bool):
        raise TypeError("grouped must be a boolean")
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("expected a CPU or CUDA device")
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this PyTorch runtime")

    stream = batches(corpus, steps, batch_size, np.random.default_rng(seed), sampling)
    done = 0
    for first in stream:
        count = min(int(chunk_steps), int(steps) - done)
        size = len(first[1])
        # Match transport widths with and without grouping. Possible inverse
        # indices range from 0 to size - 1. Widen on the GPU after transfer.
        dtype = torch.long
        if cuda and size <= 32768:
            dtype = torch.uint8 if size <= 256 else torch.int16
        capacity = count * size * (WINDOW + 1 + int(grouped))
        host = torch.empty(capacity, dtype=dtype, device="cpu", pin_memory=cuda)
        buffer = host.numpy()
        spans = []
        end = 0
        for x, y in chain((first,), islice(stream, count - 1)):
            x, inverse = _compact(x) if grouped else (x, None)
            start = end
            labels = start + x.size
            indices = labels + size
            buffer[start:labels] = x.ravel()
            buffer[labels:indices] = y
            end = indices
            if inverse is not None:
                end += size
                buffer[indices:end] = inverse
            spans.append((start, labels, indices, end))

        packed = host[:end]
        if cuda:
            packed = packed.to(device, non_blocking=True).long()
        for start, labels, indices, stop in spans:
            yield (packed[start:labels].view(-1, WINDOW),
                   packed[labels:indices],
                   packed[indices:stop] if indices < stop else None)
        done += count
