"""Bounded batch planning for exact input sharing during causal LM training."""
from itertools import groupby, islice

import torch


def _cost(size, unique, method):
    if method == "baseline" or (method == "adaptive" and 8 * unique > 7 * size):
        return size
    if method not in ("adaptive", "grouped"):
        raise ValueError("unknown method")
    return unique


def _keys(batch):
    # Each key includes every input byte, including trailing zeros. Exclude
    # the final target, which may differ even for identical inputs.
    inputs = batch.numpy()[:, :-1]
    if not inputs.shape[1] or inputs.strides[1] != inputs.itemsize:
        return [row.tobytes() for row in inputs]
    return inputs.view(f"V{inputs.shape[1] * inputs.itemsize}").reshape(-1).tolist()


def encoding_counts(batch, method="adaptive", limit=1024):
    """Preview logical rows and physical positions without running a model."""
    if method == "prefix":
        from .prefix import plan
        tree = plan(batch[:, :-1], limit)
        if tree is not None:
            return tree.leaves, len(tree.ids)
        method = "adaptive"
    rows = _cost(len(batch), len(set(_keys(batch))), method)
    return rows, rows * (batch.shape[1] - 1)


def encoded_rows(batch, method="adaptive", limit=1024):
    """Count logical input rows, including the leaves of a prefix tree."""
    return encoding_counts(batch, method, limit)[0]


def _pack(groups, width):
    """Pack repeated inputs together. Fill any spare slots with singletons."""
    singletons = [g[0] for g in groups if len(g) == 1]
    cursor = 0
    order = []
    for group in groups:
        if len(group) == 1:
            continue
        space = (-len(order)) % width
        if 0 < space < len(group) and cursor + space <= len(singletons):
            order.extend(singletons[cursor:cursor + space])
            cursor += space
        order.extend(group)
    order.extend(singletons[cursor:])
    return order


def _plan(block, method):
    if len(block) == 1 or len(block[0]) == 1:
        return block
    rows = torch.cat(block)
    # Distinct sums rule out repeated inputs across the entire window. Sum
    # collisions (including overflow) only trigger the exact comparison below.
    sums = rows.numpy()[:, :-1].sum(axis=1)
    if len(set(sums.tolist())) == len(rows):
        return block

    width = len(block[0])
    groups = {}
    original = 0
    ids = []
    all_keys = _keys(rows)
    for start in range(0, len(rows), width):
        keys = all_keys[start:start + width]
        original += _cost(width, len(set(keys)), method)
        for key in keys:
            members = groups.setdefault(key, [])
            members.append(len(ids))
            ids.append(members[0])

    # Even ideal packing needs one encoding per distinct input.
    if len(groups) >= original:
        return block

    best = original
    order = None
    # Try stable first occurrence, then larger groups with gap filling.
    def candidates():
        yield [i for g in groups.values() for i in g]
        yield _pack(sorted(groups.values(), key=len, reverse=True), width)

    for candidate in candidates():
        cost = 0
        for start in range(0, len(ids), width):
            unique = len({ids[i] for i in candidate[start:start + width]})
            cost += _cost(width, unique, method)
        if cost < best:
            order, best = candidate, cost
            if best == len(groups):
                break
    if order is None:
        return block
    # Move whole rows, including their own last target. No examples are deleted.
    return rows.index_select(0, torch.tensor(order, device="cpu")).split(width)


def _plan_prefix(block, limit):
    """Compare current order, whole-row packing and adjacent shared prefixes."""
    from .prefix import MAX_INPUTS
    width = len(block[0])
    if len(block) == 1 or width == 1:
        return block
    if width * (block[0].shape[1] - 1) > MAX_INPUTS:
        return _plan(block, "adaptive")

    def cost(batches):
        return sum(encoding_counts(b, "prefix", limit)[1] for b in batches)

    # Rows that share an input prefix are adjacent in lexicographic order.
    # Sorting excludes the final label, and moves it with its own example.
    rows = torch.cat(block)
    inputs = rows[:, :-1].tolist()
    order = sorted(range(len(rows)), key=inputs.__getitem__)
    sorted_batches = rows.index_select(0, torch.tensor(order, device="cpu")).split(width)
    return min((block, _plan(block, "adaptive"), sorted_batches), key=cost)


def plan_batches(batches, *, batching="ordered", lookahead=8, method="adaptive", limit=1024):
    """Yield batches from one epoch. Auto changes the order of SGD examples.

    Only consider adjacent batches of identical shape. Keep the original order
    on ties and limit buffering to one group of at most lookahead batches.
    """
    if type(lookahead) is not int or lookahead < 1:
        raise ValueError("lookahead must be a positive integer")
    if batching not in ("ordered", "auto"):
        raise ValueError("unknown batching mode")
    if method not in ("baseline", "adaptive", "grouped", "prefix"):
        raise ValueError("unknown method")
    if batching == "ordered" or method == "baseline" or lookahead == 1:
        yield from batches
        return
    for _, run in groupby(batches, key=lambda b: b.shape):
        while block := list(islice(run, lookahead)):
            if method == "prefix":
                yield from _plan_prefix(block, limit)
            else:
                yield from _plan(block, method)
