"""Plan a prefix tree over the rows of a batch (the model side is dsc_core.shared_prefix.tree_loss)."""
from typing import NamedTuple

import torch


MAX_INPUTS = 4096
MAX_NODES = 1024


class Tree(NamedTuple):
    ids: list
    depths: list
    paths: list
    owners: list
    leaves: int


def plan(inputs, limit):
    """Return a bounded prefix tree only if it beats adaptive by at least 1/8."""
    batch, length = inputs.shape
    # Bound Python planning and the quadratic 4-D attention mask separately.
    if batch < 2 or length < 2 or inputs.numel() > MAX_INPUTS:
        return None
    if len(set(inputs[:, 0].tolist())) == batch:
        return None
    cap = min(limit, MAX_NODES)
    nodes, ids, depths, paths = {}, [], [], []
    owners = []
    for row in inputs.tolist():
        parent = -1
        path = []
        for depth, token in enumerate(row):
            key = (parent, token)
            if key not in nodes:
                if len(ids) >= cap:
                    return None
                nodes[key] = len(ids)
                owners.append(len(paths))
                ids.append(token)
                depths.append(depth)
            parent = nodes[key]
            path.append(parent)
        paths.append(path)
    leaves = len({path[-1] for path in paths})
    adaptive = leaves if 8 * leaves <= 7 * batch else batch
    if 8 * len(ids) > 7 * adaptive * length:
        return None
    return Tree(ids, depths, paths, owners, leaves)


def tree_of(rows):
    """Prefix tree over token rows of any lengths (no size limit; for whole conversation trees). Pass targets
    to tree_loss right-padded with -100 to the longest row."""
    nodes, ids, depths, paths, owners = {}, [], [], [], []
    for row in rows:
        parent, path = -1, []
        for depth, token in enumerate(row):
            key = (parent, int(token))
            if key not in nodes:
                nodes[key] = len(ids)
                owners.append(len(paths))
                ids.append(int(token))
                depths.append(depth)
            parent = nodes[key]
            path.append(parent)
        if not path:
            raise ValueError("tree_of needs rows of at least one token")
        paths.append(path)
    return Tree(ids, depths, paths, owners, len({path[-1] for path in paths}))

