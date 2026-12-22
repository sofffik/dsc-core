"""Share deterministic GPT-2 input prefixes within a single training batch."""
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


def model_limit(model):
    from transformers import GPT2LMHeadModel

    if (type(model) is not GPT2LMHeadModel or model.config.add_cross_attention
            or model.config._attn_implementation not in ("eager", "sdpa")
            or model.is_gradient_checkpointing or torch.is_autocast_enabled("cpu")
            or torch.is_autocast_enabled("cuda")
            or len({p.device for p in model.parameters()}) != 1
            or any(p.device.type not in ("cpu", "cuda") or p.dtype not in (torch.float32, torch.float64)
                   for p in model.parameters())):
        raise ValueError("prefix requires stock GPT-2 on one CPU or CUDA device in float32 or "
                         "float64 with eager or SDPA attention, no checkpointing or autocast")
    return model.config.n_positions


def tree_loss(model, tree, targets):
    """One causal distribution per node, one supervised loss per original target."""
    size = len(tree.ids)
    device = model.transformer.wte.weight.device
    paths = torch.tensor(tree.paths, dtype=torch.long, device=device)
    dtype = model.transformer.wte.weight.dtype
    mask = torch.full((size, size), torch.finfo(dtype).min, dtype=dtype, device=device)
    # Insertion order places every parent before its children. A triangle
    # alone would leak tokens from earlier siblings. Allow only ancestors
    # (including the node itself), with logical positions reset on each path.
    # Each node's first path lists all its ancestors once. Mask the rest
    # of that path, whose nodes necessarily have greater indices.
    columns = paths[tree.owners]
    future = columns > torch.arange(size, device=device)[:, None]
    mask.scatter_(1, columns, future.to(dtype) * torch.finfo(dtype).min)
    logits = model(input_ids=torch.tensor([tree.ids], device=device),
                   position_ids=torch.tensor([tree.depths], device=device),
                   attention_mask=mask[None, None], use_cache=False).logits[0]
    logp = logits.log_softmax(dim=-1)
    return -logp[paths, targets.to(device)].mean()
