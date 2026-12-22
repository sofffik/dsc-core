"""Duplicate-aware next-token loss for independent, unpadded causal LM chunks."""
import torch
from torch.nn import functional as F


def _could_group(x):
    """Bound the number of distinct rows using CPU int64 row sums."""
    if len(x) == 1:
        return False
    # Equal rows always have equal sums. Collisions (including overflow)
    # can only trigger an extra full comparison, never merge different rows.
    sums = x.numpy().sum(axis=1)
    return len(set(sums.tolist())) * 8 <= len(x) * 7


def causal_loss(model, tokens, method="adaptive"):
    """Return (mean loss over every predicted token, number of encoded rows).

    Pass a CPU long tensor of shape [B, T+1] with no padding or masked labels.
    The single-device model must return .logits for all T positions, reset
    positions per row and have deterministic, independent rows in eval mode.
    Evaluation mode disables standard dropout and still permits gradients.

    Baseline encodes every row. Grouped merges identical T-token inputs.
    Adaptive uses grouping when it can eliminate at least one row in eight.
    Prefix also shares partial inputs (any transformers decoder without sliding windows).
    No activations are cached across calls.
    """
    loss, rows, _ = causal_loss_stats(model, tokens, method)
    return loss, rows


def causal_loss_stats(model, tokens, method="adaptive"):
    """Return mean loss, logical encoded rows and actual encoded positions."""
    if method not in ("baseline", "adaptive", "grouped", "prefix"):
        raise ValueError("method must be baseline, adaptive, grouped or prefix")
    if not isinstance(model, torch.nn.Module):
        raise TypeError("expected a PyTorch module")
    if any(module.training for module in model.modules()):
        raise ValueError("call model.eval() before causal_loss to disable dropout")
    if not isinstance(tokens, torch.Tensor) or tokens.dtype != torch.long:
        raise TypeError("tokens must be a torch.long tensor")
    if tokens.device.type != "cpu":
        raise ValueError("tokens must be on the CPU")
    if tokens.ndim != 2 or tokens.shape[0] == 0 or tokens.shape[1] < 2:
        raise ValueError("expected a nonempty [B, T+1] tensor with T >= 1")
    low, high = torch.aminmax(tokens)
    vocab = getattr(getattr(model, "config", None), "vocab_size", None)
    if low < 0 or (vocab is not None and high >= vocab):
        raise ValueError("token ID outside the vocabulary")

    x = tokens[:, :-1].contiguous()
    batch, length = x.shape
    if method == "prefix":
        from .prefix import plan
        from .shared_prefix import model_limit, tree_loss
        limit = model_limit(model)
        if length > limit:
            raise ValueError("context exceeds the model position limit")
        tree = plan(x, limit)
        if tree is not None:
            return tree_loss(model, tree, tokens[:, 1:]), tree.leaves, len(tree.ids)
        method = "adaptive"
    inverse = None
    if method == "grouped" or (method == "adaptive" and _could_group(x)):
        rows, idx = torch.unique(x, dim=0, return_inverse=True)
        if method == "grouped" or len(rows) * 8 <= batch * 7:
            x, inverse = rows, idx

    param = next(model.parameters(), None)
    device = param.device if param is not None else next(model.buffers(), tokens).device
    x = x.to(device)
    logits = model(input_ids=x, use_cache=False).logits
    if logits.ndim != 3 or logits.shape[:2] != x.shape or high >= logits.shape[-1]:
        raise ValueError("expected logits of shape [encoded rows, T, vocabulary size]")
    if inverse is None:
        y = tokens[:, 1:].reshape(-1).to(device)
        return F.cross_entropy(logits.flatten(0, 1), y), batch, batch * length

    # Select one scalar per original target. A single indexing operation
    # accumulates gradients into the shared distributions without expanding
    # the vocabulary dimension or building separate prefix and final gradients.
    # The indexed backward sums repeated targets. At low precision that
    # accumulation can stall, e.g. after 256 equal contributions in bfloat16.
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    logp = F.log_softmax(logits, dim=-1, dtype=dtype)
    positions = torch.arange(length, device=device)
    selected = logp[inverse.to(device)[:, None], positions, tokens[:, 1:].to(device)]
    return -selected.mean(), len(x), len(x) * length
