"""Exact shared-prompt forward for a group of completions (GRPO / PPO / best-of-n training), any HF decoder.

K completions of one prompt are usually trained as K sequences of P + C tokens, so the prompt runs K times.
Here the prompt runs once: the token stream is [prompt, completion 1, ..., completion K] (P + K (C - 1)
positions), every projection, MLP and norm sees each prompt token once, and only attention knows the layout:
the prompt attends causally to itself, and every completion token attends to the whole prompt and causally to
its own completion. Positions are the ones each sequence would have alone, so log-probabilities and gradients are
those of the K separate sequences (up to float rounding).

The first call switches the model's attention implementation to a wrapper that behaves exactly like the original
for every ordinary call (masks included) and packs only when called from here.

Works with any transformers decoder that dispatches attention through ALL_ATTENTION_FUNCTIONS (Llama, Qwen2/3,
Mistral, Gemma without sliding layers, ...), with gradient checkpointing, and with dsc_core's direct-stream
updates (each projection is called once per layer, so nothing extra is held).
"""
import torch
import torch.nn.functional as F

_PREFIX = "dsc_shared_prefix_"


def _repeat_heads(x, n):
    return x if n == 1 else x.repeat_interleave(n, dim=1)


def _attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, dsc_layout=None, **kwargs):
    """query (1, Hq, N, d), key/value (1, Hkv, N, d) for the packed stream; returns (1, N, Hq, d).

    Without dsc_layout (any ordinary call) this is the model's original attention, unchanged."""
    if dsc_layout is None:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        original = module.config._attn_implementation[len(_PREFIX):]
        fn = ALL_ATTENTION_FUNCTIONS[original] if original != "eager" else _eager(module)
        return fn(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    if dropout:
        raise ValueError("shared-prefix attention does not support attention dropout")
    if kwargs.get("sliding_window"):
        raise ValueError("shared-prefix attention does not support sliding-window layers")
    n = query.shape[1] // key.shape[1]
    key, value = _repeat_heads(key, n), _repeat_heads(value, n)
    if isinstance(dsc_layout, torch.Tensor):  # a prefix tree: each node sees its ancestors and itself
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=dsc_layout, scale=scaling)
        return out.transpose(1, 2).contiguous(), None
    P, K, C = dsc_layout
    qp, kp, vp = query[:, :, :P], key[:, :, :P], value[:, :, :P]
    out = [F.scaled_dot_product_attention(qp, kp, vp, is_causal=True, scale=scaling)]
    if C:
        # (1, H, K*C, d) -> (K, H, C, d)
        split = lambda t: t[0, :, P:].unflatten(1, (K, C)).transpose(0, 1)
        qb, kb, vb = split(query), split(key), split(value)
        keys = torch.cat([kp.expand(K, -1, -1, -1), kb], 2)
        values = torch.cat([vp.expand(K, -1, -1, -1), vb], 2)
        mask = torch.ones(C, P + C, dtype=torch.bool, device=query.device)
        mask[:, P:] = torch.ones(C, C, dtype=torch.bool, device=query.device).tril()
        ob = F.scaled_dot_product_attention(qb, keys, values, attn_mask=mask, scale=scaling)
        out.append(ob.transpose(0, 1).flatten(1, 2)[None])
    return torch.cat(out, 2).transpose(1, 2).contiguous(), None


def _eager(module):
    import importlib
    return importlib.import_module(type(module).__module__).eager_attention_forward


def _install(model):
    """Route the model's attention through _attention, which is the original attention unless a call passes
    dsc_layout. The switch stays: gradient checkpointing recomputes layers during backward, after this call."""
    config = model.config
    if config._attn_implementation.startswith(_PREFIX):
        return
    from transformers import AttentionInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
    original = config._attn_implementation
    name = _PREFIX + original
    AttentionInterface.register(name, _attention)
    if original in ALL_MASK_ATTENTION_FUNCTIONS._global_mapping:  # ordinary calls keep their masks
        AttentionMaskInterface.register(name, ALL_MASK_ATTENTION_FUNCTIONS[original])
    config._attn_implementation = name


def _wide(x):
    return x if x.dtype == torch.float64 else x.float()


def group_logprobs(model, prompt, completions, logits_budget=1 << 25):
    """Log-probabilities (K, C) of each completion token given the prompt and the completion's earlier tokens.

    prompt: (P,) token ids; completions: (K, C) token ids (pad on the right and mask the padded log-probs in the
    loss: a pad only affects positions after it). Differentiable; the same values and gradients as running the K
    sequences prompt + completion separately. At most `logits_budget` vocabulary scores exist at a time.
    """
    prompt = prompt.reshape(-1)
    K, C = completions.shape
    P = prompt.numel()
    if P < 1 or C < 1:
        raise ValueError("need a non-empty prompt and completions")
    dev = model.get_input_embeddings().weight.device
    prompt, completions = prompt.to(dev), completions.to(dev)
    Cin = C - 1  # the last completion token is only a target
    ids = torch.cat([prompt, completions[:, :Cin].reshape(-1)])[None]
    pos = torch.cat([torch.arange(P, device=dev), (P + torch.arange(Cin, device=dev)).repeat(K)])[None]
    _install(model)
    h = model.base_model(input_ids=ids, position_ids=pos, use_cache=False,
                         dsc_layout=(P, K, Cin)).last_hidden_state[0]
    # Position predicting completion token t: the last prompt token for t = 0, else completion token t - 1.
    rows = P + torch.arange(K, device=dev)[:, None] * Cin + torch.arange(Cin, device=dev)[None]
    rows = torch.cat([torch.full((K, 1), P - 1, device=dev), rows], 1)
    head = model.get_output_embeddings()
    vocab = head.weight.shape[0]
    chunk = max(1, logits_budget // (vocab * K))

    def piece(hh, tt):
        return torch.log_softmax(_wide(head(hh)), -1).gather(-1, tt[..., None])[..., 0]
    from torch.utils.checkpoint import checkpoint
    hidden = h[rows]  # (K, C, width)
    return torch.cat([checkpoint(piece, hidden[:, s:s + chunk], completions[:, s:s + chunk], use_reentrant=False)
                      for s in range(0, C, chunk)], 1)


def separate_logprobs(model, prompt, completions):
    """Reference: the same log-probabilities from K separate sequences (no sharing)."""
    prompt = prompt.reshape(-1)
    K, C = completions.shape
    P = prompt.numel()
    seqs = torch.cat([prompt.expand(K, -1), completions], 1)
    logits = _wide(model(seqs[:, :-1], use_cache=False).logits[:, P - 1:])
    return torch.log_softmax(logits, -1).gather(-1, completions[..., None])[..., 0]


def tree_loss(model, tree, targets, logits_budget=1 << 25):
    """Mean next-token loss of the rows of a prefix tree (dsc_core.prefix.plan) for any HF decoder: every
    distinct prefix runs once, each node attends to its ancestors, positions restart on every path."""
    dev = model.get_input_embeddings().weight.device
    size = len(tree.ids)
    paths = torch.tensor(tree.paths, dtype=torch.long, device=dev)
    # A node's first path lists all its ancestors; later entries of that path have larger indices.
    columns = paths[tree.owners]
    allowed = torch.zeros(size, size, dtype=torch.bool, device=dev)
    allowed.scatter_(1, columns, columns <= torch.arange(size, device=dev)[:, None])
    _install(model)
    h = model.base_model(input_ids=torch.tensor([tree.ids], device=dev),
                         position_ids=torch.tensor([tree.depths], device=dev), use_cache=False,
                         dsc_layout=allowed).last_hidden_state[0]
    head = model.get_output_embeddings()
    targets = targets.to(dev)
    rows, length = paths.shape
    chunk = max(1, logits_budget // (head.weight.shape[0] * rows))
    from torch.utils.checkpoint import checkpoint

    def piece(hh, tt):
        return F.cross_entropy(_wide(head(hh)).flatten(0, 1), tt.flatten(), reduction="sum")
    total = sum(checkpoint(piece, h[paths[:, s:s + chunk]], targets[:, s:s + chunk], use_reentrant=False)
                for s in range(0, length, chunk))
    return total / targets.numel()


def model_limit(model):
    """Longest context of a supported model (a transformers decoder with a language-model head)."""
    config = getattr(model, "config", None)
    if config is None or not hasattr(model, "base_model") or model.get_output_embeddings() is None:
        raise ValueError("prefix needs a transformers causal language model")
    if getattr(config, "add_cross_attention", False) or getattr(config, "sliding_window", None) and \
            getattr(config, "use_sliding_window", True):
        raise ValueError("prefix does not support cross-attention or sliding-window models")
    if len({p.device for p in model.parameters()}) != 1:
        raise ValueError("prefix needs the model on one device")
    for name in ("max_position_embeddings", "n_positions"):
        if getattr(config, name, None):
            return getattr(config, name)
    raise ValueError("model config has no position limit")
