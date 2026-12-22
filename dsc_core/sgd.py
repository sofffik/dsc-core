"""Plain SGD and AdamW for one dense backward pass per update."""
from contextlib import contextmanager
import math

import torch


@contextmanager
def sgd_step(model, lr, update="standard"):
    """Yield a function that backpropagates one loss and applies plain SGD.

    In-backward mode requires a single graph without recomputation, gradient
    accumulation across passes, gradient transforms or distributed reducers.
    On backward failure some parameters may already have been updated.

    Direct mode is for stock GPT-2 with tied embeddings. It stages
    projection inputs and output gradients for one update after backward.
    Direct-stream works for any model built from nn.Linear / nn.Embedding
    (and GPT-2 Conv1D): each matrix update is applied as soon as backward has
    finished with that matrix, also with gradient checkpointing, a projection
    called several times per step, and bfloat16 weights (stochastic rounding).
    """
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    if update == "direct":
        from .direct import _direct_step
        with _direct_step(model, lr) as step:
            yield step
        return
    if update == "direct-stream":
        from .stream import stream_step
        with stream_step(model, lr) as step:
            yield step
        return
    if update not in ("standard", "in-backward"):
        raise ValueError("invalid SGD update mode")
    params = list(model.parameters())  # deduplicates tied weights
    if not any(p.requires_grad for p in params):
        raise ValueError("model has no trainable parameters")
    handles = []
    model.zero_grad(set_to_none=True)
    try:
        if update == "standard":
            optimizer = torch.optim.SGD(params, lr=lr, foreach=False)

            def step(loss):
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        else:
            @torch.no_grad()
            def apply(parameter):
                # PyTorch calls this after all contributions to this leaf
                # have accumulated, including both uses of a tied embedding.
                parameter.add_(parameter.grad, alpha=-lr)
                parameter.grad = None

            for param in params:
                if param.requires_grad:
                    handles.append(param.register_post_accumulate_grad_hook(apply))

            def step(loss):
                loss.backward()

        yield step
    finally:
        for handle in handles:
            handle.remove()
        model.zero_grad(set_to_none=True)


def resolve_weight_decay(optimizer, weight_decay=None):
    """Return the effective weight decay for one of the supported optimizers."""
    if optimizer not in ("sgd", "adamw"):
        raise ValueError("optimizer must be sgd or adamw")
    if weight_decay is None:
        return 0.01 if optimizer == "adamw" else 0.0
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if optimizer == "sgd" and weight_decay != 0:
        raise ValueError("nonzero weight_decay requires AdamW")
    return float(weight_decay)


def select_update(model, update, optimizer, batch_size, length):
    """Choose once per fit. Compare factors with the matrix gradients they replace.

    Use the configured full batch as an upper bound on input positions.
    This is a storage heuristic, not an estimate of total process memory.
    """
    if optimizer not in ("sgd", "adamw"):
        raise ValueError("optimizer must be sgd or adamw")
    if update not in ("standard", "in-backward", "direct", "direct-stream", "auto"):
        raise ValueError("invalid update mode")
    if optimizer == "adamw" and update not in ("standard", "auto"):
        raise ValueError("AdamW requires standard updates")
    info = dict(requested_update=update, update=update, update_reason="explicit")
    if update != "auto":
        return info
    if optimizer == "adamw":
        return dict(info, update="standard", update_reason="adamw")
    if any(type(n) is not int or n <= 0 for n in (batch_size, length)):
        raise ValueError("batch_size and length must be positive integers")
    from .direct import _projections
    try:
        layers, head, embedding = _projections(model)
    except ModuleNotFoundError as exc:
        if exc.name != "transformers":
            raise
        return dict(info, update="standard", update_reason="unsupported_model")
    except ValueError:
        return dict(info, update="standard", update_reason="unsupported_model")
    weights = [m.weight for m in [*layers, head]]
    # The tied embedding contributes its input IDs and output gradient too.
    per_token = sum(sum(w.shape) * w.element_size() for w in weights)
    per_token += 8 + embedding.embedding_dim * embedding.weight.element_size()
    factors = batch_size * length * per_token
    # The output head and input embedding share one parameter. Count the
    # dense gradient for that matrix once, like all the other projections.
    gradients = [w.numel() * w.element_size() for w in weights]
    dense_bytes = sum(gradients)
    fits = factors <= dense_bytes
    return dict(info, update="direct" if fits else "in-backward",
                update_reason="short_context" if fits else "factor_memory",
                factor_bytes=factors, matrix_gradient_bytes=dense_bytes,
                largest_gradient_bytes=max(gradients))


@contextmanager
def training_step(model, lr, update="standard", optimizer="sgd", weight_decay=None):
    """Yield step(loss) for one fit with plain SGD or standard AdamW.

    AdamW keeps its moments across steps in this context. A fresh context
    starts a new optimizer even when the model came from a saved checkpoint.
    """
    decay = resolve_weight_decay(optimizer, weight_decay)
    if optimizer == "sgd":
        with sgd_step(model, lr, update) as step:
            yield step
        return
    if update != "standard":
        raise ValueError("AdamW requires standard updates")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    params = list(model.parameters())
    if not any(p.requires_grad for p in params):
        raise ValueError("model has no trainable parameters")
    adamw = torch.optim.AdamW(params, lr=lr, weight_decay=decay, foreach=False)

    def step(loss):
        loss.backward()
        adamw.step()
        adamw.zero_grad(set_to_none=True)

    adamw.zero_grad(set_to_none=True)
    try:
        yield step
    finally:
        adamw.zero_grad(set_to_none=True)
        # The caller may still hold step after leaving the context.
        adamw.state.clear()
