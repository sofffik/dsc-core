"""Plain SGD for a single dense backward pass per independent update."""
from contextlib import contextmanager
import math

import torch


@contextmanager
def sgd_step(model, lr, update="standard"):
    """Yield a function that backpropagates one loss and applies plain SGD.

    In-backward mode requires a single graph without recomputation, gradient
    accumulation across passes, gradient transforms or distributed reducers.
    On backward failure some parameters may already have been updated.

    Direct mode is for stock CPU GPT-2 with tied embeddings. It stages
    projection inputs and output gradients for one update after backward.
    """
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    if update == "direct":
        from .direct import _direct_step
        with _direct_step(model, lr) as step:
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
