"""Independent PyTorch control for the 16-byte causal Transformer benchmark."""

import torch
from torch import nn


WINDOW = 16


class ByteReference(nn.Module):
    """Standard PyTorch encoder layers with an optional final-query control."""

    def __init__(self, width=192, heads=6, layers=3):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (width, heads, layers)) or width % heads:
            raise ValueError("positive dimensions required, with width divisible by heads")
        self.config = (width, heads, layers)
        self.embedding = nn.Embedding(256, width)
        self.position = nn.Parameter(torch.randn(WINDOW, width) * 0.02)
        self.layers = nn.ModuleList()
        for _ in range(layers):
            layer = nn.TransformerEncoderLayer(
                d_model=width, nhead=heads, dim_feedforward=4 * width,
                dropout=0.0, activation="gelu", batch_first=True, norm_first=True, bias=True,
            )
            # Keep biases in the feed-forward network and both layer norms.
            layer.self_attn.in_proj_bias = None
            layer.self_attn.out_proj.bias = None
            self.layers.append(layer)
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 256)
        self.register_buffer("causal_mask", torch.ones(WINDOW, WINDOW, dtype=torch.bool).triu(1),
                             persistent=False)

    def forward(self, x, *, last_only=False):
        if x.ndim != 2 or x.shape[1] != WINDOW:
            raise ValueError(f"expected rows of {WINDOW} byte IDs")
        hidden = self.embedding(x) + self.position
        for index, layer in enumerate(self.layers):
            if last_only and index == len(self.layers) - 1:
                # The final causal query can attend to the whole window.
                norm = layer.norm1(hidden)
                attention, _ = layer.self_attn(norm[:, -1:], norm, norm, need_weights=False)
                final = hidden[:, -1] + attention[:, 0]
                final = final + layer.linear2(layer.activation(layer.linear1(layer.norm2(final))))
                return self.output(self.norm(final))
            hidden = layer(hidden, src_mask=self.causal_mask, is_causal=True)
        return self.output(self.norm(hidden[:, -1]))

    def parameter_pairs(self, model):
        """Yield matching parameters by role, independently of registration order."""
        if model.config != self.config:
            raise ValueError("Transformer configurations differ")
        yield self.embedding.weight, model.embedding.weight
        yield self.position, model.position
        for layer, block in zip(self.layers, model.blocks, strict=True):
            yield layer.self_attn.in_proj_weight, block.qkv.weight
            yield layer.self_attn.out_proj.weight, block.project.weight
            for target, source in ((layer.norm1, block.norm), (layer.norm2, block.ff[0]),
                                   (layer.linear1, block.ff[1]), (layer.linear2, block.ff[3])):
                yield target.weight, source.weight
                yield target.bias, source.bias
        yield self.norm.weight, model.readout[0].weight
        yield self.norm.bias, model.readout[0].bias
        yield self.output.weight, model.readout[1].weight
        yield self.output.bias, model.readout[1].bias

    @torch.no_grad()
    def copy_from_dsc(self, model):
        """Copy the starting weights into this model's current dtype and device."""
        for target, source in self.parameter_pairs(model):
            target.copy_(source)
        return self
