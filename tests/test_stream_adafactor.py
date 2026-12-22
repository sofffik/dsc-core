"""Streamed Adafactor must give the transformers Adafactor update (no momentum, fixed lr) without matrix gradients."""
import copy
import unittest

import torch

try:
    from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM
    from transformers.optimization import Adafactor as Reference
except ImportError:  # pragma: no cover
    GPT2LMHeadModel = None

from dsc_core.stream import Adafactor, stream_step
try:
    from test_direct_stream import chunked_loss, plain_loss  # unittest discover -s tests
except ImportError:
    from tests.test_direct_stream import chunked_loss, plain_loss  # python -m unittest tests.<module>


def causal(model, tokens):
    logits = model(tokens).logits[:, :-1]
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())


@unittest.skipIf(GPT2LMHeadModel is None, "transformers not installed")
class StreamAdafactorTest(unittest.TestCase):
    lr = 0.01

    def compare(self, base, data, loss_fn, ckpt=False, wd=0.0, cache_bytes=320 << 20):
        a, b = copy.deepcopy(base), copy.deepcopy(base)
        if ckpt:
            for m in (a, b):
                m.gradient_checkpointing_enable(dict(use_reentrant=False))
                m.train()
        ref = Reference(a.parameters(), lr=self.lr, relative_step=False, scale_parameter=False,
                        warmup_init=False, weight_decay=wd)
        for x in data:
            loss_fn(a, x).backward()
            ref.step()
            ref.zero_grad()
        opt = Adafactor(weight_decay=wd, cache_bytes=cache_bytes)
        with stream_step(b, self.lr, opt) as step:
            for x in data:
                step(loss_fn(b, x))
        for (n, p), q in zip(a.named_parameters(), b.parameters()):
            # The attention key bias has an exactly zero true gradient (softmax ignores a shift); both optimizers
            # divide rounding noise by its own RMS there, so only that tensor gets a loose bound.
            tol = 1e-6 if n.endswith("c_attn.bias") else 1e-11
            torch.testing.assert_close(p, q, rtol=0, atol=tol, msg=lambda m: n + " " + m)
        moved = max((p - q).abs().max().item() for p, q in zip(a.parameters(), base.parameters()))
        self.assertGreater(moved, 1e-4)

    def gpt2(self):
        torch.manual_seed(0)
        cfg = GPT2Config(vocab_size=101, n_positions=64, n_embd=32, n_layer=2, n_head=4,
                         resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
        return GPT2LMHeadModel(cfg).double().eval(), [torch.randint(0, 101, (3, 40)) for _ in range(4)]

    def test_gpt2_tied(self):
        self.compare(*self.gpt2(), plain_loss)

    def test_gpt2_chunked_checkpointed_weight_decay(self):
        self.compare(*self.gpt2(), chunked_loss, ckpt=True, wd=0.1)

    def test_llama_untied_rebuilt_blocks(self):
        torch.manual_seed(1)
        cfg = LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                          tie_word_embeddings=False)
        model = LlamaForCausalLM(cfg).double().eval()
        self.compare(model, [torch.randint(0, 97, (2, 30)) for _ in range(3)], causal, cache_bytes=0)

    def test_llama_untied(self):
        torch.manual_seed(1)
        cfg = LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                          tie_word_embeddings=False)
        model = LlamaForCausalLM(cfg).double().eval()
        self.compare(model, [torch.randint(0, 97, (2, 30)) for _ in range(3)], causal)

    def test_mlp_reused_layer_and_raw_input(self):
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a, self.b = torch.nn.Linear(6, 16, bias=False), torch.nn.Linear(16, 16)
                self.c = torch.nn.Linear(16, 3)

            def forward(self, x):
                return self.c(torch.tanh(self.b(torch.tanh(self.b(torch.tanh(self.a(x)))))))
        torch.manual_seed(2)
        data = [torch.randn(9, 6, dtype=torch.float64) for _ in range(3)]
        self.compare(Net().double(), data, lambda m, x: m(x).pow(2).mean())

    def test_convolution_parameter(self):
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv1d(3, 5, 3)
                self.out = torch.nn.Linear(5 * 6, 2)

            def forward(self, x):
                return self.out(torch.tanh(self.conv(x)).flatten(1))
        torch.manual_seed(4)
        data = [torch.randn(4, 3, 8, dtype=torch.float64) for _ in range(3)]
        self.compare(Net().double(), data, lambda m, x: m(x).pow(2).mean())

    def test_block_split_matches(self):
        import dsc_core.stream as s
        old = s._BLOCK
        s._BLOCK = 50  # force many row blocks
        try:
            self.compare(*self.gpt2(), plain_loss, cache_bytes=0)  # rebuild every block in each pass
        finally:
            s._BLOCK = old


if __name__ == "__main__":
    unittest.main()
