"""direct-stream must give exactly the plain SGD update, also with checkpointing, dropout and a chunked loss."""
import copy
import unittest

import torch

try:
    from transformers import GPT2Config, GPT2LMHeadModel
except ImportError:  # pragma: no cover
    GPT2LMHeadModel = None

from dsc_core.sgd import sgd_step


def plain_loss(model, tokens):
    logits = model(tokens).logits[:, :-1]
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())


def chunked_loss(model, tokens, chunk=8):
    from torch.utils.checkpoint import checkpoint
    h = model.transformer(tokens).last_hidden_state[:, :-1]
    targets = tokens[:, 1:]

    def head(hh, tt):
        return torch.nn.functional.cross_entropy(model.lm_head(hh).flatten(0, 1), tt.flatten(), reduction="sum")
    total = sum(checkpoint(head, h[:, s:s + chunk], targets[:, s:s + chunk], use_reentrant=False)
                for s in range(0, h.shape[1], chunk))
    return total / targets.numel()


@unittest.skipIf(GPT2LMHeadModel is None, "transformers not installed")
class DirectStreamTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        cfg = GPT2Config(vocab_size=101, n_positions=64, n_embd=32, n_layer=2, n_head=4)
        cfg._attn_implementation = "sdpa"
        self.base = GPT2LMHeadModel(cfg).double()
        self.tokens = [torch.randint(0, 101, (3, 40)) for _ in range(3)]

    def compare(self, train, checkpointing, loss_fn):
        a, b = copy.deepcopy(self.base), copy.deepcopy(self.base)
        for m in (a, b):
            m.train(train)
            if checkpointing:
                m.gradient_checkpointing_enable(dict(use_reentrant=False))
                m.train()
        opt = torch.optim.SGD(a.parameters(), lr=0.05)
        for i, t in enumerate(self.tokens):
            torch.manual_seed(100 + i)
            loss_fn(a, t).backward()
            opt.step()
            opt.zero_grad()
        with sgd_step(b, 0.05, "direct-stream") as step:
            for i, t in enumerate(self.tokens):
                torch.manual_seed(100 + i)
                step(loss_fn(b, t))
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=1e-12)
        moved = max((p - q).abs().max().item() for p, q in zip(a.parameters(), self.base.parameters()))
        self.assertGreater(moved, 1e-3)
        self.assertTrue(all(p.requires_grad for p in b.parameters()))

    def test_eval(self):
        self.compare(False, False, plain_loss)

    def test_chunked_loss_calls_the_head_several_times(self):
        self.compare(False, False, chunked_loss)

    def test_dropout(self):
        self.compare(True, False, plain_loss)

    def test_checkpointing(self):
        self.compare(True, True, plain_loss)

    def test_checkpointing_and_chunked_loss(self):
        self.compare(True, True, chunked_loss)

    def test_refuses_autocast(self):
        model = copy.deepcopy(self.base).float()
        with sgd_step(model, 0.05, "direct-stream") as step, torch.autocast("cpu", dtype=torch.bfloat16):
            with self.assertRaises(ValueError):
                step(plain_loss(model, self.tokens[0]))

    def test_stochastic_rounding_is_unbiased(self):
        from dsc_core.direct import _round_into
        value = torch.full((200000,), 1.0 + 2 ** -10, dtype=torch.float32)  # between two bfloat16 values
        out = torch.empty_like(value, dtype=torch.bfloat16)
        _round_into(out, value)
        self.assertEqual(set(out.float().unique().tolist()), {1.0, 1.0078125})
        self.assertAlmostEqual(out.float().mean().item(), 1.0 + 2 ** -10, delta=2e-5)

    def test_stochastic_rounding_keeps_nan_and_inf(self):
        from dsc_core.direct import _round_into
        patterns = torch.tensor([0x7fc00000, 0x7fffffff, -1, -65535, 0x7f800000], dtype=torch.int32)
        value = patterns.view(torch.float32).repeat(4000)
        out = torch.empty_like(value, dtype=torch.bfloat16)
        _round_into(out, value)
        self.assertTrue(out.float().view(4000, 5)[:, :4].isnan().all())
        self.assertTrue(out.float().view(4000, 5)[:, 4].isinf().all())

    def test_one_context_per_step_draws_new_rounding_noise(self):
        # A constant update of 0.3 ulp, 50 steps, a new stream_step context each step: every element must move
        # in some steps and not in others (with the same noise each step it moves every step or never).
        from dsc_core.stream import stream_step
        lin = torch.nn.Linear(4, 256, bias=False).to(torch.bfloat16)
        torch.nn.init.constant_(lin.weight, 1.5)
        x = torch.ones(1, 4, dtype=torch.bfloat16)
        moved = torch.zeros_like(lin.weight, dtype=torch.int32)
        for _ in range(50):
            before = lin.weight.detach().clone()
            with stream_step(lin, 1.0) as step:
                step(lin(x).float().sum() * (0.3 * 2 ** -7))
            moved += (lin.weight != before).int()
        self.assertEqual(((moved == 0) | (moved == 50)).sum().item(), 0)
        self.assertAlmostEqual(moved.float().mean().item() / 50, 0.3, delta=0.03)

    def test_bf16_tracks_fp64_sgd(self):
        # A learnable repeated pattern, 60 steps. bfloat16 weights without an fp32 copy, stochastic rounding:
        # the held-out loss must follow the fp64 SGD run (measured gap 0.003 of a 0.71 drop; round-to-nearest
        # bfloat16 SGD drifts 0.028).
        g = torch.Generator().manual_seed(5)
        pattern = torch.randint(0, 101, (16,), generator=g)
        batch, held_out = pattern.repeat(8, 3)[:, :40], pattern.repeat(4, 3)[:, :40]
        a = copy.deepcopy(self.base)
        b = copy.deepcopy(self.base).to(torch.bfloat16)
        opt = torch.optim.SGD(a.parameters(), lr=0.005)
        for _ in range(60):
            plain_loss(a, batch).backward()
            opt.step()
            opt.zero_grad()
        torch.manual_seed(0)
        with sgd_step(b, 0.005, "direct-stream") as step:
            for _ in range(60):
                step(plain_loss(b, batch))
        self.assertTrue(all(p.dtype == torch.bfloat16 for p in b.parameters()))
        start = plain_loss(self.base, held_out).item()
        exact = plain_loss(a, held_out).item()
        rounded = plain_loss(b.double(), held_out).item()
        self.assertLess(abs(rounded - exact), 0.02 * (start - exact))


class AnyModelStreamTest(unittest.TestCase):
    """direct-stream on models other than GPT-2: exact against torch SGD in fp64."""

    def run_pair(self, make, batches, loss_fn, lr=0.05):
        torch.manual_seed(0)
        base = make().double()
        a, b = copy.deepcopy(base), copy.deepcopy(base)
        opt = torch.optim.SGD(a.parameters(), lr=lr)
        for i, t in enumerate(batches):
            torch.manual_seed(100 + i)
            loss_fn(a, t).backward()
            opt.step()
            opt.zero_grad()
        with sgd_step(b, lr, "direct-stream") as step:
            for i, t in enumerate(batches):
                torch.manual_seed(100 + i)
                step(loss_fn(b, t))
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=1e-12)
        moved = max((p - q).abs().max().item() for p, q in zip(a.parameters(), base.parameters()))
        self.assertGreater(moved, 1e-4)

    def test_mlp_on_raw_inputs(self):
        # The first Linear sees an input without gradient: its call is finished by the output tap.
        make = lambda: torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.GELU(), torch.nn.Linear(16, 3))
        data = [(torch.randn(10, 6, dtype=torch.float64), torch.randint(0, 3, (10,))) for _ in range(4)]
        loss = lambda m, d: torch.nn.functional.cross_entropy(m(d[0]), d[1])
        self.run_pair(make, data, loss)

    def test_shared_linear_called_twice(self):
        class Twice(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.inp, self.mid, self.out = torch.nn.Linear(5, 8), torch.nn.Linear(8, 8), torch.nn.Linear(8, 2)

            def forward(self, x):
                h = torch.tanh(self.inp(x))
                return self.out(torch.tanh(self.mid(torch.tanh(self.mid(h)))))
        data = [torch.randn(7, 5, dtype=torch.float64) for _ in range(3)]
        self.run_pair(Twice, data, lambda m, x: m(x).pow(2).mean())

    @unittest.skipIf(GPT2LMHeadModel is None, "transformers not installed")
    def test_llama_tied_and_untied(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        tokens = [torch.randint(0, 97, (2, 24)) for _ in range(3)]
        for tie in (True, False):
            cfg = LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                              tie_word_embeddings=tie)
            cfg._attn_implementation = "sdpa"
            with self.subTest(tie=tie):
                self.run_pair(lambda: LlamaForCausalLM(cfg).train(), tokens, plain_loss)

    @unittest.skipIf(GPT2LMHeadModel is None, "transformers not installed")
    def test_llama_checkpointing(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        cfg = LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
        cfg._attn_implementation = "sdpa"

        def make():
            m = LlamaForCausalLM(cfg)
            m.gradient_checkpointing_enable(dict(use_reentrant=False))
            return m.train()
        self.run_pair(make, [torch.randint(0, 97, (2, 24)) for _ in range(3)], plain_loss)

    def test_bias_free_first_layer_on_raw_inputs(self):
        make = lambda: torch.nn.Sequential(torch.nn.Linear(6, 16, bias=False), torch.nn.Tanh(), torch.nn.Linear(16, 3))
        data = [(torch.randn(10, 6, dtype=torch.float64), torch.randint(0, 3, (10,))) for _ in range(3)]
        self.run_pair(make, data, lambda m, d: torch.nn.functional.cross_entropy(m(d[0]), d[1]))

    def test_unused_branch_is_not_an_error(self):
        class Aux(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.body, self.head, self.aux = torch.nn.Linear(5, 8), torch.nn.Linear(8, 2), torch.nn.Linear(8, 3)

            def forward(self, x):
                h = torch.tanh(self.body(x))
                self.aux(h)  # computed, never used by the loss
                return self.head(h)
        self.run_pair(Aux, [torch.randn(7, 5, dtype=torch.float64) for _ in range(3)], lambda m, x: m(x).pow(2).mean())

    def test_weight_read_outside_its_module_raises(self):
        class Functional(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb, self.mix = torch.nn.Embedding(11, 6), torch.nn.Linear(6, 6)

            def forward(self, ids):
                return torch.nn.functional.linear(torch.tanh(self.mix(self.emb(ids))), self.emb.weight)
        model = Functional().double()
        ids = torch.randint(0, 11, (4, 5))
        with sgd_step(model, 0.1, "direct-stream") as step:
            with self.assertRaises(RuntimeError):
                step(torch.nn.functional.cross_entropy(model(ids).flatten(0, 1), ids.flatten()))


if __name__ == "__main__":
    unittest.main()
