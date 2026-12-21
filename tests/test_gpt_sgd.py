"""Compare ordinary SGD with parameter updates during backpropagation."""
import copy
from types import SimpleNamespace
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from dsc_core.sgd import sgd_step
    from dsc_core.tune_gpt2 import fine_tune

    class TiedLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(32, 8)
            self.layer = torch.nn.Linear(8, 8)
            self.head = torch.nn.Linear(8, 32)
            self.head.weight = self.embed.weight
            self.head.bias.requires_grad_(False)

        def forward(self, *, input_ids, use_cache):
            x = self.layer(self.embed(input_ids).cumsum(1)).tanh()
            return SimpleNamespace(logits=self.head(x))


@unittest.skipUnless(torch is not None, "install the torch extra")
class SGDTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(148)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        # Two identical inputs with different final targets, two distinct
        # inputs and a mixture of short and full windows at the end.
        self.sequences = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 9, 7, 8],
                          [6, 7, 8, 9, 10], [7, 8, 9, 10, 11, 12, 13]]

    def compare(self, model, method, atol):
        reference = copy.deepcopy(model)
        opts = dict(batch_size=4, length=3, epochs=2, method=method, lr=0.005)
        standard = fine_tune(reference, self.sequences, update="standard", **opts)
        fast = fine_tune(model, self.sequences, update="in-backward", **opts)
        self.assertGreaterEqual(fast["steps"], 3)
        for key in ("steps", "targets", "rows", "encoded"):
            self.assertEqual(fast[key], standard[key])
        self.assertEqual(fast["targets"], 2 * sum(len(s) - 1 for s in self.sequences))
        self.assertAlmostEqual(fast["mean_nll"], standard["mean_nll"], delta=atol)
        for p, q in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=atol, rtol=0)
            self.assertIsNone(p.grad)
            self.assertIsNone(q.grad)

    def test_tied_weights_frozen_bias_and_short_tails(self):
        for method in ("baseline", "adaptive"):
            with self.subTest(method=method):
                model = TiedLM().double()
                bias = model.head.bias.detach().clone()
                weight = model.embed.weight.detach().clone()
                self.compare(model, method, 1e-12)
                self.assertIs(model.embed.weight, model.head.weight)
                self.assertTrue(torch.equal(model.head.bias, bias))
                self.assertFalse(torch.equal(model.embed.weight, weight))

    def test_tiny_transformers_gpt2(self):
        try:
            from transformers import GPT2Config, GPT2LMHeadModel
        except ModuleNotFoundError as exc:
            if exc.name != "transformers":
                raise
            self.skipTest("install the gpt2 extra")
        config = GPT2Config(vocab_size=32, n_positions=8, n_layer=2, n_head=2, n_embd=16)
        model = GPT2LMHeadModel(config)
        self.assertIs(model.transformer.wte.weight, model.lm_head.weight)
        self.compare(model, "adaptive", 1e-6)

    def test_cleanup_after_normal_and_exceptional_exit(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                model = torch.nn.Linear(2, 1)
                x = torch.ones(1, 2)

                def train():
                    with sgd_step(model, 0.01, "in-backward") as step:
                        step(model(x).sum())
                        if fail:
                            raise RuntimeError("interrupted")

                if fail:
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        train()
                else:
                    train()
                before = [p.detach().clone() for p in model.parameters()]
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                # An unrelated backward must accumulate regular gradients
                # without any optimizer action after leaving the context.
                model(x).sum().backward()
                for p, original in zip(model.parameters(), before, strict=True):
                    self.assertTrue(torch.equal(p, original))
                    torch.testing.assert_close(p.grad, torch.ones_like(p))

    def test_unknown_update_rejected(self):
        with self.assertRaises(ValueError):
            fine_tune(TiedLM(), self.sequences, batch_size=4, length=3, update="unknown")
