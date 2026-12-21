"""Exercise direct matrix updates on tiny offline GPT-2 checkpoints."""
import copy
import unittest

try:
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
except ModuleNotFoundError as exc:
    if exc.name not in ("torch", "transformers"):
        raise
    torch = None
else:
    from dsc_core.causal import causal_loss
    from dsc_core.sgd import select_update, sgd_step
    from dsc_core.tune_gpt2 import fine_tune


@unittest.skipUnless(torch is not None, "install the gpt2 extra")
class DirectTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(711)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cfg = GPT2Config(vocab_size=32, n_positions=8, n_layer=2, n_head=2, n_embd=16)
        self.model = GPT2LMHeadModel(cfg).eval()

    def state(self):
        params = [(name, id(p), p.requires_grad) for name, p in self.model.named_parameters()]
        hooks = [(tuple(m._forward_pre_hooks), tuple(m._forward_hooks)) for m in self.model.modules()]
        return params, hooks

    def assert_restored(self, before):
        self.assertEqual(self.state(), before)
        self.assertIs(self.model.transformer.wte.weight, self.model.lm_head.weight)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_auto_uses_configured_batch_and_preserves_every_target(self):
        # Two small blocks, each with four projections, one tied LM head.
        per_token = 4 * (2 * (64 + 32 + 80 + 80) + 48 + 16) + 8
        for size, length, update in ((1, 1, "direct"), (2, 3, "direct"), (2, 6, "in-backward")):
            with self.subTest(size=size, length=length):
                before = self.state()
                ref = copy.deepcopy(self.model)
                inputs = [[1, 1, 1, 3, 4], [1, 1, 1, 7, 8]]
                opts = dict(batch_size=size, length=length, lr=0.002)
                result = fine_tune(self.model, inputs, update="auto", **opts)
                expected = fine_tune(ref, inputs, update=update, **opts)
                self.assertEqual(result["requested_update"], "auto")
                self.assertEqual(result["update"], update)
                self.assertEqual(result["factor_bytes"], per_token * size * length)
                self.assertEqual(result["largest_gradient_bytes"], 16 * 64 * 4)
                self.assertEqual(result["matrix_gradient_bytes"], (2 * 12 * 16 * 16 + 32 * 16) * 4)
                self.assertEqual(result["factor_bytes"] <= result["matrix_gradient_bytes"],
                                 update == "direct")
                self.assertEqual(result["targets"], 8)
                self.assertEqual(result["mean_nll"], expected["mean_nll"])
                for a, b in zip(self.model.parameters(), ref.parameters(), strict=True):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
                self.assert_restored(before)

    def test_auto_on_stock_gpt2_dimensions_without_allocating_the_model(self):
        # Use zero-stride views to test the geometry without a 475 MiB model.
        from unittest.mock import patch
        from types import SimpleNamespace

        def projection(rows, cols):
            return SimpleNamespace(weight=torch.zeros(1).expand(rows, cols))

        layers = [projection(a, b) for _ in range(12) for a, b in
                  ((768, 2304), (768, 768), (768, 3072), (3072, 768))]
        head = projection(50257, 768)
        embedding = SimpleNamespace(embedding_dim=768, weight=head.weight)
        with patch("dsc_core.direct._projections", return_value=(layers, head, embedding)):
            for length, expected in ((16, "direct"), (32, "direct"), (64, "direct"),
                                     (128, "in-backward")):
                choice = select_update(self.model, "auto", "sgd", 8, length)
                self.assertEqual(choice["update"], expected)
                self.assertEqual(choice["factor_bytes"], 8 * length * 797004)

    def test_auto_fallback_and_explicit_choice(self):
        before = self.state()
        selection = select_update(self.model, "direct", "sgd", 8, 8)
        self.assertEqual(selection["update"], "direct")
        self.assertEqual(selection["update_reason"], "explicit")
        self.assert_restored(before)
        self.model.lm_head.weight.requires_grad_(False)
        before = self.state()
        choice = select_update(self.model, "auto", "sgd", 1, 1)
        self.assertEqual(choice["update"], "standard")
        self.assertEqual(choice["update_reason"], "unsupported_model")
        self.assert_restored(before)

    def test_every_parameter_after_multiple_updates(self):
        # The first four windows have repeated token IDs within rows and equal
        # inputs across batches with conflicting final labels. Tails differ in length.
        examples = [[1, 1, 1, 3, 4, 4], [2, 2, 1, 5, 6],
                    [1, 1, 1, 7, 8, 9], [2, 2, 1, 9, 8]]
        for dtype, atol in ((torch.float32, 1e-5), (torch.float64, 1e-10)):
            for batching, rows in (("ordered", 8), ("auto", 6)):
                with self.subTest(dtype=dtype, batching=batching):
                    self.model.to(dtype=dtype)
                    before = self.state()
                    reference = copy.deepcopy(self.model)
                    opts = dict(batch_size=2, length=3, lr=0.005, batching=batching)
                    expected = fine_tune(reference, examples, update="standard", **opts)
                    actual = fine_tune(self.model, examples, update="direct", **opts)
                    self.assert_restored(before)
                    self.assertEqual(actual["steps"], 4)
                    self.assertEqual(actual["targets"], 18)
                    self.assertEqual(actual["encoded"], rows)
                    self.assertAlmostEqual(actual["mean_nll"], expected["mean_nll"], delta=atol)
                    for p, q in zip(self.model.parameters(), reference.parameters(), strict=True):
                        torch.testing.assert_close(p, q, atol=atol, rtol=0)

    def test_validation_inside_step_and_cleanup_after_interruption(self):
        batch = torch.tensor([[1, 3, 2, 7], [3, 3, 1, 9]])
        before = self.state()
        reference = copy.deepcopy(self.model)
        with sgd_step(reference, 0.002, "standard") as step:
            step(causal_loss(reference, batch)[0])
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with sgd_step(self.model, 0.002, "direct") as step:
                with torch.no_grad():
                    causal_loss(self.model, batch.flip(1))
                step(causal_loss(self.model, batch)[0])
                causal_loss(self.model, batch)
                raise RuntimeError("interrupted")
        self.assert_restored(before)
        for p, q in zip(self.model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=1e-5, rtol=0)
        # Ordinary autograd must still populate all leaf gradients.
        causal_loss(self.model, batch)[0].backward()
        self.assertTrue(all(p.grad is not None for p in self.model.parameters()))

    def test_incomplete_backward_cannot_apply_partial_updates(self):
        before = self.state()
        original = [p.detach().clone() for p in self.model.parameters()]
        with self.assertRaises(RuntimeError):
            with sgd_step(self.model, 0.002, "direct") as step:
                # Bypass the output projection while still generating gradients
                # for the transformer blocks and input embedding.
                hidden = self.model.transformer(input_ids=torch.tensor([[1, 2, 1]]),
                                                use_cache=False).last_hidden_state
                step(hidden[..., 0].sum())
        self.assert_restored(before)
        for p, q in zip(self.model.parameters(), original, strict=True):
            torch.testing.assert_close(p, q, atol=0, rtol=0)

    def test_reject_unsupported_models_without_modification(self):
        untied = copy.deepcopy(self.model)
        untied.lm_head.weight = torch.nn.Parameter(untied.lm_head.weight.detach().clone())
        self.model.transformer.h[0].mlp.c_fc.weight.requires_grad_(False)
        before = self.state()
        for model in (untied, self.model, torch.nn.Linear(2, 2).eval()):
            with self.assertRaises(ValueError):
                with sgd_step(model, 0.01, "direct"):
                    self.fail("accepted an unsupported model")
        self.assert_restored(before)
