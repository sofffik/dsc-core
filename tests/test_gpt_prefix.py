"""Check shared prefixes against ordinary full-row GPT-2 training offline."""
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
    from dsc_core.causal import causal_loss, causal_loss_stats
    from dsc_core.direct import _direct_step
    from dsc_core.tune_gpt2 import fine_tune, preview


@unittest.skipUnless(torch is not None, "install the gpt2 extra")
class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(904)
        # Two roots, a repeated input with conflicting final targets, and
        # equal suffixes that must stay separate after a branch splits.
        self.rows = [[1, 1, 2, 3, 4, 5], [1, 1, 2, 3, 4, 6], [1, 1, 2, 7, 4, 5],
                     [8, 1, 2, 3, 4, 5], [8, 1, 9, 3, 4, 5]]

    def model(self, attention="sdpa", limit=32):
        config = GPT2Config(vocab_size=32, n_positions=limit, n_layer=2,
                            n_head=2, n_embd=16, attn_implementation=attention)
        return GPT2LMHeadModel(config).double().eval()

    def test_every_target_and_every_gradient_under_both_attention_backends(self):
        batch = torch.tensor(self.rows)
        for backend in ("eager", "sdpa"):
            with self.subTest(backend=backend):
                model = self.model(backend)
                ref = copy.deepcopy(model)
                logits = ref(input_ids=batch[:, :-1], use_cache=False).logits
                expected = torch.nn.functional.cross_entropy(
                    logits.flatten(0, 1), batch[:, 1:].reshape(-1))
                expected.backward()
                shapes = []

                def record(module, args, kwargs):
                    shapes.append(tuple(kwargs["input_ids"].shape))

                hook = model.base_model.register_forward_pre_hook(record, with_kwargs=True)
                self.addCleanup(hook.remove)
                loss, rows, positions = causal_loss_stats(model, batch, "prefix")
                # Each row contributes 5, 0, 2, 5 and 3 new nodes respectively.
                self.assertEqual((rows, positions), (4, 15))
                self.assertEqual(shapes, [(1, 15)])
                torch.testing.assert_close(loss, expected, atol=1e-12, rtol=0)
                loss.backward()
                for p, q in zip(model.parameters(), ref.parameters(), strict=True):
                    self.assertIsNotNone(p.grad)
                    torch.testing.assert_close(p.grad, q.grad, atol=1e-11, rtol=0)

    def test_threshold_and_adaptive_fallback(self):
        model = self.model()
        cases = [
            # Saving one in eight qualifies. One in ten does not.
            ([[1, 2, 3, 4, 5], [1, 9, 3, 4, 5]], 2, 7),
            ([[1, 2, 3, 4, 5, 6], [1, 9, 3, 4, 5, 6]], 2, 10),
            (self.rows[:2], 1, 5),
            ([self.rows[0], self.rows[3]], 2, 10),
            (self.rows[:1], 1, 5),
        ]
        for data, rows, positions in cases:
            with self.subTest(data=data):
                batch = torch.tensor(data)
                loss, count, actual = causal_loss_stats(model, batch, "prefix")
                self.assertEqual((count, actual), (rows, positions))
                public_loss, public_count = causal_loss(model, batch, "prefix")
                self.assertEqual(public_count, count)
                torch.testing.assert_close(public_loss, loss, atol=0, rtol=0)
                expected, _ = causal_loss(model, batch, "baseline")
                torch.testing.assert_close(loss, expected, atol=1e-12, rtol=0)

    def test_tree_exceeding_context_falls_back_to_grouped_rows(self):
        batch = torch.tensor(self.rows)
        model = self.model(limit=14)
        loss, rows, positions = causal_loss_stats(model, batch, "prefix")
        self.assertEqual((rows, positions), (4, 20))
        expected, _ = causal_loss(model, batch, "adaptive")
        torch.testing.assert_close(loss, expected, atol=0, rtol=0)

    def test_benchmark_with_dense_tied_gradient_matches_ordinary_sgd(self):
        batch = torch.tensor(self.rows)
        model = self.model()
        ref = copy.deepcopy(model)
        opt = torch.optim.SGD(ref.parameters(), lr=0.005, foreach=False)
        with _direct_step(model, 0.005, direct_head=False) as step:
            self.assertTrue(model.lm_head.weight.requires_grad)
            self.assertFalse(model.transformer.h[0].mlp.c_fc.weight.requires_grad)
            for _ in range(3):
                causal_loss(ref, batch, "baseline")[0].backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                step(causal_loss(model, batch, "prefix")[0])
                for p, q in zip(model.parameters(), ref.parameters(), strict=True):
                    torch.testing.assert_close(p, q, atol=1e-11, rtol=0)
                    self.assertIsNone(p.grad)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertIs(model.lm_head.weight, model.transformer.wte.weight)

    def test_preview_and_multiple_updates_with_short_tails(self):
        data = [row + [i] for i, row in enumerate(self.rows)]
        options = dict(batch_size=5, length=5, epochs=2)
        plan = preview(data, method="prefix", **options)
        # Each epoch also has a one-token tail with two distinct inputs.
        self.assertEqual((plan["ordered_positions"], plan["auto_positions"]), (34, 34))
        for optimizer, update in (("sgd", "direct"), ("adamw", "standard")):
            with self.subTest(optimizer=optimizer):
                model = self.model()
                ref = copy.deepcopy(model)
                expected = fine_tune(ref, data, method="baseline", optimizer=optimizer, **options)
                actual = fine_tune(model, data, method="prefix", optimizer=optimizer,
                                   update=update, **options)
                self.assertEqual(actual["targets"], 60)
                self.assertEqual(actual["encoded_positions"], plan["ordered_positions"])
                self.assertEqual(actual["encoded"], 12)
                self.assertEqual(actual["steps"], 4)
                self.assertIs(model.lm_head.weight, model.transformer.wte.weight)
                self.assertAlmostEqual(actual["mean_nll"], expected["mean_nll"], delta=1e-10)
                for p, q in zip(model.parameters(), ref.parameters(), strict=True):
                    torch.testing.assert_close(p, q, atol=1e-10, rtol=0)
                    self.assertIsNone(p.grad)

    def test_reject_unsupported_model_and_training_mode(self):
        # half precision is supported since the tree path became model-generic
        for model in (torch.nn.Linear(2, 2).eval(), self.model().train(), self.model(limit=4)):
            with self.assertRaises(ValueError):
                causal_loss(model, torch.tensor(self.rows), "prefix")
