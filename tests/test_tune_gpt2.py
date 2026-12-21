"""Check complete token coverage and SGD updates without Hugging Face dependencies."""
from collections import Counter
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
    from dsc_core.tune_gpt2 import chunk_batches, fine_tune, preview

    class TinyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(vocab_size=261)
            self.embedding = torch.nn.Embedding(261, 5)
            self.dropout = torch.nn.Dropout(0.5)
            self.head = torch.nn.Linear(5, 261)

        def forward(self, *, input_ids, use_cache):
            if self.training or self.dropout.training or use_cache:
                raise AssertionError("training must disable dropout and the KV cache")
            h = self.dropout(self.embedding(input_ids)).cumsum(1).tanh()
            return SimpleNamespace(logits=self.head(h))


@unittest.skipUnless(torch is not None, "install the torch extra")
class TuneGPT2Tests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(52)
        # The first three inputs coincide but their final targets differ.
        self.sequences = [[0, 260, 2, 3, 4, 5], [0, 260, 2, 3, 4, 9],
                          [0, 260, 2, 17, 7, 8], [0, 259, 2, 17, 7, 6]]

    def test_uneven_files_and_every_target_once(self):
        sequences = [[], [1], [2, 3], [4, 5, 6, 7], [8, 9, 10, 11, 12],
                     [13, 14, 15, 16, 17, 18, 19, 260], [4, 5, 6, 7]]
        for size, length in ((1, 1), (2, 3), (8, 4), (3, 20)):
            with self.subTest(size=size, length=length):
                seen = []
                for batch in chunk_batches(sequences, batch_size=size, length=length):
                    self.assertEqual(batch.device.type, "cpu")
                    self.assertEqual(batch.dtype, torch.long)
                    self.assertEqual(batch.ndim, 2)
                    self.assertTrue(1 <= len(batch) <= size)
                    self.assertTrue(2 <= batch.size(1) <= length + 1)
                    seen.extend(map(tuple, batch.tolist()))
                expected = [tuple(s[i:i + length + 1]) for s in sequences
                            for i in range(0, len(s) - 1, length)]
                self.assertCountEqual(seen, expected)
                self.assertEqual(Counter(t for row in seen for t in row[1:]),
                                 Counter(t for s in sequences for t in s[1:]))

    def test_auto_uses_standard_sgd_for_other_models(self):
        model = TinyLM()
        reference = copy.deepcopy(model)
        opts = dict(batch_size=2, length=3, lr=0.004)
        stats = fine_tune(model, self.sequences, update="auto", **opts)
        default = fine_tune(reference, self.sequences, **opts)
        self.assertEqual(stats["update"], "standard")
        self.assertEqual(stats["update_reason"], "unsupported_model")
        self.assertEqual(stats["mean_nll"], default["mean_nll"])
        self.assertEqual(default["requested_update"], "standard")
        for a, b in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_equal_offsets_batched_across_files(self):
        batches = list(chunk_batches(self.sequences, batch_size=4, length=3))
        self.assertEqual(len(batches), 2)
        self.assertCountEqual(batches[0].tolist(), [s[:4] for s in self.sequences])
        self.assertCountEqual(batches[1].tolist(), [s[3:] for s in self.sequences])

    def check_updates(self, method, max_steps):
        model = TinyLM().double()
        reference = copy.deepcopy(model).eval()
        optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
        # Compute ordinary cross entropy independently on explicit full rows.
        schedule = [torch.tensor([s[:4] for s in self.sequences]),
                    torch.tensor([s[3:] for s in self.sequences])] * 2
        schedule = schedule[:max_steps]
        expected_grads = []
        total = targets = 0
        for batch in schedule:
            optimizer.zero_grad(set_to_none=True)
            logits = reference(input_ids=batch[:, :-1], use_cache=False).logits
            labels = batch[:, 1:].reshape(-1)
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels)
            loss.backward()
            expected_grads.append([p.grad.clone() for p in reference.parameters()])
            total += loss.item() * labels.numel()
            targets += labels.numel()
            optimizer.step()

        # Hooks retain gradients even if fine_tune clears them after stepping.
        recorded = [[] for _ in model.parameters()]
        for param, history in zip(model.parameters(), recorded, strict=True):
            hook = param.register_hook(lambda g, h=history: h.append(g.detach().clone()))
            self.addCleanup(hook.remove)
        initial = model.head.weight.detach().clone()
        result = fine_tune(model, self.sequences, batch_size=4, length=3, epochs=2,
                           method=method, max_steps=max_steps, lr=0.01)
        self.assertFalse(model.training)
        self.assertFalse(torch.equal(model.head.weight, initial))
        self.assertEqual(result["steps"], len(schedule))
        self.assertEqual(result["targets"], targets)
        self.assertEqual(result["rows"], 4 * len(schedule))
        self.assertEqual(result["encoded"], (4 if method == "baseline" else 2) * len(schedule))
        self.assertAlmostEqual(result["mean_nll"], total / targets, places=10)
        for i, (actual, expected) in enumerate(zip(model.parameters(), reference.parameters(), strict=True)):
            self.assertEqual(len(recorded[i]), len(schedule))
            for g, step in zip(recorded[i], expected_grads, strict=True):
                torch.testing.assert_close(g, step[i], atol=1e-11, rtol=0)
            torch.testing.assert_close(actual, expected, atol=1e-11, rtol=0)

    def test_weighted_loss_gradients_and_updates_with_tails(self):
        for method in ("baseline", "adaptive"):
            with self.subTest(method=method):
                self.check_updates(method, None)

    def test_max_steps_is_global_across_epochs(self):
        self.check_updates("adaptive", 3)

    def test_auto_preserves_labels_and_prefix_and_matches_reordered_reference(self):
        # Without the step limit the third batch also has duplicate inputs.
        # The first two batches must use only the first four rows.
        data = [[1, 2, 7], [8, 9, 10], [1, 2, 70], [8, 9, 99], [1, 2, 71], [8, 9, 100]]
        options = dict(batch_size=2, length=2, max_steps=2)
        plan = preview(data, **options)
        self.assertEqual((plan["ordered_encoded"], plan["auto_encoded"]), (4, 2))
        self.assertEqual(plan["suggested_batching"], "auto")
        model = TinyLM().double()
        reference = copy.deepcopy(model)
        result = fine_tune(model, data, batching="auto", **options)
        expected = fine_tune(reference, [data[i] for i in (0, 2, 1, 3)], method="baseline", **options)
        self.assertEqual(result["encoded"], plan["auto_encoded"])
        self.assertEqual(result["targets"], 8)
        self.assertAlmostEqual(result["mean_nll"], expected["mean_nll"], places=10)
        for actual, wanted in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual, wanted, atol=1e-11, rtol=0)

    def test_preview_and_training_respect_epoch_boundaries_and_short_tails(self):
        data = [[10, 11, 12, 13], [20, 21, 22, 23]]
        for max_steps in (1, 2, 3, 4, None):
            options = dict(batch_size=2, length=2, epochs=2, max_steps=max_steps)
            plan = preview(data, **options)
            result = fine_tune(TinyLM(), data, batching="auto", **options)
            self.assertEqual(plan["extra_rows_avoided"], 0)
            self.assertEqual(plan["suggested_batching"], "ordered")
            self.assertEqual(plan["steps"], max_steps or 4)
            for key in ("targets", "steps", "rows"):
                self.assertEqual(plan[key], result[key])
            self.assertEqual(plan["auto_encoded"], result["encoded"])
        # Even two identical full batches cannot mix across passes.
        plan = preview([s[:3] for s in data], batch_size=2, length=2, epochs=2)
        self.assertEqual(plan["auto_encoded"], 4)

    def test_preview_is_conservative_about_a_single_extra_match(self):
        data = [[i, i + 1] for i in range(128)]
        data[2][0] = data[0][0]
        for size, advice in ((100, "auto"), (128, "ordered")):
            plan = preview(data[:size], batch_size=2, length=1)
            self.assertEqual(plan["extra_rows_avoided"], 1)
            self.assertEqual(plan["extra_fraction"], 1 / size)
            self.assertEqual(plan["suggested_batching"], advice)

    def test_invalid_counts_and_no_targets(self):
        for sequences in ([], [[], [3]]):
            with self.assertRaises(ValueError):
                list(chunk_batches(sequences, batch_size=4, length=3))
            with self.assertRaises(ValueError):
                fine_tune(TinyLM(), sequences, batch_size=4, length=3)
        for key in ("batch_size", "length", "epochs", "max_steps"):
            for value in (0, -1, True, 1.5):
                with self.subTest(key=key, value=value):
                    options = {"batch_size": 4, "length": 3, key: value}
                    if key in ("batch_size", "length"):
                        with self.assertRaises(ValueError):
                            list(chunk_batches(self.sequences, **options))
                    with self.assertRaises(ValueError):
                        fine_tune(TinyLM(), self.sequences, **options)
        with self.assertRaises(ValueError):
            fine_tune(TinyLM(), self.sequences, batch_size=4, length=3, method="unknown")
