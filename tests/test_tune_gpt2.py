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
    from dsc_core.tune_gpt2 import chunk_batches, fine_tune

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
