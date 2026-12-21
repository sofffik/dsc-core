"""Full next-token objective and gradients without a Transformers dependency."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from dsc_core.causal import causal_loss

    class TinyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(vocab_size=521)
            self.embed = torch.nn.Embedding(521, 8)
            self.dropout = torch.nn.Dropout(0.4)
            self.head = torch.nn.Linear(8, 521)

        def forward(self, *, input_ids, use_cache):
            if use_cache:
                raise AssertionError("use_cache must be false")
            self.last_input = input_ids
            hidden = self.dropout(self.embed(input_ids)).cumsum(dim=1).tanh()
            return SimpleNamespace(logits=self.head(hidden))


@unittest.skipUnless(torch is not None, "install the torch extra")
class CausalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(52)
        self.model = TinyLM().double().eval()

    def compare(self, tokens, method, expected_rows):
        logits = self.model(input_ids=tokens[:, :-1], use_cache=False).logits
        ref = torch.nn.functional.cross_entropy(logits.flatten(0, 1),
                                                tokens[:, 1:].reshape(-1))
        ref_grad = torch.autograd.grad(ref, tuple(self.model.parameters()))
        loss, rows = causal_loss(self.model, tokens, method)
        self.assertEqual(rows, expected_rows)
        self.assertEqual(self.model.last_input.shape, (rows, tokens.shape[1] - 1))
        self.assertEqual(loss.ndim, 0)
        torch.testing.assert_close(loss, ref, atol=1e-12, rtol=0)
        grads = torch.autograd.grad(loss, tuple(self.model.parameters()))
        for value, expected in zip(grads, ref_grad, strict=True):
            torch.testing.assert_close(value, expected, atol=1e-12, rtol=0)

    def test_conflicting_repeated_targets_and_all_position_gradients(self):
        tokens = torch.tensor([[0, 258, 6, 2, 3], [0, 258, 6, 2, 3],
                               [1, 258, 6, 2, 3], [0, 258, 6, 2, 520]])
        self.compare(tokens, "adaptive", 2)
        self.compare(tokens, "grouped", 2)
        with patch("dsc_core.causal.torch.unique", side_effect=AssertionError):
            self.compare(tokens, "baseline", 4)

    def test_last_target_only_and_singleton(self):
        self.compare(torch.tensor([[260, 2], [260, 0], [260, 520]]), "adaptive", 1)
        self.compare(torch.tensor([[520, 256]]), "grouped", 1)

    def test_grouped_gradient_with_unbalanced_repeats_and_distinct_rows(self):
        # Shared inputs can have both repeated and conflicting final labels.
        for length, copies in ((1, 64), (16, 32), (16, 1)):
            with self.subTest(length=length, copies=copies):
                inputs = torch.randint(521, (8, length + 1))
                inputs[:, 0] = torch.arange(8)
                data = torch.cat([inputs[:1].expand(copies, -1), inputs[1:]])
                data[:, -1] = torch.arange(len(data)) % 3
                tokens = data[torch.randperm(len(data))]
                self.compare(tokens, "grouped", 8)
                self.compare(tokens, "adaptive", 8)

    def test_many_repeated_targets_accumulate_in_float32(self):
        for dtype, copies in ((torch.bfloat16, 512), (torch.float16, 4096)):
            with self.subTest(dtype=dtype):
                model = torch.nn.Module().eval()
                model.logits = torch.nn.Parameter(torch.zeros(1, 2, 4, dtype=dtype))
                model.forward = lambda **kwargs: SimpleNamespace(logits=model.logits)
                loss, count = causal_loss(model, torch.zeros(copies, 3, dtype=torch.long))
                self.assertEqual(count, 1)
                self.assertEqual(loss.dtype, torch.float32)
                loss.backward()
                expected = torch.tensor([[[-0.375, 0.125, 0.125, 0.125]]], dtype=dtype)
                torch.testing.assert_close(model.logits.grad, expected.expand(1, 2, 4),
                                           rtol=0, atol=0)

    def test_distinct_full_width_ids_and_noncontiguous_tokens(self):
        # Every row is identical if its token IDs are truncated to bytes.
        tokens = torch.tensor([[0, 256, 0, 0], [1, 1, 257, 1],
                               [2, 2, 2, 258], [3, 3, 3, 3]]).T
        self.assertFalse(tokens.is_contiguous())
        for method in ("adaptive", "grouped"):
            self.compare(tokens, method, 4)

    def test_grouping_cutoff_and_default(self):
        tokens = torch.arange(27).reshape(9, 3)
        tokens[0, :-1] = tokens[1, :-1]
        with patch("dsc_core.causal.torch.unique", wraps=torch.unique) as search:
            self.assertEqual(causal_loss(self.model, tokens[:8])[1], 7)
            self.assertEqual(search.call_count, 1)
            self.compare(tokens, "adaptive", 9)
            self.assertEqual(search.call_count, 1)
            self.compare(tokens, "grouped", 8)
            self.assertEqual(search.call_count, 2)

    def test_diverse_and_singleton_skip_unique(self):
        # Same endpoints and identical low bytes. The full-width interior
        # token alone distinguishes these noncontiguous input rows.
        tokens = torch.tensor([[3, 3, 3], [0, 256, 512], [7, 7, 7], [6, 4, 5]]).T
        with patch("dsc_core.causal.torch.unique", side_effect=AssertionError):
            self.compare(tokens, "adaptive", 3)
            self.compare(tokens[:1], "adaptive", 1)
            self.compare(tokens[:, 1:3], "adaptive", 3)

    def test_colliding_sums_require_full_comparison(self):
        tokens = torch.tensor([[0, 256, 1], [256, 0, 2], [1, 255, 3], [255, 1, 4]])
        with patch("dsc_core.causal.torch.unique", wraps=torch.unique) as search:
            self.compare(tokens, "adaptive", 4)
            torch.testing.assert_close(self.model.last_input, tokens[:, :-1])
            tokens[3, :-1] = tokens[0, :-1]
            self.compare(tokens, "adaptive", 3)
            self.assertEqual(search.call_count, 2)

    def test_training_mode_and_invalid_inputs(self):
        x = torch.tensor([[1, 2]])
        with self.assertRaisesRegex(ValueError, "eval"):
            causal_loss(self.model.train(), x)
        self.model.eval()
        self.model.dropout.train()
        with self.assertRaisesRegex(ValueError, "eval"):
            causal_loss(self.model, x)
        self.model.eval()
        with self.assertRaises(ValueError):
            causal_loss(self.model, x, "unknown")
        for invalid in (x.float(), x.int(), [[1, 2]]):
            with self.assertRaises(TypeError):
                causal_loss(self.model, invalid)
        for invalid in (x[0], x[:, :1], x[:0], x.unsqueeze(-1), x.to("meta"),
                        torch.tensor([[1, -100]]), torch.tensor([[521, 0]]),
                        torch.tensor([[1, 521]])):
            with self.assertRaises(ValueError):
                causal_loss(self.model, invalid)


if __name__ == "__main__":
    unittest.main()
