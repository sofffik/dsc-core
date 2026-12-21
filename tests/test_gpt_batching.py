"""Check that planning saves model inputs without dropping training labels."""
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from dsc_core.batching import encoded_rows, encoding_counts, plan_batches


def cost(batches, method):
    """Independent count using full token IDs and ignoring only the final label."""
    total = 0
    for batch in batches:
        unique = len({tuple(row[:-1]) for row in batch.tolist()})
        group = method == "grouped" or (method == "adaptive" and 8 * unique <= 7 * len(batch))
        total += unique if group else len(batch)
    return total


@unittest.skipUnless(torch is not None, "install the torch extra")
class BatchPlanningTests(unittest.TestCase):
    def setUp(self):
        # Equal sums and equal low bytes do not imply equal inputs.
        self.pair = [torch.tensor([[0, 256, i], [256, 0, i + 1]]) for i in (1, 3)]

    def test_exact_inputs_with_conflicting_labels(self):
        result = list(plan_batches(iter(self.pair), batching="auto"))
        self.assertEqual(cost(self.pair, "adaptive"), 4)
        self.assertEqual(cost(result, "adaptive"), 2)
        self.assertCountEqual(torch.cat(result).tolist(), torch.cat(self.pair).tolist())
        for batch in result:
            self.assertEqual(encoded_rows(batch, "adaptive"), 1)
            self.assertEqual(encoded_rows(batch, "baseline"), 2)

    def test_auto_clusters_partial_prefixes_and_keeps_each_target(self):
        batches = [torch.tensor([[2, 3, 4, i, i + 1], [1, 3, 4, i, i + 2]]) for i in (5, 7)]

        def planned(limit):
            return list(plan_batches(batches, batching="auto", method="prefix", limit=limit))

        self.assertTrue(torch.equal(torch.stack(planned(4)), torch.stack(batches)))
        after = planned(5)
        self.assertCountEqual(torch.cat(after).tolist(), torch.cat(batches).tolist())
        self.assertEqual([encoding_counts(b, "prefix", 5) for b in batches], [(2, 8)] * 2)
        self.assertEqual([encoding_counts(b, "prefix", 5) for b in after], [(2, 5)] * 2)
        self.assertEqual([encoded_rows(b, "prefix", 5) for b in after], [2, 2])

    def test_planner_bounds_both_input_size_and_tree_size(self):
        for n, width in ((5, 1024), (2, 700)):
            data = torch.zeros((n, width + 1), dtype=torch.long)
            # Share one third. The first example exceeds the input cap.
            # In the second case the tree exceeds 1024 nodes.
            data[:, width // 3] = torch.arange(n)
            self.assertEqual(encoding_counts(data, "prefix", 8192), (n, n * width))

    def test_cutoff(self):
        batch = torch.arange(27).reshape(9, 3)
        batch[0, :-1] = batch[1, :-1]
        self.assertEqual(encoded_rows(batch[:8], "adaptive"), 7)
        self.assertEqual(encoded_rows(batch, "adaptive"), 9)
        self.assertEqual(encoded_rows(batch, "grouped"), 8)

    def test_distinct_sums_skip_key_construction(self):
        batches = torch.arange(8 * 8 * 17).view(8, 8, 17)
        with patch("dsc_core.batching._keys", side_effect=AssertionError):
            after = list(plan_batches(batches, batching="auto"))
        self.assertTrue(torch.equal(torch.stack(after), batches))

    def test_noncontiguous_rows_and_wrapped_sums_keep_distinct_inputs(self):
        # Both three-token inputs sum to zero in int64 arithmetic.
        high = torch.iinfo(torch.long).max
        data = torch.tensor([[[high, high, 2, t], [0, 0, 0, t + 1]] for t in (1, 3)])
        strided = data.transpose(1, 2).contiguous().transpose(1, 2)
        self.assertFalse(strided.is_contiguous())
        self.assertEqual(encoded_rows(strided[0]), 2)
        after = list(plan_batches(strided, batching="auto"))
        self.assertTrue(torch.equal(torch.stack(after), data.transpose(0, 1)))
        self.assertEqual([encoded_rows(b) for b in after], [1, 1])

    def test_ordered_baseline_and_ties_leave_order_unchanged(self):
        for options in ({}, {"batching": "auto", "method": "baseline"},
                        {"batching": "auto", "lookahead": 1}):
            self.assertEqual([b.tolist() for b in plan_batches(self.pair, **options)],
                             [b.tolist() for b in self.pair])
        # A and B each occur three times. Both need at least two batches of size two.
        tied = [self.pair[0][[0, 0]], self.pair[1], self.pair[0][[1, 1]]]
        self.assertEqual([b.tolist() for b in plan_batches(tied, batching="auto")],
                         [b.tolist() for b in tied])
        self.assertEqual(list(plan_batches(iter(()), batching="auto")), [])

    def test_no_movement_across_shape_changes_or_lookahead_windows(self):
        first, last = self.pair
        middle = torch.tensor([[5, 6, 7], [8, 9, 10]])
        for separator, lookahead in ((middle[:1], 8), (middle[:, :2], 8), (middle, 2)):
            before = [first, separator, last]
            after = plan_batches(iter(before), batching="auto", lookahead=lookahead)
            self.assertEqual([b.tolist() for b in after], [b.tolist() for b in before])

    def test_random_windows_preserve_samples_and_only_change_for_a_gain(self):
        rng = torch.Generator().manual_seed(813)
        for size in (1, 3, 8, 9, 16):
            rows = torch.randint(3, (11, size, 3), generator=rng)
            rows[:, :, -1] = torch.arange(11 * size).reshape(11, size)
            original = rows.clone()
            for method in ("adaptive", "grouped"):
                with self.subTest(size=size, method=method):
                    options = dict(batching="auto", method=method, lookahead=4)
                    after = list(plan_batches(iter(rows), **options))
                    again = list(plan_batches(iter(rows), **options))
                    self.assertTrue(torch.equal(rows, original))
                    self.assertTrue(torch.equal(torch.stack(after), torch.stack(again)))
                    self.assertEqual(torch.stack(after).shape, rows.shape)
                    for start in range(0, len(rows), 4):
                        before = original[start:start + 4]
                        group = after[start:start + 4]
                        self.assertCountEqual(torch.cat(group).tolist(), before.flatten(0, 1).tolist())
                        new_cost = cost(group, method)
                        self.assertEqual(sum(encoded_rows(b, method) for b in group), new_cost)
                        if not torch.equal(torch.stack(group), before):
                            self.assertLess(new_cost, cost(before, method))

    def test_invalid_options(self):
        for options in ({"method": "unknown"}, {"batching": "unknown"},
                        {"lookahead": 0}, {"lookahead": -1}, {"lookahead": True},
                        {"lookahead": 1.5}):
            with self.subTest(**options), self.assertRaises(ValueError):
                list(plan_batches(self.pair, **options))
