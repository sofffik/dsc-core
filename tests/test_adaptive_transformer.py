"""Test the query projection, low-repeat screening and matched benchmark."""
import copy
from itertools import permutations
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from dsc_core.packed import _compact, _screen, packed_batches
    from dsc_core.torch_backend import ByteTransformer, batch_loss, fit
    here = Path(__file__).resolve().parent
    root = here.parent if here.name == "tests" else here
    with patch.object(sys, "path", [str(root / "benchmarks"), *sys.path]):
        import controls


@unittest.skipUnless(torch is not None, "install the torch extra")
class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(800)

    def test_screen_rejects_only_when_threshold_impossible(self):
        rng = np.random.default_rng(23)
        for size in (8, 15, 16, 17, 32, 64, 256, 1024):
            threshold = (size + 7) // 8
            for duplicates in (0, threshold - 1, threshold, threshold + 1, size - 1):
                x = rng.integers(256, size=(size, 16), dtype=np.uint8)
                x[:duplicates] = x[-1]
                rng.shuffle(x)
                before = x.copy()
                expected = _compact(x)
                actual = _screen(x)
                np.testing.assert_array_equal(actual[0], expected[0])
                np.testing.assert_array_equal(actual[1], expected[1])
                np.testing.assert_array_equal(x, before)
                if actual[1] is not None:
                    np.testing.assert_array_equal(actual[0][actual[1]], x)

    def test_colliding_tags_never_merge_distinct_contexts(self):
        x = np.zeros((64, 16), dtype=np.uint8)
        x[:, 7] = np.arange(64)  # all tags equal
        self.assertIsNone(_screen(x)[1])
        x[-8:] = x[:8]
        rows, idx = _screen(x)
        self.assertEqual(len(rows), 56)
        np.testing.assert_array_equal(rows[idx], x)

    def test_random_shortcut_and_aligned_bypass(self):
        x = np.zeros((32, 16), dtype=np.uint8)
        x[:, 0] = np.arange(32)
        with patch("dsc_core.packed.np.unique", side_effect=AssertionError("slow sort")):
            self.assertIsNone(_screen(x)[1])
        with patch("dsc_core.packed._screen", side_effect=AssertionError("unneeded screen")):
            data = [bytes(range(256))] * 4
            batch = next(packed_batches(data, 1, 64, 4, "aligned", "cpu", screen=True))
            self.assertLessEqual(len(batch[0]), 16)

    def test_split_projection_and_conflicting_labels(self):
        x = np.arange(64, dtype=np.uint8).reshape(4, 16).repeat(8, axis=0)
        y = np.arange(32, dtype=np.uint8)
        for depth in (1, 3):
            m = ByteTransformer(24, 3, depth).double()
            params = tuple(m.parameters())
            full = batch_loss(m, x, y, "baseline")[0]
            grads = torch.autograd.grad(full, params)
            for method, count in (("adaptive", 4), ("direct", len(x))):
                loss, n = batch_loss(m, x, y, method)
                self.assertEqual(n, count)
                torch.testing.assert_close(full, loss, atol=1e-11, rtol=0)
                for p, q in zip(grads, torch.autograd.grad(loss, params), strict=True):
                    torch.testing.assert_close(p, q, atol=1e-11, rtol=0)

    def test_partial_chunk_and_cpu_optimizer_fallback(self):
        first = ByteTransformer(16, 2, 2)
        data = [bytes(range(96)), bytes(range(96)) + b"separate"]
        with patch("dsc_core.torch_backend.cpu_fused_available", return_value=False):
            for sampling in ("random", "aligned"):
                a, b = copy.deepcopy(first), copy.deepcopy(first)
                args = dict(steps=33, seed=92, batch_size=32, sampling=sampling)
                r = fit(a, data, method="fast-auto", **args)
                s = fit(b, data, method="adaptive", **args)
                self.assertEqual(r["encoded"], s["encoded"])
                self.assertEqual(s["targets"], 33 * 32)
                self.assertAlmostEqual(r["last_batch_nll"], s["last_batch_nll"], places=4)

    def test_benchmark_order_and_quality_guard(self):
        n = len(controls.METHODS)
        orders = [controls.order(i) for i in range(n)]
        for col in zip(*orders):
            self.assertCountEqual(col, controls.METHODS)
        self.assertCountEqual([(a, b) for row in orders for a, b in zip(row, row[1:])],
                              permutations(controls.METHODS, 2))
        results = {m: {"seconds": 1.0, "validation_nll": 3.0} for m in controls.METHODS}
        results["adaptive"] = {"seconds": 0.5, "validation_nll": 3.1}
        summary = controls.summarize([{"results": results}])
        self.assertFalse(summary["adaptive"]["verified"])
        self.assertFalse(summary["torch-last"]["verified"])

    def test_adaptive_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        model = ByteTransformer(64, 2, 2).cuda()
        data = [bytes(range(255))] * 4
        for sampling in ("random", "aligned"):
            a, b = copy.deepcopy(model), copy.deepcopy(model)
            args = dict(steps=5, seed=7, batch_size=64, sampling=sampling)
            r = fit(a, data, method="fast-auto", **args)
            s = fit(b, data, method="adaptive", **args)
            self.assertEqual(r["encoded"], s["encoded"])
            self.assertLess(abs(r["last_batch_nll"] - s["last_batch_nll"]), 1e-3)
