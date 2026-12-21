"""Check benchmark ordering and prevent misleading speed claims on invalid runs."""
from itertools import combinations
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    root = Path(__file__).resolve().parents[1]
    with patch.object(sys, "path", [str(root / "benchmarks"), *sys.path]):
        import speed


@unittest.skipUnless(torch is not None, "install the torch extra")
class SpeedReportTests(unittest.TestCase):
    def row(self):
        return {method: dict(seconds=1.0, peak_cuda_bytes=None, targets=64, encoded=64,
                             validation_nll=3.0, finite=True) for method in speed.METHODS}

    def test_balanced_cpu_and_history_orders(self):
        for count in (4, 6):
            runs = [speed.order(i, count) for i in range(count)]
            for a, b in combinations(speed.METHODS, 2):
                self.assertEqual(sum(r.index(a) < r.index(b) for r in runs), count // 2)

    def test_pairwise_drift_can_fail_even_if_both_match_baseline(self):
        trial = self.row()
        trial["auto"]["validation_nll"] += 0.0007
        trial["fast-auto"]["validation_nll"] -= 0.0007
        speed.verify(trial)
        summary = speed.summarize([trial])
        self.assertTrue(all(m["verified"] for m in summary["methods"].values()))
        self.assertFalse(summary["comparisons"]["fast-auto_vs_auto"]["verified"])
        self.assertFalse(summary["verified"])

    def test_invalid_fit_preserves_other_comparisons(self):
        trial = self.row()
        trial["fast"].update(seconds=None, targets=None, encoded=None,
                             finite=False, validation_nll=None)
        speed.verify(trial)
        summary = speed.summarize([trial])
        self.assertFalse(summary["verified"])
        self.assertFalse(summary["finite"])
        self.assertTrue(summary["comparisons"]["fast-auto_vs_auto"]["verified"])
        self.assertFalse(summary["comparisons"]["fast-auto_vs_fast"]["verified"])
