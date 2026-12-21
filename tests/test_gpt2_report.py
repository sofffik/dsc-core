"""Audit the paired results without importing PyTorch or downloading weights."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "benchmarks"), *sys.path]):
    from check_gpt2 import check


class GPT2ReportTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((ROOT / "benchmarks/gpt2-cpu.json").read_text(encoding="utf-8"))
        self.trial = self.report["workloads"]["history"]["trials"][0]

    def test_stored_numbers(self):
        self.assertIn("history", check(self.report))

    def test_reject_lost_targets(self):
        self.trial["adaptive"]["targets"] -= 1
        with self.assertRaises(ValueError):
            check(self.report)

    def test_reject_changed_loss(self):
        self.trial["adaptive"]["training_nll"][0] += 0.1
        with self.assertRaises(ValueError):
            check(self.report)

    def test_reject_changed_summary(self):
        self.report["workloads"]["history"]["summary"]["adaptive_s"] *= 0.5
        with self.assertRaises(ValueError):
            check(self.report)
