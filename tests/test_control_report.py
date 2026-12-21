"""The check used on GitHub must reject changed counts, timings and loss drift."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "benchmarks"), *sys.path]):
    from check_controls import check


class ControlReportTests(unittest.TestCase):
    def setUp(self):
        report = ROOT / "benchmarks/controls-cpu.json"
        self.data = json.loads(report.read_text(encoding="utf-8"))
        self.trial = self.data["workloads"]["noise"]["trials"][0]["results"]

    def test_recorded_trials(self):
        self.assertIn("torch-last", check(self.data))

    def test_missing_sample(self):
        self.trial["adaptive"]["encoded"] -= 1
        with self.assertRaises(ValueError):
            check(self.data)

    def test_loss_drift(self):
        self.trial["torch-unique"]["validation_nll"] += 0.1
        with self.assertRaises(ValueError):
            check(self.data)

    def test_invalid_timing(self):
        self.trial["direct"]["seconds"] = float("nan")
        with self.assertRaises(ValueError):
            check(self.data)
