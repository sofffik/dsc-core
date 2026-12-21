"""Check the recorded paired order experiment and full-epoch row scan offline."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
with patch.object(sys, "path", [str(BENCH), *sys.path]):
    from check_order import check


class OrderReportTests(unittest.TestCase):
    def setUp(self):
        self.order = json.loads((BENCH / "gpt-order-cpu.json").read_text(encoding="utf-8"))
        self.scan = json.loads((BENCH / "gpt-scan-cpu.json").read_text(encoding="utf-8"))
        self.pairs = self.order["workloads"]["history"]["trials"]
        self.pair = self.pairs[0]

    def test_stored_reports(self):
        summary = check(self.order, self.scan)
        for name in ("history", "varied"):
            self.assertIn(f"| {name} |", summary)

    def test_missing_fit_or_seed(self):
        saved = self.pair.pop("auto")
        with self.assertRaises(ValueError):
            check(self.order, self.scan)
        self.pair["auto"] = saved
        self.pairs.pop()
        with self.assertRaises(ValueError):
            check(self.order, self.scan)

    def test_mismatched_sampling(self):
        self.pair["first_batch"] += 1
        with self.assertRaises(ValueError):
            check(self.order, self.scan)

    def test_invalid_fit(self):
        fit = self.pair["auto"]
        for key, value in (("targets", fit["targets"] - 1), ("seconds", float("nan")),
                           ("encoded", self.pair["ordered"]["encoded"] + 1),
                           ("training_nll", fit["training_nll"][:-1])):
            with self.subTest(key=key), patch.dict(fit, {key: value}), self.assertRaises(ValueError):
                check(self.order, self.scan)

    def test_only_unchanged_order_requires_matching_losses(self):
        self.pair["auto"]["validation_nll"] += 0.1
        self.pair["ordered"]["encoded"] = 64
        self.pair["auto"]["encoded"] = 63
        check(self.order, self.scan)
        self.pair["auto"]["encoded"] = 64
        with self.assertRaises(ValueError):
            check(self.order, self.scan)

    def test_scan_counts(self):
        row = self.scan["workloads"]["history"]["counts"][1]
        for key, value in (("targets", row["targets"] - 1), ("auto", row["ordered"] + 1),
                           ("shuffled_auto", row["shuffled"] + 1)):
            with self.subTest(key=key), patch.dict(row, {key: value}), self.assertRaises(ValueError):
                check(self.order, self.scan)
