"""Recompute the recorded performance comparison and reject broken pairings."""
import json
from pathlib import Path
from statistics import median
import sys
import unittest
from unittest.mock import patch

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
with patch.object(sys, "path", [str(BENCH), *sys.path]):
    from check_gpt_speed import MODES, check, summarize
    from gpt_steady import check as check_steady


class SpeedReportTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((BENCH / "gpt-speed-cpu.json").read_text(encoding="utf-8"))
        self.work = self.report["workloads"]["varied"]
        self.row = self.work["trials"][0]
        self.fit = self.row["fast"]

    def test_steady_control_and_mismatched_steps(self):
        report = json.loads((BENCH / "gpt-steady-cpu.json").read_text(encoding="utf-8"))
        stats = check_steady(report)
        fit = report["trials"][0]["fast"]
        self.assertAlmostEqual(stats["fast"]["tokens_per_s"], 256 / stats["fast"]["seconds"])
        for key, value in (("losses", fit["losses"][:-1]), ("forward_s", float("nan")),
                           ("seconds", 0), ("backward_and_update_s", fit["seconds"] + 1)):
            with patch.dict(fit, {key: value}), self.assertRaises(ValueError):
                check_steady(report)
        report["trials"][0]["order"].reverse()
        with self.assertRaises(ValueError):
            check_steady(report)

    def test_sparse_control(self):
        report = json.loads((BENCH / "gpt-sparse-cpu.json").read_text(encoding="utf-8"))
        self.assertEqual(set(check_steady(report)), {"torch", "fast", "sparse"})
        report["trials"][0]["sparse"]["losses"][1] += 0.01
        with self.assertRaises(ValueError):
            check_steady(report)

    def test_direct_control(self):
        report = json.loads((BENCH / "gpt-direct-cpu.json").read_text(encoding="utf-8"))
        table = check(report)
        self.assertIn("Direct wins", table)
        self.assertIn("| varied | v060 |", table)
        self.assertIn("| history | direct |", table)
        trials = report["workloads"]["history"]["trials"]
        result = summarize(report)["history"]["vs_v060"]
        times = {m: [row[m]["points"][-1]["train_s"] for row in trials] for m in ("v060", "direct")}
        self.assertEqual(result["wins"], sum(d < v for d, v in zip(times["direct"], times["v060"])))
        self.assertAlmostEqual(result["speedup"], median(times["v060"]) / median(times["direct"]))
        for key, value in (("control", "release"), ("control", "unknown"), ("device", "cuda"),
                           ("private_weights", 1),
                           ("old_wheel_sha256", self.report["old_wheel_sha256"])):
            with self.subTest(key=key), patch.dict(report, {key: value}), self.assertRaises(ValueError):
                summarize(report)
        trials[0]["direct"]["points"][0]["encoded"] += 1
        with self.assertRaises(ValueError):
            summarize(report)

    def test_weight_copy_control_keeps_the_same_workload(self):
        original = json.loads((BENCH / "gpt-direct-cpu.json").read_text(encoding="utf-8"))
        copied = json.loads((BENCH / "gpt-direct-private-cpu.json").read_text(encoding="utf-8"))
        self.assertIs(original["private_weights"], False)
        self.assertIs(copied["private_weights"], True)
        self.assertIn("timed weight copy", check(copied))
        for key in ("threads", "validation_offsets", "revision", "repeats", "old_wheel_sha256"):
            self.assertEqual(original[key], copied[key])
        for name, work in original["workloads"].items():
            runs = copied["workloads"][name]["trials"]
            for a, b in zip(work["trials"], runs, strict=True):
                for key in ("first", "seed", "order"):
                    self.assertEqual(a[key], b[key])
                for mode in a["order"]:
                    for x, y in zip(a[mode]["training_nll"], b[mode]["training_nll"], strict=True):
                        self.assertAlmostEqual(x, y, delta=1e-4)

    def test_direct_warm_control(self):
        report = json.loads((BENCH / "gpt-direct-warm-cpu.json").read_text(encoding="utf-8"))
        stats = check_steady(report)
        self.assertEqual(set(stats), {"torch", "v060", "direct"})
        self.assertIn("direct_wins", stats["v060"])
        report["trials"][0]["direct"]["losses"][0] += 0.01
        with self.assertRaises(ValueError):
            check_steady(report)

    def test_saved_cpu_report(self):
        table = check(self.report)
        for name in ("history", "varied"):
            for mode in MODES:
                self.assertIn(f"| {name} | {mode} |", table)
        result = summarize(self.report)["varied"]
        trials = self.work["trials"]
        times = [t["fast"]["points"][-1]["train_s"] for t in trials]
        self.assertEqual(result["fast"]["tokens_per_s"], 512 / median(times))
        self.assertEqual(result["fast"]["peak_rss_mib"], max(t["fast"]["peak_rss_bytes"] for t in trials) / 2**20)
        self.assertIsNone(result["fast"]["peak_cuda_mib"])
        self.assertAlmostEqual(result["vs_v050"]["speedup"], result["v050"]["train_s"] / median(times))

    def test_missing_or_reordered_fits(self):
        for data, key, value in ((self.row, "order", self.row["order"][::-1]),
                                 (self.row, "first", self.row["first"] + 1),
                                 (self.row, "torch", None),
                                 (self.work, "trials", self.work["trials"][:-1]),
                                 (self.report, "target_delta", 0.02)):
            with self.subTest(key=key), patch.dict(data, {key: value}), self.assertRaises(ValueError):
                summarize(self.report)

    def test_timing_memory_and_counts(self):
        start, end = self.fit["points"]
        for data, key, value in ((end, "step", 3), (start, "validation_s", float("nan")),
                                 (end, "train_s", start["train_s"]), (end, "encoded", start["encoded"]),
                                 (self.fit, "peak_rss_bytes", -1), (self.fit, "peak_cuda_bytes", 1),
                                 (self.fit, "top1_changes", 257)):
            with self.subTest(key=key), patch.dict(data, {key: value}), self.assertRaises(ValueError):
                summarize(self.report)
        for mode in ("torch", "fast"):
            final = self.row[mode]["points"][-1]
            with patch.dict(final, encoded=final["encoded"] - 1), self.assertRaises(ValueError):
                summarize(self.report)

    def test_numerical_drift(self):
        with patch.dict(self.fit, training_nll=[100.0] * 4), self.assertRaises(ValueError):
            summarize(self.report)
        self.fit["points"][-1]["validation_nll"] += 0.002
        with self.assertRaises(ValueError):
            summarize(self.report)

    def test_time_to_target_includes_validation_and_requires_all_hits(self):
        # Force every fit to reach the target at its second validation.
        for row in self.work["trials"]:
            initial = row["torch"]["initial_nll"]
            for mode in MODES:
                first, last = row[mode]["points"]
                first.update(train_s=2.0, validation_s=0.2, validation_nll=initial)
                last.update(train_s=5.0, validation_s=0.3, validation_nll=initial - 0.0801)
        self.assertAlmostEqual(summarize(self.report)["varied"]["fast"]["target_s"], 5.5)
        # A small numerical difference can put just one fit above the target.
        self.fit["points"][-1]["validation_nll"] += 0.0002
        result = summarize(self.report)["varied"]
        self.assertEqual(result["fast"]["hits"], self.report["repeats"] - 1)
        self.assertEqual(result["torch"]["hits"], self.report["repeats"])
        for mode in MODES:
            self.assertIsNone(result[mode]["target_s"])
