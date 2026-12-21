"""Check complete, smoke and input length reports without training a model."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "benchmarks"), *sys.path]):
    from check_gpt_long import PROTOCOL, check, summarize
    from gpt_context import check as check_context


def example(smoke=False):
    steps, interval = (4, 2) if smoke else (100, 10)
    runs = {}
    for name, update in (("torch", "standard"), ("in-backward", "in-backward"),
                         ("auto", "direct"), ("adamw", "standard")):
        adam = name == "adamw"
        points = [dict(step=i, train_s=i / 2, validation_s=0.5, encoded=i * 8,
                       validation_nll=2.99 if i == interval else 2.85)
                  for i in range(interval, steps + 1, interval)]
        runs[name] = dict(data_sha256="a" * 64, optimizer="adamw" if adam else "sgd",
                          update=update, weight_decay=0.01 if adam else 0.0, initial_nll=3.,
                          training_nll=[3.] * steps, points=points, test_nll=3.1 if adam else 2.9,
                          top1_changes=120 if adam else 0, peak_rss_bytes=1024 * 2**20)
    return dict(PROTOCOL, steps=steps, interval=interval, torch="test", transformers="test",
                validation_offsets=list(range(0, 544, 17)), test_offsets=list(range(17, 561, 17)),
                runs=runs)


class LongReportTests(unittest.TestCase):
    def test_context_lengths_and_equal_exposure(self):
        report = json.loads((Path(__file__).resolve().parents[1] / "benchmarks" /
                             "gpt-context-cpu.json").read_text(encoding="utf-8"))
        self.assertIn("| 128 | direct |", check_context(report))
        trial = report["trials"][1]
        for field, value in (("targets", 1024), ("update", "direct"), ("train_s", 0),
                             ("mean_nll", trial["direct"]["mean_nll"] + .01)):
            with patch.dict(trial["in-backward"], {field: value}), self.assertRaises(ValueError):
                check_context(report)
        report["trials"].reverse()
        with self.assertRaises(ValueError):
            check_context(report)

    def setUp(self):
        self.report = example()
        self.runs = self.report["runs"]
        self.fit = self.runs["auto"]

    def test_first_hit_counts_prior_validations_and_keeps_final_quality(self):
        for fit in self.runs.values():
            fit["points"][-1]["validation_nll"] = 3.2
        stats = summarize(self.report)
        self.assertEqual(stats["target_nll"], 2.85)
        run = stats["runs"]["auto"]
        self.assertEqual((run["hit_step"], run["target_s"]), (20, 11.))
        self.assertEqual((run["validation_nll"], run["test_nll"]), (3.2, 2.9))
        self.assertEqual((run["train_s"], run["tokens_per_s"], run["peak_rss_mib"]), (50., 256., 1024))
        self.assertIn("120/512", check(self.report))

    def test_adamw_can_miss_and_follow_a_different_trajectory(self):
        adam = self.runs["adamw"]
        adam["training_nll"][-1] += 0.5
        for point in adam["points"]:
            point["validation_nll"] = 2.9
        run = summarize(self.report)["runs"]["adamw"]
        self.assertIsNone(run["hit_step"])
        self.assertIsNone(run["target_s"])
        self.assertIsNone(run["max_loss_gap"])
        self.assertIn("adamw", check(self.report))

    def test_smoke_requires_explicit_flag_and_full_protocol_is_separate(self):
        small = example(smoke=True)
        self.assertIn("smoke", check(small, smoke=True))
        with self.assertRaises(ValueError):
            check(small)
        with self.assertRaises(ValueError):
            check(self.report, smoke=True)

    def test_protocol_and_method_identity(self):
        for obj, key, value in ((self.report, "interval", 5), (self.report, "target_delta", .1),
                                (self.report, "private_weights", 1),
                                (self.report, "validation_offsets", [0] * 32),
                                (self.report, "test_offsets", list(range(32))),
                                (self.runs["torch"], "data_sha256", "z" * 64),
                                (self.fit, "data_sha256", "b" * 64), (self.fit, "update", "standard"),
                                (self.runs["adamw"], "optimizer", "sgd"),
                                (self.runs["adamw"], "weight_decay", float("nan")),
                                (self.runs["adamw"], "initial_nll", 3.5)):
            with self.subTest(key=key), patch.dict(obj, {key: value}), self.assertRaises(ValueError):
                summarize(self.report)
        del self.runs["adamw"]
        with self.assertRaises(ValueError):
            check(self.report)

    def test_sgd_drift_after_first_hit(self):
        for obj, key, value in ((self.fit, "training_nll", [3.] * 99 + [3.002]),
                                (self.fit["points"][-1], "validation_nll", 2.852),
                                (self.runs["in-backward"], "test_nll", 2.902)):
            with self.subTest(key=key), patch.dict(obj, {key: value}), self.assertRaises(ValueError):
                summarize(self.report)

    def test_incomplete_or_invalid_trajectory(self):
        last = self.fit["points"][-1]
        for obj, key, value in ((self.fit, "training_nll", [3.] * 99), (self.fit, "points", [last]),
                                (self.fit, "peak_rss_bytes", 0), (self.fit, "top1_changes", 513),
                                (self.runs["torch"], "top1_changes", 1), (last, "step", 99),
                                (last, "train_s", 45.), (last, "validation_s", float("inf")),
                                (last, "validation_nll", float("nan")), (last, "encoded", 799),
                                (self.runs["adamw"], "test_nll", -1.)):
            with self.subTest(key=key), patch.dict(obj, {key: value}), self.assertRaises(ValueError):
                check(self.report)
