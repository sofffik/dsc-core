"""Exercise the CPU comparison checks without loading GPT-2 or the optimizers."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "benchmarks"), *sys.path]):
    from check_compete import ARMS, DATA, PROTOCOL, check, summarize


def example(steps=6):
    report = dict(PROTOCOL, steps=steps, torch="test", transformers="test", workloads={})
    for name, arms in ARMS.items():
        digest, positions = DATA[steps][name]
        trials = []
        for i, order in enumerate((arms, arms[::-1])):
            runs = {}
            for arm in order:
                runs[arm] = dict(seconds=(1 if arm == "prefix" else 2) + i,
                                 peak_rss_bytes=(i + 1) * 2**20, training_nll=[2.] * steps,
                                 encoded_positions=positions if arm.endswith("prefix") else 128 * steps,
                                 test_nll=2., max_training_diff=0., test_diff=0., top1_changes=0,
                                 max_token_diff=0.)
            trials.append(dict(order=order, runs=runs))
        times = {arm: 1.5 if arm == "prefix" else 2.5 for arm in arms}
        report["workloads"][name] = dict(trials=trials, data_sha256=digest, median_s=times)
    return report


class CompeteTests(unittest.TestCase):
    def setUp(self):
        self.report = example()
        self.case = self.report["workloads"]["shared"]
        self.trial = self.case["trials"][1]
        self.run = self.trial["runs"]["optimi_prefix"]

    def test_measures_speed_and_keeps_prediction_changes_visible(self):
        self.run.update(top1_changes=2, test_nll=2.0001, max_token_diff=.001,
                        test_diff=2.0001 - 2.)
        stats = summarize(self.report)["shared"]["optimi_prefix"]
        self.assertAlmostEqual(stats["speedup"], 2.5 / 1.5)
        self.assertEqual((stats["wins"], stats["peak_rss_mib"]), (2, 2))
        self.assertIn("2/256", check(self.report))

    def test_smoke_requires_explicit_flag(self):
        self.assertIn("smoke", check(example(2), smoke=True))
        with self.assertRaises(ValueError):
            check(example(2))
        with self.assertRaises(ValueError):
            check(self.report, smoke=True)

    def test_protocol_and_all_contenders(self):
        for obj, key, value in ((self.report, "lomo_optim", "other"), (self.report, "private_weights", 1),
                                (self.case, "data_sha256", "a" * 64), (self.trial, "order", ARMS["shared"]),
                                (self.case["median_s"], "prefix", .5), (self.case, "trials", [self.trial])):
            with self.subTest(key=key), patch.dict(obj, {key: value}), self.assertRaises(ValueError):
                check(self.report)
        del self.trial["runs"]["torch_prefix"]
        with self.assertRaises(ValueError):
            check(self.report)

    def test_recomputes_gaps_and_rejects_invalid_metrics(self):
        for key, value in (("training_nll", [2.] * 5), ("training_nll", [2.0001] * 6),
                           ("test_nll", 2.01), ("max_training_diff", .0001), ("test_diff", .0001),
                           ("max_token_diff", float("nan")), ("peak_rss_bytes", 0),
                           ("seconds", float("inf")), ("encoded_positions", 768), ("top1_changes", 129)):
            with self.subTest(key=key), patch.dict(self.run, {key: value}), self.assertRaises(ValueError):
                check(self.report)
        self.run.update(test_nll=2.01, test_diff=2.01 - 2., max_token_diff=.02)
        with self.assertRaises(ValueError):
            check(self.report)
