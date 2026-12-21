"""Exercise time-to-target reports without PyTorch or downloaded checkpoints."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "benchmarks"), *sys.path]):
    from check_target import check, summarize


def example():
    rows = []
    for i, speed in enumerate((0.5, 1, 2, 4)):
        order = ["baseline", "adaptive"]
        row = dict(seed=171 + i, order=order[::-1] if i % 2 else order)
        for method, scale in (("baseline", 1), ("adaptive", speed)):
            points = [dict(step=j, train_s=j / scale, elapsed_s=j / scale + j / 2,
                           encoded=j * (8 if method == "baseline" else 5), targets=j * 8 * 16,
                           validation_nll=nll, last_train_nll=2.5)
                      for j, nll in zip((2, 4, 6, 8), (2.99, 2.98, 2.97, 2.96))]
            row[method] = dict(initial_nll=3., points=points, test_step=4, test_nll=2.9)
        rows.append(row)
    return dict(model="openai-community/gpt2", device="cpu", trainable_parameters=124439808,
                batch_size=8, length=16, validation_targets=256, test_targets=256,
                initial_nll=3., delta=.02, target_nll=2.98, repeats=4, steps=8, interval=2, trials=rows)


def miss(run):
    for point in run["points"]:
        point["validation_nll"] = 2.9805
    run["test_step"] = 8


class TargetTests(unittest.TestCase):
    def test_complete_first_hit_medians_and_tamper(self):
        report = example()
        s = report["summary"] = summarize(report)
        self.assertTrue(s["verified"])
        self.assertEqual(s["both_hit"], 4)
        self.assertEqual(s["train"]["baseline_s"], 4)
        self.assertEqual(s["train"]["adaptive_s"], 3)
        self.assertEqual(s["train"]["overall_speedup"], 1.5)
        self.assertEqual(s["train"]["wins"], 2)
        self.assertEqual(s["elapsed"]["baseline_s"], 6)
        self.assertEqual(s["adaptive"]["median_final_validation_nll"], 2.96)
        self.assertIn("4/4", check(report))
        s["train"]["wins"] += 1
        with self.assertRaises(ValueError):
            check(report)

    def test_one_miss_excludes_pair_and_unmatched_test(self):
        report = example()
        row = report["trials"][0]
        for m in ("adaptive", "baseline"):
            miss(row[m])
        row["baseline"]["points"][1]["validation_nll"] = 2.98
        row["baseline"].update(test_step=4, test_nll=5)
        s = report["summary"] = summarize(report)
        self.assertTrue(s["verified"])
        self.assertEqual((s["baseline"]["hits"], s["adaptive"]["hits"]), (4, 3))
        self.assertEqual((s["both_hit"], s["test_pairs"]), (3, 3))
        self.assertEqual(s["train"]["median_paired_speedup"], 2)
        self.assertIsNone(s["train"]["overall_speedup"])
        self.assertIsNone(s["elapsed"]["overall_speedup"])
        self.assertIn("Overall speedup unavailable", check(report))

    def test_all_miss(self):
        report = example()
        for row in report["trials"]:
            for m in ("baseline", "adaptive"):
                miss(row[m])
        s = report["summary"] = summarize(report)
        self.assertTrue(s["verified"])
        self.assertEqual(s["both_hit"], 0)
        self.assertTrue(all(value is None for value in s["train"].values()))
        self.assertIn("0/4", check(report))

    def test_report_drift_including_after_hit(self):
        for name in ("validation_nll", "last_train_nll", "test_nll", "initial_nll"):
            report = example()
            run = report["trials"][2]["adaptive"]
            record = run if name in run else run["points"][-1]
            record[name] += .002
            s = report["summary"] = summarize(report)
            self.assertFalse(s["verified"])
            self.assertIsNone(s["train"]["overall_speedup"])
            self.assertIn("FAILED", check(report))

    def test_invalid_measurements(self):
        for key, value in (("train_s", 1), ("elapsed_s", 4.5), ("encoded", 4),
                           ("targets", 4), ("validation_nll", float("nan")),
                           ("last_train_nll", float("inf")), ("step", 6)):
            report = example()
            report["trials"][0]["baseline"]["points"][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(report)
        for key, value in (("repeats", 3), ("interval", 3), ("target_nll", 2.95), ("length", True),
                           ("validation_targets", 255), ("test_offsets", [0] * 16),
                           ("initial_test_nll", float("nan"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize({**example(), key: value})
        report = example()
        report["trials"][1]["adaptive"]["test_step"] = 8
        with self.assertRaises(ValueError):
            summarize(report)


if __name__ == "__main__":
    unittest.main()
