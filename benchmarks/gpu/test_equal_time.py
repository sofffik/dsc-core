"""Unit tests for equal_time.py (unittest only, no pytest needed).

Run:  python -m unittest test_equal_time -v
"""

import contextlib
import io
import os
import unittest

import equal_time as et

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, "sample.jsonl")


def make_run(mode, lr, seed, curve, step_s, final=None, workload="text",
             init=None, error=None):
    """Build one optimizer-run dict.  Missing init => 'gpt2' (as in the spec)."""
    run = {
        "mode": mode,
        "lr": lr,
        "seed": seed,
        "workload": workload,
        "curve": curve,
        "step_s": step_s,
        "final": curve[-1][1] if final is None else final,
        "error": error,
    }
    if init is not None:
        run["init"] = init
    return run


# ---------------------------------------------------------------------------
# (a) Hand-made case: 2 modes x 3 seeds, expected values computed by hand
# ---------------------------------------------------------------------------
#
# Reference "adamw" at lr=1e-4 (only lr), 3 seeds.
#   curve = [(0, 4.0), (2, 3.0), (4, 2.0)] for every seed, final = 2.0.
#   So its loss curve is L(x) = 4.0 - 0.5*x on x in [0, 4].
#   step_s:
#     seed 0: [1.0, 1.0, 1.0, 1.0]      -> t = [1, 2, 3, 4],   budget B0 = 4.0 s
#     seed 1: [0.5, 0.5, 0.5, 0.5]      -> t = [0.5, 1, 1.5, 2], budget B1 = 2.0 s
#     seed 2: [1.5, 1.0, 1.0, 0.5]      -> t = [1.5, 2.5, 3.5, 4], budget B2 = 4.0 s
#
# Mode "fast" at lr=1e-4 (only lr), 3 seeds:
#
#   seed 0: final = 1.98, curve [(0, 4.0), (2, 3.0), (4, 1.98)],
#           step_s = [1.5, 1.5, 1.5, 1.5] -> t = [1.5, 3.0, 4.5, 6.0], N = 4.
#     Budget B0 = 4.0 lies between t[1] = 3.0 (step 2) and t[2] = 4.5 (step 3):
#         steps_at_budget = 2 + (4.0 - 3.0) / (4.5 - 3.0) = 2 + 2/3 = 8/3.
#     fast curve on [2, 4]: loss = 3.0 + ((x - 2)/2) * (1.98 - 3.0) = 3.0 - 0.51*(x - 2).
#     loss at x = 8/3: 3.0 - 0.51 * (2/3) = 3.0 - 0.34 = 2.66.
#     equal_time = 2.66 / 2.0 - 1 = +0.33.
#     equal_steps = 1.98 / 2.0 - 1 = -0.01 (< 0 -> step win).
#
#   seed 1: final = 1.92, curve [(0, 4.0), (2, 3.0), (4, 1.92)],
#           step_s = [0.5, 0.5, 0.5, 0.75] -> t = [0.5, 1.0, 1.5, 2.25], N = 4.
#     Budget B1 = 2.0 lies between t[2] = 1.5 (step 3) and t[3] = 2.25 (step 4):
#         steps_at_budget = 3 + (2.0 - 1.5) / (2.25 - 1.5) = 3 + 0.5/0.75 = 3 + 2/3 = 11/3.
#     fast curve on [2, 4]: loss = 3.0 + ((x - 2)/2) * (1.92 - 3.0) = 3.0 - 0.54*(x - 2).
#     loss at x = 11/3: 3.0 - 0.54 * (5/3) = 3.0 - 0.9 = 2.1.
#     equal_time = 2.1 / 2.0 - 1 = +0.05.
#     equal_steps = 1.92 / 2.0 - 1 = -0.04 (< 0 -> step win).
#
#   seed 2: final = 1.99, curve [(0, 4.0), (3, 2.5), (4, 1.99)],
#           step_s = [2.0, 1.0, 1.0, 1.0] -> t = [2, 3, 4, 5], N = 4.
#     Budget B2 = 4.0 equals t[2] = 4.0 exactly -> steps_at_budget = 3 (no interp).
#     loss on the curve at x = 3 is 2.5.
#     equal_time = 2.5 / 2.0 - 1 = +0.25.
#     equal_steps = 1.99 / 2.0 - 1 = -0.005 (< 0 -> step win).
#
# Aggregates over the 3 paired seeds:
#   equal_steps = [-0.01, -0.04, -0.005] -> median = -0.01  -> -1.00 %
#   wins_steps  = 3/3 (all < 0)
#   equal_time  = [+0.33, +0.05, +0.25]  -> median = +0.25  -> +25.00 %
#   wins_time   = 0/3 (none < 0)
#   steps_at_budget = [8/3, 11/3, 3]     -> median = 3.00
#   verdict = FAIL (wins_time != n)
# Best lr: adamw 1e-4, fast 1e-4 (only lr each).


def hand_case_runs():
    ref_curve = [[0, 4.0], [2, 3.0], [4, 2.0]]
    ref_steps = {
        0: [1.0, 1.0, 1.0, 1.0],
        1: [0.5, 0.5, 0.5, 0.5],
        2: [1.5, 1.0, 1.0, 0.5],
    }
    runs = [
        make_run("adamw", 1e-4, s, ref_curve, ref_steps[s], final=2.0)
        for s in (0, 1, 2)
    ]
    fast = {
        0: dict(curve=[[0, 4.0], [2, 3.0], [4, 1.98]],
                step_s=[1.5, 1.5, 1.5, 1.5], final=1.98),
        1: dict(curve=[[0, 4.0], [2, 3.0], [4, 1.92]],
                step_s=[0.5, 0.5, 0.5, 0.75], final=1.92),
        2: dict(curve=[[0, 4.0], [3, 2.5], [4, 1.99]],
                step_s=[2.0, 1.0, 1.0, 1.0], final=1.99),
    }
    for s in (0, 1, 2):
        spec = fast[s]
        runs.append(make_run("fast", 1e-4, s, spec["curve"], spec["step_s"],
                             final=spec["final"]))
    return runs


class TestHandComputedCase(unittest.TestCase):
    def test_per_seed_equal_time_by_hand(self):
        runs = hand_case_runs()
        by = {(r["mode"], r["seed"]): r for r in runs}
        # seed: (equal_time, steps_at_budget, loss_at_budget, equal_steps)
        expected = {
            0: (0.33, 8.0 / 3.0, 2.66, -0.01),
            1: (0.05, 11.0 / 3.0, 2.10, -0.04),
            2: (0.25, 3.0, 2.50, -0.005),
        }
        for seed, (exp_t, exp_sab, exp_loss, exp_steps) in expected.items():
            fast = by[("fast", seed)]
            ref = by[("adamw", seed)]
            eq_t, sab, loss = et.equal_time_for_run(fast, ref)
            self.assertAlmostEqual(eq_t, exp_t, delta=1e-9,
                                   msg="equal_time seed %d" % seed)
            self.assertAlmostEqual(sab, exp_sab, delta=1e-9,
                                   msg="steps_at_budget seed %d" % seed)
            self.assertAlmostEqual(loss, exp_loss, delta=1e-9,
                                   msg="loss seed %d" % seed)
            eq_steps = fast["final"] / ref["final"] - 1.0
            self.assertAlmostEqual(eq_steps, exp_steps, delta=1e-9)

    def test_compare_row_by_hand(self):
        rows = et.compare(hand_case_runs(), verbose=False)
        best = [r for r in rows if not r["same_lr"]]
        same = [r for r in rows if r["same_lr"]]
        self.assertEqual(len(best), 1)
        self.assertEqual(len(same), 1)  # fast 1e-4 vs adamw 1e-4 exists

        row = best[0]
        self.assertEqual(row["workload"], "text")
        self.assertEqual(row["init"], "gpt2")  # missing init -> "gpt2"
        self.assertEqual(row["mode"], "fast")
        self.assertEqual(row["best_lr"], 1e-4)
        self.assertEqual(row["ref_best_lr"], 1e-4)
        self.assertEqual(row["seeds"], 3)
        self.assertAlmostEqual(row["median_equal_steps_pct"], -1.00, delta=1e-9)
        self.assertEqual(row["wins_steps"], "3/3")
        self.assertAlmostEqual(row["median_equal_time_pct"], 25.00, delta=1e-9)
        self.assertEqual(row["wins_time"], "0/3")
        self.assertAlmostEqual(row["median_steps_at_budget"], 3.0, delta=1e-9)
        self.assertEqual(row["verdict"], "FAIL")
        self.assertFalse(row["same_lr"])

        self.assertTrue(same[0]["same_lr"])
        self.assertEqual(same[0]["mode"], "fast")
        self.assertAlmostEqual(same[0]["median_equal_time_pct"], 25.00, delta=1e-9)


# ---------------------------------------------------------------------------
# (b) Clamping cases
# ---------------------------------------------------------------------------

class TestClamping(unittest.TestCase):
    def setUp(self):
        # mode run: N = 2 steps, t = [1.0, 2.0], total 2.0 s.
        # curve: (0, 4.0) -> (1, 3.0) -> (2, 1.5); final = 1.5.
        self.mode_run = make_run(
            "m", 1e-4, 0, [[0, 4.0], [1, 3.0], [2, 1.5]], [1.0, 1.0], final=1.5
        )

    def test_budget_beyond_total_time_uses_final(self):
        # Reference budget 10.0 s is far beyond the mode's 2.0 s total.
        ref = make_run("adamw", 1e-4, 0, [[0, 3.0], [2, 1.25]], [5.0, 5.0],
                       final=1.25)
        self.assertAlmostEqual(et.reference_budget(ref), 10.0, delta=1e-12)

        loss, sab = et.loss_at_budget(self.mode_run, 10.0)
        self.assertAlmostEqual(sab, 2.0, delta=1e-9)      # clamped to N
        self.assertAlmostEqual(loss, 1.5, delta=1e-9)     # == final
        self.assertAlmostEqual(loss, self.mode_run["final"], delta=1e-9)

        eq_t, sab2, loss2 = et.equal_time_for_run(self.mode_run, ref)
        self.assertAlmostEqual(sab2, 2.0, delta=1e-9)
        self.assertAlmostEqual(loss2, 1.5, delta=1e-9)
        self.assertAlmostEqual(eq_t, 1.5 / 1.25 - 1.0, delta=1e-9)
        self.assertAlmostEqual(eq_t, 0.2, delta=1e-9)

    def test_budget_below_first_step(self):
        # Reference budget 0.5 s is below the mode's first step time t[0] = 1.0 s.
        # Interpolate between (0 s, step 0) and (1.0 s, step 1):
        #   steps_at_budget = 0 + (0.5 - 0) / (1.0 - 0) * (1 - 0) = 0.5.
        # Curve between (0, 4.0) and (1, 3.0) at x = 0.5: loss = 3.5.
        ref = make_run("adamw", 1e-4, 0, [[0, 3.0], [1, 1.5]], [0.5], final=1.5)
        self.assertAlmostEqual(et.reference_budget(ref), 0.5, delta=1e-12)

        loss, sab = et.loss_at_budget(self.mode_run, 0.5)
        self.assertAlmostEqual(sab, 0.5, delta=1e-9)
        self.assertAlmostEqual(loss, 3.5, delta=1e-9)

        eq_t, sab2, loss2 = et.equal_time_for_run(self.mode_run, ref)
        self.assertAlmostEqual(sab2, 0.5, delta=1e-9)
        self.assertAlmostEqual(loss2, 3.5, delta=1e-9)
        self.assertAlmostEqual(eq_t, 3.5 / 1.5 - 1.0, delta=1e-9)
        self.assertAlmostEqual(eq_t, 4.0 / 3.0, delta=1e-9)

    def test_zero_negative_and_exact_budgets(self):
        # Budget <= 0 clamps to step 0 -> initial loss (curve at step 0).
        for budget in (0.0, -3.0):
            loss, sab = et.loss_at_budget(self.mode_run, budget)
            self.assertAlmostEqual(sab, 0.0, delta=1e-9)
            self.assertAlmostEqual(loss, 4.0, delta=1e-9)
        # Budget exactly at total time clamps to N -> final loss.
        loss, sab = et.loss_at_budget(self.mode_run, 2.0)
        self.assertAlmostEqual(sab, 2.0, delta=1e-9)
        self.assertAlmostEqual(loss, 1.5, delta=1e-9)
        # Budget exactly at the first step time -> step 1 -> curve(1) = 3.0.
        loss, sab = et.loss_at_budget(self.mode_run, 1.0)
        self.assertAlmostEqual(sab, 1.0, delta=1e-9)
        self.assertAlmostEqual(loss, 3.0, delta=1e-9)

    def test_clamping_through_compare(self):
        # Seed 0: reference budget 10 s (beyond mode total 2 s) -> sab 2.0, loss 1.5.
        #   equal_steps = 1.5/1.25 - 1 = +0.2; equal_time = 1.5/1.25 - 1 = +0.2.
        # Seed 1: reference budget 0.5 s (below mode's first step 1.0 s)
        #   -> sab 0.5, loss 3.5.
        #   equal_steps = 1.5/1.5 - 1 = 0.0; equal_time = 3.5/1.5 - 1 = +4/3.
        runs = [
            make_run("adamw", 1e-4, 0, [[0, 3.0], [2, 1.25]], [5.0, 5.0], final=1.25),
            make_run("adamw", 1e-4, 1, [[0, 3.0], [1, 1.5]], [0.5], final=1.5),
            make_run("m", 1e-4, 0, [[0, 4.0], [1, 3.0], [2, 1.5]], [1.0, 1.0], final=1.5),
            make_run("m", 1e-4, 1, [[0, 4.0], [1, 3.0], [2, 1.5]], [1.0, 1.0], final=1.5),
        ]
        rows = et.compare(runs, verbose=False)
        best = [r for r in rows if not r["same_lr"]]
        self.assertEqual(len(best), 1)
        row = best[0]
        self.assertEqual(row["mode"], "m")
        self.assertEqual(row["seeds"], 2)
        self.assertAlmostEqual(row["median_steps_at_budget"], (2.0 + 0.5) / 2.0, delta=1e-9)
        self.assertAlmostEqual(row["median_equal_steps_pct"], (20.0 + 0.0) / 2.0, delta=1e-9)
        self.assertEqual(row["wins_steps"], "0/2")
        exp_time_pct = (0.2 + (3.5 / 1.5 - 1.0)) / 2.0 * 100.0
        self.assertAlmostEqual(row["median_equal_time_pct"], exp_time_pct, delta=1e-9)
        self.assertEqual(row["wins_time"], "0/2")
        self.assertEqual(row["verdict"], "FAIL")


# ---------------------------------------------------------------------------
# (c) Error runs (and lines without "mode") are skipped and counted
# ---------------------------------------------------------------------------

class TestSkippedRecords(unittest.TestCase):
    def test_error_runs_and_non_mode_lines_are_skipped_and_counted(self):
        clean_runs = hand_case_runs()
        noisy = list(clean_runs)
        # Two lines without "mode".
        noisy.insert(0, {"kind": "run_header", "note": "not an optimizer run"})
        noisy.append({"kind": "job", "workload": "text"})
        # Three enforced-error runs that would change the answer if kept:
        #  - fast seed 3 with final 1.0 would add a 4th seed and lower the median;
        #  - a whole "ghost" mode with a great final must produce no rows;
        #  - fast seed 4 with a non-string (non-null) error must also be skipped.
        noisy.append(make_run("fast", 1e-4, 3, [[0, 4.0], [4, 1.0]],
                              [1.5, 1.5, 1.5, 1.5], final=1.0,
                              error="CUDA out of memory"))
        noisy.append(make_run("ghost", 1e-4, 0, [[0, 4.0], [4, 1.0]],
                              [1.5, 1.5, 1.5, 1.5], final=1.0,
                              error="nan loss"))
        noisy.append(make_run("fast", 1e-4, 4, [[0, 4.0], [4, 1.0]],
                              [1.5, 1.5, 1.5, 1.5], final=1.0,
                              error={"type": "OOM"}))

        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            rows_noisy = et.compare(noisy)  # verbose default = True
        msg = buf.getvalue()
        self.assertIn("skipped 2 line(s) without 'mode'", msg)
        self.assertIn("skipped 3 run(s) with non-null 'error'", msg)

        rows_clean = et.compare(clean_runs, verbose=False)
        self.assertEqual(rows_noisy, rows_clean)

        best = [r for r in rows_noisy if not r["same_lr"]]
        self.assertEqual(len(best), 1)
        self.assertEqual(best[0]["seeds"], 3)  # errored seed 3 was not added
        self.assertNotIn("ghost", [r["mode"] for r in rows_noisy])
        # Median final for fast 1e-4 is still of [1.98, 1.92, 1.99] -> -1.00 %.
        self.assertAlmostEqual(best[0]["median_equal_steps_pct"], -1.00, delta=1e-9)
        self.assertAlmostEqual(best[0]["median_equal_time_pct"], 25.00, delta=1e-9)

    def test_error_none_is_kept(self):
        runs = hand_case_runs()  # all have error=None
        self.assertTrue(all(r["error"] is None for r in runs))
        rows = et.compare(runs, verbose=False)
        self.assertEqual(len(rows), 2)


# ---------------------------------------------------------------------------
# Best-lr selection, same-lr rows, verdict rule
# ---------------------------------------------------------------------------

class TestBestLrAndSameLr(unittest.TestCase):
    def test_best_lr_is_lowest_median_final_and_same_lr_rows(self):
        runs = []
        for s in (0, 1, 2):
            # adamw: best lr is 1e-4 (median final 2.0 vs 3.0 at 1e-3).
            runs.append(make_run("adamw", 1e-4, s, [[0, 4.0], [2, 2.0]], [1.0, 1.0], final=2.0))
            runs.append(make_run("adamw", 1e-3, s, [[0, 4.0], [2, 3.0]], [1.0, 1.0], final=3.0))
            # fast: best lr is 1e-3 (median final 1.9 vs 2.1 at 1e-4).
            runs.append(make_run("fast", 1e-4, s, [[0, 4.0], [2, 2.1]], [1.0, 1.0], final=2.1))
            runs.append(make_run("fast", 1e-3, s, [[0, 4.0], [2, 1.9]], [1.0, 1.0], final=1.9))
        # fast at 5e-4 exists, but adamw has no 5e-4 -> no same-lr row for it.
        for s in (0, 1, 2):
            runs.append(make_run("fast", 5e-4, s, [[0, 4.0], [2, 2.5]], [1.0, 1.0], final=2.5))
        # The per-seed finals at 1e-4 vary; use explicit values via seeds 0..2.
        for r in runs:
            if r["mode"] == "fast" and r["lr"] == 1e-4:
                r["final"] = {0: 2.1, 1: 2.0, 2: 2.2}[r["seed"]]
                r["curve"] = [[0, 4.0], [2, r["final"]]]

        rows = et.compare(runs, verbose=False)
        best = [r for r in rows if not r["same_lr"]]
        same = [r for r in rows if r["same_lr"]]

        # Ordering: all best-lr rows first, then same-lr rows.
        self.assertEqual([r["same_lr"] for r in rows], [False, True, True])

        self.assertEqual(len(best), 1)
        b = best[0]
        self.assertEqual(b["mode"], "fast")
        self.assertEqual(b["best_lr"], 1e-3)
        self.assertEqual(b["ref_best_lr"], 1e-4)
        self.assertEqual(b["seeds"], 3)
        # 1.9 / 2.0 - 1 = -0.05; equal_time same because step_s equal and curves linear.
        self.assertAlmostEqual(b["median_equal_steps_pct"], -5.0, delta=1e-9)
        self.assertAlmostEqual(b["median_equal_time_pct"], -5.0, delta=1e-9)
        self.assertEqual(b["wins_steps"], "3/3")
        self.assertEqual(b["wins_time"], "3/3")
        self.assertAlmostEqual(b["median_steps_at_budget"], 2.0, delta=1e-9)
        self.assertEqual(b["verdict"], "PASS")

        # Same-lr rows: only lrs present for BOTH fast and adamw: 1e-4 and 1e-3.
        self.assertEqual(len(same), 2)
        by_lr = {r["best_lr"]: r for r in same}
        self.assertEqual(sorted(by_lr), [1e-4, 1e-3])
        for r in same:
            self.assertTrue(r["same_lr"])
            self.assertEqual(r["best_lr"], r["ref_best_lr"])  # compared at the SAME lr

        # fast 1e-4 vs adamw 1e-4: finals [2.1, 2.0, 2.2] vs 2.0
        #   equal_steps = [+0.05, 0.00, +0.10] -> median +5.00 %, wins 0/3.
        r4 = by_lr[1e-4]
        self.assertEqual(r4["seeds"], 3)
        self.assertAlmostEqual(r4["median_equal_steps_pct"], 5.0, delta=1e-9)
        self.assertEqual(r4["wins_steps"], "0/3")
        self.assertAlmostEqual(r4["median_equal_time_pct"], 5.0, delta=1e-9)
        self.assertEqual(r4["wins_time"], "0/3")
        self.assertAlmostEqual(r4["median_steps_at_budget"], 2.0, delta=1e-9)
        self.assertEqual(r4["verdict"], "FAIL")

        # fast 1e-3 vs adamw 1e-3: 1.9 vs 3.0 -> 1.9/3.0 - 1 = -0.366667 -> -36.67 %
        r3 = by_lr[1e-3]
        self.assertEqual(r3["seeds"], 3)
        self.assertAlmostEqual(r3["median_equal_steps_pct"], (1.9 / 3.0 - 1.0) * 100.0, delta=1e-9)
        self.assertEqual(r3["wins_steps"], "3/3")
        self.assertAlmostEqual(r3["median_equal_time_pct"], (1.9 / 3.0 - 1.0) * 100.0, delta=1e-9)
        self.assertEqual(r3["wins_time"], "3/3")
        self.assertEqual(r3["verdict"], "PASS")


class TestVerdictAndGrouping(unittest.TestCase):
    def _runs(self, n, init="gpt2"):
        runs = []
        for s in range(n):
            runs.append(make_run("adamw", 1e-4, s, [[0, 4.0], [4, 2.0]], [1.0] * 4,
                                 final=2.0, workload="w", init=init))
            runs.append(make_run("better", 1e-4, s, [[0, 4.0], [4, 1.8]], [1.0] * 4,
                                 final=1.8, workload="w", init=init))
        return runs

    def test_pass_requires_at_least_three_seeds(self):
        rows2 = et.compare(self._runs(2), verbose=False)
        b2 = [r for r in rows2 if not r["same_lr"]][0]
        self.assertEqual(b2["seeds"], 2)
        self.assertEqual(b2["wins_steps"], "2/2")
        self.assertEqual(b2["wins_time"], "2/2")
        self.assertEqual(b2["verdict"], "FAIL")  # n < 3

        rows3 = et.compare(self._runs(3), verbose=False)
        b3 = [r for r in rows3 if not r["same_lr"]][0]
        self.assertEqual(b3["seeds"], 3)
        self.assertEqual(b3["wins_steps"], "3/3")
        self.assertEqual(b3["wins_time"], "3/3")
        self.assertAlmostEqual(b3["median_equal_steps_pct"], -10.0, delta=1e-9)
        self.assertAlmostEqual(b3["median_equal_time_pct"], -10.0, delta=1e-9)
        self.assertAlmostEqual(b3["median_steps_at_budget"], 4.0, delta=1e-9)
        self.assertEqual(b3["verdict"], "PASS")

    def test_grouping_by_workload_and_init(self):
        # Same modes, three groups distinguished by (workload, init).
        runs = self._runs(3)  # workload="w", init="gpt2"
        runs += self._runs(3, init="resnet")  # workload="w", init="resnet"
        runs += [dict(r, workload="code") for r in self._runs(3)]

        rows = et.compare(runs, verbose=False)
        best = [r for r in rows if not r["same_lr"]]
        keys = [(r["workload"], r["init"]) for r in best]
        self.assertEqual(keys, [("code", "gpt2"), ("w", "gpt2"), ("w", "resnet")])
        self.assertTrue(all(r["seeds"] == 3 for r in best))
        self.assertTrue(all(r["verdict"] == "PASS" for r in best))

    def test_missing_ref_mode_group_is_skipped(self):
        runs = [make_run("other", 1e-4, s, [[0, 4.0], [4, 2.0]], [1.0] * 4, final=2.0)
                for s in range(3)]
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            rows = et.compare(runs)
        self.assertEqual(rows, [])
        self.assertIn("no 'adamw' runs", buf.getvalue())

    def test_custom_ref(self):
        runs = hand_case_runs()
        rows = et.compare(runs, ref="fast", verbose=False)
        best = [r for r in rows if not r["same_lr"]]
        self.assertEqual([r["mode"] for r in best], ["adamw"])
        r = best[0]
        # Swapped: ref final 1.98 etc.; adamw vs fast.
        # seed 0: ref budget = 6.0 s; adamw t = [1,2,3,4] -> clamped to 4 steps -> loss 2.0.
        #   equal_steps = 2.0/1.98 - 1 = +0.0101...; equal_time = 2.0/1.98 - 1 (same).
        # seed 1: ref budget = 2.25 s; adamw t = [0.5,1,1.5,2] -> clamped to 4 -> loss 2.0.
        #   equal_steps = 2.0/1.92 - 1 = +0.041667; equal_time same.
        # seed 2: ref budget = 5.0 s; adamw t = [1.5,2.5,3.5,4] -> clamped to 4 -> loss 2.0.
        #   equal_steps = 2.0/1.99 - 1 = +0.005025; equal_time same.
        self.assertEqual(r["ref_best_lr"], 1e-4)
        self.assertEqual(r["seeds"], 3)
        import statistics as st
        exp_steps = st.median([2.0 / 1.98 - 1, 2.0 / 1.92 - 1, 2.0 / 1.99 - 1]) * 100.0
        exp_time = st.median([2.0 / 1.98 - 1, 2.0 / 1.92 - 1, 2.0 / 1.99 - 1]) * 100.0
        self.assertAlmostEqual(r["median_equal_steps_pct"], exp_steps, delta=1e-9)
        self.assertAlmostEqual(r["median_equal_time_pct"], exp_time, delta=1e-9)
        self.assertAlmostEqual(r["median_steps_at_budget"], 4.0, delta=1e-9)
        self.assertEqual(r["wins_steps"], "0/3")
        self.assertEqual(r["wins_time"], "0/3")
        self.assertEqual(r["verdict"], "FAIL")


# ---------------------------------------------------------------------------
# Output formatting and CLI
# ---------------------------------------------------------------------------

class TestTableFormatting(unittest.TestCase):
    def test_fmt_lr(self):
        self.assertEqual(et._fmt_lr(1e-4), "1e-4")
        self.assertEqual(et._fmt_lr(3e-4), "3e-4")
        self.assertEqual(et._fmt_lr(1.5e-3), "1.5e-3")
        self.assertEqual(et._fmt_lr(0.01), "0.01")
        self.assertEqual(et._fmt_lr(0.0), "0")

    def test_hand_case_table(self):
        rows = et.compare(hand_case_runs(), verbose=False)
        table = et.format_table(rows)
        lines = table.splitlines()
        self.assertEqual(len(lines), 4)  # header + separator + 2 rows
        self.assertEqual(
            lines[0],
            "| same_lr | workload | init | mode | best_lr | ref_best_lr | seeds | "
            "median_equal_steps_% | wins_steps | median_equal_time_% | wins_time | "
            "median_steps_at_budget | verdict |",
        )
        self.assertEqual(lines[1], "| " + " | ".join(["---"] * 13) + " |")
        self.assertEqual(
            lines[2],
            "| False | text | gpt2 | fast | 1e-4 | 1e-4 | 3 | -1.00% | 3/3 | "
            "+25.00% | 0/3 | 3.00 | FAIL |",
        )
        self.assertEqual(
            lines[3],
            "| True | text | gpt2 | fast | 1e-4 | 1e-4 | 3 | -1.00% | 3/3 | "
            "+25.00% | 0/3 | 3.00 | FAIL |",
        )

    def test_percentages_have_two_decimals_and_sign(self):
        rows = et.compare(hand_case_runs(), verbose=False)
        table = et.format_table(rows)
        self.assertRegex(table, r"\| -1\.00% \| 3/3 \| \+25\.00% \|")
        self.assertNotRegex(table, r"\| 25\.00% \|")  # sign is mandatory


@unittest.skipUnless(os.path.exists(SAMPLE), "sample.jsonl not present")
class TestSample(unittest.TestCase):
    def test_sample_matches_spec_expectation(self):
        rows = et.compare(et.read_jsonl(SAMPLE), verbose=False)
        best = [r for r in rows if not r["same_lr"]]
        same = [r for r in rows if r["same_lr"]]

        # One group (text, gpt2), one non-reference mode (light10).
        self.assertEqual(len(best), 1)
        self.assertEqual({r["mode"] for r in rows}, {"light10"})
        self.assertEqual({(r["workload"], r["init"]) for r in rows}, {("text", "gpt2")})
        self.assertEqual([r["same_lr"] for r in rows], [False, True, True])

        row = best[0]
        self.assertEqual(row["best_lr"], 1e-4)       # light10 best lr = 1e-4
        self.assertEqual(row["ref_best_lr"], 1e-4)   # adamw best lr = 1e-4
        self.assertEqual(row["seeds"], 3)
        self.assertEqual("%+.2f" % row["median_equal_steps_pct"], "-0.07")
        self.assertEqual(row["wins_steps"], "3/3")
        self.assertEqual(row["wins_time"], "0/3")
        self.assertEqual(row["verdict"], "FAIL")
        self.assertTrue(0.14 <= row["median_equal_time_pct"] <= 0.30)

        # Per-seed equal_time: about +0.14 .. +0.30 % for every seed -> wins_time 0/3.
        by = {}
        for rec in et.read_jsonl(SAMPLE):
            if "mode" in rec and rec.get("error") is None:
                by[(rec["mode"], rec["lr"], rec["seed"])] = rec
        per_seed = []
        for s in (0, 1, 2):
            eq_t, _sab, _loss = et.equal_time_for_run(
                by[("light10", 1e-4, s)], by[("adamw", 1e-4, s)]
            )
            per_seed.append(eq_t * 100.0)
        self.assertTrue(all(v > 0.0 for v in per_seed), per_seed)
        self.assertTrue(all(0.14 <= round(v, 2) <= 0.30 for v in per_seed), per_seed)

        # Same-lr rows exist for both lrs at which adamw has runs (1e-4 and 3e-4).
        self.assertEqual(sorted(r["best_lr"] for r in same), [1e-4, 3e-4])
        for r in same:
            self.assertTrue(r["same_lr"])
            self.assertEqual(r["best_lr"], r["ref_best_lr"])
            self.assertEqual(r["seeds"], 3)
        by_lr = {r["best_lr"]: r for r in same}
        self.assertEqual(by_lr[1e-4]["verdict"], "FAIL")  # same as best-lr row here
        self.assertEqual(by_lr[3e-4]["wins_steps"], "3/3")
        self.assertEqual(by_lr[3e-4]["wins_time"], "3/3")
        self.assertEqual(by_lr[3e-4]["verdict"], "PASS")

    def test_cli_prints_markdown_table_best_lr_first(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            rc = et.main([SAMPLE, "--ref", "adamw"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        lines = [l for l in out.splitlines() if l.strip()]
        self.assertTrue(lines[0].startswith("| same_lr |"))
        data = lines[2:]
        self.assertEqual(len(data), 3)
        flags = [l.split("|")[1].strip() for l in data]
        self.assertEqual(flags, ["False", "True", "True"])
        self.assertRegex(out, r"\| -0\.07% \| 3/3 \| \+0\.22% \| 0/3 \|")
        self.assertIn("| FAIL |", data[0])
        self.assertIn("| PASS |", data[2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
