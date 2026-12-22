"""Compare optimizer runs at equal steps and at equal time.

Pure Python 3 + numpy (no torch).

Input is JSONL: lines with a ``"mode"`` key are optimizer runs, other lines
are ignored.  Runs whose ``"error"`` is not null are skipped as well; both
kinds of skipped records are counted and reported (to stderr).

CLI:
    python equal_time.py FILE.jsonl [--ref adamw]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from decimal import Decimal

import numpy as np


# --------------------------------------------------------------------------
# Input helpers
# --------------------------------------------------------------------------

def read_jsonl(path):
    """Read a JSONL file into a list of parsed records (None for bad lines)."""
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                records.append(None)
    return records


def _norm_run(run):
    """Normalize one optimizer run; fill optional keys with their defaults."""
    init = run.get("init")
    if init is None or init == "":
        init = "gpt2"
    warmup = run.get("warmup")
    if warmup is None:
        warmup = 0
    curve = [(float(p[0]), float(p[1])) for p in (run.get("curve") or [])]
    step_s = [float(x) for x in (run.get("step_s") or [])]
    final = run.get("final")
    if final is None:
        # "final" is defined as the last curve loss; fall back to it if absent.
        final = max(curve, key=lambda p: p[0])[1] if curve else float("nan")
    return {
        "mode": run["mode"],
        "lr": float(run["lr"]),
        "seed": run.get("seed"),
        "workload": run.get("workload"),
        "init": init,
        "warmup": warmup,
        "curve": curve,
        "final": float(final),
        "step_s": step_s,
        "error": run.get("error"),
    }


# --------------------------------------------------------------------------
# Equal-time math
# --------------------------------------------------------------------------

def reference_budget(ref_run):
    """Time budget of a reference run = sum of its per-step seconds."""
    return float(math.fsum(float(x) for x in (ref_run.get("step_s") or [])))


def loss_at_budget(run, budget):
    """Return ``(loss, steps_at_budget)`` for ``run`` at cumulative time ``budget``.

    ``steps_at_budget`` is the linear interpolation of step number (1..N)
    against cumulative time ``t`` at ``budget``, clamped to [0, N].  Below the
    first step time it interpolates between ``(0 s, step 0)`` and
    ``(t[0], step 1)``; at or beyond the total time it is N.  The loss is then
    the linear interpolation of the run's curve (x = step, y = loss) at that
    step.  Returns ``(None, None)`` when the run has no ``step_s``.
    """
    step_s = [float(x) for x in (run.get("step_s") or [])]
    n = len(step_s)
    if n == 0:
        return None, None

    cum = np.cumsum(np.asarray(step_s, dtype=float))
    # Time-axis knots: (0 s -> step 0), then (t[i] -> step i+1).
    time_knots = np.concatenate(([0.0], cum))
    step_knots = np.arange(0.0, n + 1, dtype=float)
    steps_at_budget = float(np.interp(float(budget), time_knots, step_knots))
    # np.interp already clamps to the end knots [0, N]; clamp explicitly too.
    if steps_at_budget < 0.0:
        steps_at_budget = 0.0
    elif steps_at_budget > float(n):
        steps_at_budget = float(n)

    curve = sorted(run.get("curve") or [], key=lambda p: float(p[0]))
    if not curve:
        return None, steps_at_budget
    curve_x = np.asarray([float(p[0]) for p in curve], dtype=float)
    curve_y = np.asarray([float(p[1]) for p in curve], dtype=float)
    loss = float(np.interp(steps_at_budget, curve_x, curve_y))
    return loss, steps_at_budget


def equal_time_for_run(mode_run, ref_run):
    """Equal-time comparison of one mode run against one reference run.

    Returns ``(equal_time, steps_at_budget, loss)`` or ``(None, None, None)``
    when the mode run has no step times or the reference final is zero.
    ``equal_time = loss / final(ref) - 1`` where ``loss`` is the mode's loss
    when its cumulative time reaches the reference budget ``sum(step_s)``.
    """
    ref_final = float(ref_run["final"])
    if ref_final == 0.0:
        return None, None, None
    budget = reference_budget(ref_run)
    loss, steps_at_budget = loss_at_budget(mode_run, budget)
    if loss is None:
        return None, None, None
    return loss / ref_final - 1.0, steps_at_budget, loss


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------

def _paired(mode_by_seed, ref_by_seed):
    """Paired per-seed metrics for seeds present in both mappings."""
    def seed_key(s):
        if isinstance(s, (int, float)) and not isinstance(s, bool):
            return (0, s, "")
        return (1, 0.0, str(s))

    out = []
    seeds = sorted(set(mode_by_seed) & set(ref_by_seed), key=seed_key)
    for seed in seeds:
        mrun = mode_by_seed[seed]
        rrun = ref_by_seed[seed]
        ref_final = float(rrun["final"])
        if ref_final == 0.0:
            continue
        eq_steps = float(mrun["final"]) / ref_final - 1.0
        eq_time, steps_at_budget, _loss = equal_time_for_run(mrun, rrun)
        if eq_time is None:
            continue
        out.append({
            "seed": seed,
            "equal_steps": eq_steps,
            "equal_time": eq_time,
            "steps_at_budget": steps_at_budget,
        })
    return out


def _make_row(workload, init, mode, mode_lr, ref_lr, mode_by_seed, ref_by_seed,
              same_lr):
    pairs = _paired(mode_by_seed, ref_by_seed)
    if not pairs:
        return None
    n = len(pairs)
    eq_steps = [p["equal_steps"] for p in pairs]
    eq_time = [p["equal_time"] for p in pairs]
    steps_at_budget = [p["steps_at_budget"] for p in pairs]

    wins_steps = sum(1 for v in eq_steps if v < 0.0)
    wins_time = sum(1 for v in eq_time if v < 0.0)
    verdict = "PASS" if (wins_steps == n and wins_time == n and n >= 3) else "FAIL"

    return {
        "same_lr": bool(same_lr),
        "workload": workload,
        "init": init,
        "mode": mode,
        "best_lr": float(mode_lr),
        "ref_best_lr": float(ref_lr),
        "seeds": n,
        "median_equal_steps_pct": float(statistics.median(eq_steps)) * 100.0,
        "wins_steps": "%d/%d" % (wins_steps, n),
        "median_equal_time_pct": float(statistics.median(eq_time)) * 100.0,
        "wins_time": "%d/%d" % (wins_time, n),
        "median_steps_at_budget": float(statistics.median(steps_at_budget)),
        "verdict": verdict,
    }


def compare(runs, ref="adamw", verbose=True):
    """Compare every non-reference mode against ``ref`` inside each group.

    ``runs`` is a list of run/record dicts (or a path to a JSONL file).
    Records without a ``"mode"`` key and runs with a non-null ``"error"``
    are skipped, counted and reported to stderr.

    Returns a list of row dicts: one best-lr row per (group, mode) with
    ``same_lr=False``, followed by one row per (group, mode, lr) whose lr
    also exists for the reference, with ``same_lr=True``.
    """
    if isinstance(runs, (str, os.PathLike)):
        runs = read_jsonl(runs)

    n_no_mode = 0
    n_error = 0
    clean = []
    for record in runs:
        if not isinstance(record, dict) or record.get("mode") is None:
            n_no_mode += 1
            continue
        if record.get("error") is not None:
            n_error += 1
            continue
        clean.append(_norm_run(record))

    if verbose:
        print(
            "equal_time: skipped %d line(s) without 'mode'; skipped %d run(s) "
            "with non-null 'error'; kept %d run(s)"
            % (n_no_mode, n_error, len(clean)),
            file=sys.stderr,
        )

    groups = defaultdict(list)
    for run in clean:
        groups[(run["workload"], run["init"])].append(run)

    best_rows = []
    same_rows = []

    for key in sorted(groups, key=lambda k: (str(k[0]), str(k[1]))):
        workload, init = key
        group_runs = groups[key]

        # mode -> lr -> seed -> run
        tab = defaultdict(lambda: defaultdict(dict))
        for run in group_runs:
            tab[run["mode"]][run["lr"]][run["seed"]] = run

        modes = sorted(tab, key=str)
        if ref not in tab:
            if verbose:
                print(
                    "equal_time: group (workload=%r, init=%r) has no %r runs; "
                    "skipped" % (workload, init, ref),
                    file=sys.stderr,
                )
            continue

        # 1. Best lr per mode: lowest median final across its seeds.
        best_lr = {}
        for mode in modes:
            med_by_lr = {}
            for lr, seed_map in tab[mode].items():
                finals = [r["final"] for r in seed_map.values()]
                if finals:
                    med_by_lr[lr] = float(statistics.median(finals))
            if med_by_lr:
                best_lr[mode] = min(med_by_lr, key=lambda lr: (med_by_lr[lr], lr))

        if ref not in best_lr:
            continue
        ref_best = best_lr[ref]
        ref_by_seed = tab[ref][ref_best]

        # 2./3./4. Best-lr rows for every other mode.
        for mode in modes:
            if mode == ref or mode not in best_lr:
                continue
            lr = best_lr[mode]
            row = _make_row(
                workload, init, mode, lr, ref_best,
                tab[mode][lr], ref_by_seed, same_lr=False,
            )
            if row is not None:
                best_rows.append(row)

        # 5. Same-lr rows for every (mode, lr) against the reference at that lr.
        for mode in modes:
            if mode == ref:
                continue
            for lr in sorted(tab[mode]):
                if lr not in tab[ref]:
                    continue
                row = _make_row(
                    workload, init, mode, lr, lr,
                    tab[mode][lr], tab[ref][lr], same_lr=True,
                )
                if row is not None:
                    same_rows.append(row)

    return best_rows + same_rows


# --------------------------------------------------------------------------
# Markdown output
# --------------------------------------------------------------------------

TABLE_COLUMNS = [
    ("same_lr", "same_lr"),
    ("workload", "workload"),
    ("init", "init"),
    ("mode", "mode"),
    ("best_lr", "best_lr"),
    ("ref_best_lr", "ref_best_lr"),
    ("seeds", "seeds"),
    ("median_equal_steps_pct", "median_equal_steps_%"),
    ("wins_steps", "wins_steps"),
    ("median_equal_time_pct", "median_equal_time_%"),
    ("wins_time", "wins_time"),
    ("median_steps_at_budget", "median_steps_at_budget"),
    ("verdict", "verdict"),
]


def _fmt_lr(lr):
    """Format a learning rate compactly (e.g. 0.0001 -> '1e-4')."""
    lr = float(lr)
    if lr == 0.0:
        return "0"
    try:
        d = Decimal(repr(lr)).normalize()
        sign, digits, exp = d.as_tuple()
        if not isinstance(exp, int):
            return str(lr)
        mant = str(digits[0])
        if len(digits) > 1:
            mant += "." + "".join(str(x) for x in digits[1:])
        e = exp + len(digits) - 1
        prefix = "-" if sign else ""
        if -2 <= e <= 2:
            return "%g" % lr
        return "%s%se%d" % (prefix, mant, e)
    except Exception:
        return str(lr)


def _fmt_cell(key, value):
    if key == "same_lr":
        return "True" if value else "False"
    if key in ("best_lr", "ref_best_lr"):
        return _fmt_lr(value)
    if key.endswith("_pct"):
        return "%+.2f%%" % float(value)
    if key == "median_steps_at_budget":
        return "%.2f" % float(value)
    if key == "seeds":
        return str(int(value))
    return str(value)


def format_table(rows):
    """Render rows (best-lr first, then same-lr) as a Markdown table."""
    headers = [label for _, label in TABLE_COLUMNS]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        cells = [_fmt_cell(key, row.get(key)) for key, _ in TABLE_COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Equal-steps / equal-time optimizer comparison table."
    )
    parser.add_argument("file", help="JSONL file of optimizer runs")
    parser.add_argument("--ref", default="adamw", help="reference mode (default: adamw)")
    args = parser.parse_args(argv)

    records = read_jsonl(args.file)
    rows = compare(records, ref=args.ref)
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
