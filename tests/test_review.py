"""The Git adapter compares committed byte sequences without running them."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dsc_core.model import WINDOW, initialise
from dsc_core.review import review
from dsc_core.scoring import Scorer


@unittest.skipUnless(shutil.which("git"), "requires Git")
class TestReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.git("init", "-q")
        self.params = initialise(np.random.default_rng(13), dim=4)
        self.cache = self.repo / ".git" / "score-cache"

    def git(self, *args):
        return subprocess.check_output([
            "git", "-C", str(self.repo), "-c", "user.name=Test",
            "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false",
            "-c", "core.autocrlf=false", *args,
        ])

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-qm", "fixture")
        return self.git("rev-parse", "HEAD").decode().strip()

    def test_committed_changes(self):
        old = b"first line\n" + b"line after a change\n" * 4
        new = b"first line\ninserted\n" + old[11:]
        renamed = b"original name will change\n"
        added = b"raise RuntimeError('Never run submitted files')\n"
        (self.repo / "note.md").write_bytes(old)
        (self.repo / "old.txt").write_bytes(renamed)
        (self.repo / "deleted.c").write_bytes(b"int main(void) { return 42; }\n")
        base = self.commit()
        (self.repo / "note.md").write_bytes(new)
        name = "-name with spaces.txt" if os.name == "nt" else "-name with\ta newline\n.txt"
        (self.repo / "old.txt").rename(self.repo / name)
        (self.repo / "deleted.c").unlink()
        (self.repo / "added.py").write_bytes(added)
        head = self.commit()
        (self.repo / "note.md").write_bytes(b"uncommitted")
        report = review(self.repo, "HEAD~1", "HEAD", self.params)
        self.assertNotIn("cache_hits", report)
        self.assertNotIn("cache_hit", report["files"][0])
        self.assertEqual((report["base"], report["head"]), (base, head))
        self.assertEqual(report["skipped"], [])
        rows = {entry["path"]: entry for entry in report["files"]}
        self.assertEqual(rows[name]["old_path"], "old.txt")
        self.assertEqual(rows[name]["status"], "R")
        self.assertEqual(rows[name]["reused"], len(renamed) - WINDOW)
        self.assertEqual(rows["added.py"]["computed"], len(added) - WINDOW)
        self.assertEqual(rows["deleted.c"]["computed"], 0)
        self.assertIsNone(rows["deleted.c"]["mean_loss"])
        self.assertGreater(rows["note.md"]["reused"], 0)
        self.assertAlmostEqual(rows["note.md"]["mean_loss"], Scorer(self.params).score(new).mean_loss)
        self.assertEqual(report["computed"] + report["reused"],
                         len(added) + len(renamed) + len(new) - 3 * WINDOW)
        self.assertNotIn("Never run", json.dumps(report, allow_nan=False))
        self.assertEqual((self.repo / "note.md").read_bytes(), b"uncommitted")

    def test_skipped_and_short_files(self):
        (self.repo / "large.txt").write_bytes(b"x" * 101)
        self.commit()
        for name, value in {"large.txt": b"now small", "binary.c": b"\0\x01",
                            "unknown.xyz": b"unknown", "tiny.txt": b"",
                            "wide.md": b"\xff", "new.txt": b"y" * 101}.items():
            (self.repo / name).write_bytes(value)
        self.commit()
        report = review(self.repo, "HEAD^", "HEAD", self.params, max_bytes=100)
        self.assertEqual([row["path"] for row in report["files"]], ["tiny.txt"])
        self.assertEqual(report["computed"] + report["reused"], 0)
        self.assertEqual({r["path"]: r["reason"] for r in report["skipped"]},
                         {"large.txt": "size limit", "new.txt": "size limit",
                          "binary.c": "binary", "unknown.xyz": "unsupported file type",
                          "wide.md": "non-UTF-8"})

    def test_refs_and_limits(self):
        (self.repo / "first.py").write_bytes(b"# initial")
        self.commit()
        report = review(self.repo, "HEAD", "HEAD", self.params)
        self.assertEqual(report["files"], [])
        for ref in ("--help", "missing-commit", ""):
            with self.assertRaises(ValueError):
                review(self.repo, ref, "HEAD", self.params)
        with self.assertRaises(ValueError):
            review(self.repo, "HEAD", "HEAD", self.params, max_bytes=0)
        with self.assertRaises(ValueError):
            review(self.repo, "HEAD", "HEAD", self.params, cache_dir=self.cache, max_cache_bytes=0)

    def revisions(self):
        for letter in (b"A", b"B", b"C"):
            (self.repo / "x.txt").write_bytes(
                b"A private sentence in a file. " + letter + b" The rest stays the same.\n")
            self.commit()

    def cached_review(self, **kwargs):
        return review(self.repo, "HEAD^", "HEAD", self.params, cache_dir=self.cache, **kwargs)

    def test_successive_commits_and_restart(self):
        self.revisions()
        cold = review(self.repo, "HEAD~2", "HEAD^", self.params, cache_dir=self.cache)
        self.assertEqual((cold["cache_hits"], cold["cache_misses"]), (0, 2))
        self.assertIsNone(cold["files"][0]["cache_hit"])
        records = list(self.cache.rglob("*.dsc"))
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertNotIn(b"A private sentence", record.read_bytes())

        follow = self.cached_review()
        self.assertEqual((follow["cache_hits"], follow["cache_misses"]), (1, 1))
        self.assertEqual(follow["files"][0]["cache_hit"], "base")
        fresh = review(self.repo, "HEAD^", "HEAD", self.params)
        self.assertGreater(follow["computed"], 0)
        self.assertGreater(follow["reused"], 0)
        self.assertEqual(follow["files"][0], dict(fresh["files"][0], cache_hit="base"))

        script = """
import json, sys, numpy as np
from dsc_core.model import initialise
from dsc_core.review import review
params = initialise(np.random.default_rng(13), dim=4)
print(json.dumps(review(sys.argv[1], "HEAD^", "HEAD", params, cache_dir=sys.argv[2])))
"""
        warm = json.loads(subprocess.check_output(
            [sys.executable, "-c", script, str(self.repo), str(self.cache)],
            cwd=Path(__file__).resolve().parents[1],
        ))
        self.assertEqual((warm["cache_hits"], warm["cache_misses"]), (1, 0))
        self.assertEqual(warm["files"][0]["cache_hit"], "head")
        self.assertEqual(warm["computed"], 0)
        self.assertEqual(warm["reused"], fresh["computed"] + fresh["reused"])
        self.assertEqual(warm["files"][0]["mean_loss"], fresh["files"][0]["mean_loss"])
        self.params[-1][0] = np.nextafter(0.0, 1.0)
        self.assertEqual(self.cached_review()["cache_misses"], 2)

    def test_corrupt_or_misplaced_records(self):
        self.revisions()
        cold = self.cached_review()
        a, b = self.cache.rglob("*.dsc")
        first, second = a.read_bytes(), b.read_bytes()
        a.write_bytes(second)
        b.write_bytes(first)
        self.assertEqual(self.cached_review(), cold)
        a.write_bytes(first[:-1])
        b.write_bytes(second[:-1] + bytes([second[-1] ^ 1]))
        self.assertEqual(self.cached_review(), cold)
        self.assertEqual(self.cached_review()["cache_hits"], 1)

    def test_cache_budget_and_concurrent_writers(self):
        self.revisions()
        with ThreadPoolExecutor(max_workers=4) as pool:
            reports = list(pool.map(lambda _: self.cached_review(), range(4)))
        self.assertEqual(len({r["files"][0]["mean_loss"] for r in reports}), 1)
        a, b = self.cache.rglob("*.dsc")
        unrelated = a.parent / "notes.dsc"
        unrelated.write_bytes(b"keep")
        self.cached_review(max_cache_bytes=a.stat().st_size)
        self.assertEqual(int(a.exists()) + int(b.exists()), 1)
        self.assertEqual(self.cached_review(max_cache_bytes=1)["cache_hits"], 0)
        self.assertEqual(list(a.parent.iterdir()), [unrelated])
