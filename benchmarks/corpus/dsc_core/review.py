"""Score changed text blobs in two local Git commits without a checkout."""
import os
import subprocess
from pathlib import PurePosixPath

from .cache import PredictionCache
from .model import WINDOW
from .scoring import Scorer


_TEXT_SUFFIXES = frozenset("""
    .c .cc .cpp .cs .css .csv .go .h .hpp .html .java .js .json .jsx .kt
    .md .mdx .mjs .php .py .pyi .rb .rs .rst .sh .sql .swift .toml .ts
    .tsx .txt .xml .yaml .yml
""".split())
_TEXT_NAMES = {"Makefile", "Dockerfile", "README", "LICENSE"}


def _git(repo, *args):
    result = subprocess.run(
        ["git", "-C", os.fspath(repo), *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise ValueError(detail or f"git {args[0]} failed")
    return result.stdout


def _commit(repo, ref):
    if not isinstance(ref, str) or not ref or ref.startswith("-"):
        raise ValueError("Expected a Git commit or revision name")
    return _git(repo, "rev-parse", "--verify", "--end-of-options",
                ref + "^{commit}").strip().decode("ascii")


def _changes(repo, base, head):
    raw = _git(repo, "diff", "--raw", "-z", "--no-abbrev", "-M",
               "--no-color", "--no-relative", "--no-ext-diff", "--no-textconv",
               "--ignore-submodules=none", base, head, "--")
    fields = iter(raw.split(b"\0"))
    for header in fields:
        if not header:
            break
        old_mode, mode, old_id, new_id, change = header[1:].decode("ascii").split()
        status = change[0]
        first = next(fields).decode("utf-8", "backslashreplace")
        path = next(fields).decode("utf-8", "backslashreplace") if status in "RC" else first
        yield path, None if status == "A" else first, status, (old_mode, mode), (old_id, new_id)


def _read_pair(repo, path, modes, ids, max_bytes):
    name = PurePosixPath(path)
    if any(mode not in ("000000", "100644", "100755") for mode in modes):
        return None, "non-regular file"
    if name.suffix.lower() not in _TEXT_SUFFIXES and name.name not in _TEXT_NAMES:
        return None, "unsupported file type"
    blobs = []
    for mode, oid in zip(modes, ids):
        if mode == "000000":
            blobs.append(b"")
            continue
        if int(_git(repo, "cat-file", "-s", oid)) > max_bytes:
            return None, "size limit"
        data = _git(repo, "cat-file", "blob", oid)
        if b"\0" in data:
            return None, "binary"
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            return None, "non-UTF-8"
        blobs.append(data)
    return blobs, None


def _score_pair(scorer, old, new, cache):
    scorer.clear()
    if len(new) <= WINDOW:
        return scorer.score(new), None
    if cache is not None:
        hit = cache.get(new)
        if hit is not None:
            return hit, "head"

    origin = None
    if len(old) > WINDOW:
        # An unchanged rename only needs one lookup and one disk record.
        save_base = cache is not None and old != new
        hit = cache.get(old) if save_base else None
        if hit is not None:
            scorer.restore(old, hit)
            origin = "base"
        else:
            previous = scorer.score(old)
            if save_base:
                cache.put(old, previous)
    score = scorer.score(new)
    if cache is not None:
        cache.put(new, score)
    return score, origin


def review(repo, base, head, params, max_bytes=1_000_000,
           cache_dir=None, max_cache_bytes=64 * 1024 * 1024):
    """Report prediction work per change. Counts refer to the new version only.

    Only regular UTF-8 text files of supported types are scored. If either
    version exceeds the per-blob limit, the pair is listed under skipped.
    Deletions have no new positions. No source text is returned.

    Pass a trusted local cache_dir to persist scores, up to max_cache_bytes
    in entry data. cache_hits and cache_misses count whole-blob lookups.
    Each file's cache_hit is "head" (both passes skipped), "base" (reuse
    matching rows from the restored base), or None. Short blobs need no lookup.
    """
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    base, head = _commit(repo, base), _commit(repo, head)
    result = dict(base=base, head=head, files=[], skipped=[], reused=0, computed=0)
    scorer = Scorer(params)
    cache = (PredictionCache(cache_dir, scorer._params, max_cache_bytes)
             if cache_dir is not None else None)
    for path, old_path, status, modes, ids in _changes(repo, base, head):
        pair, reason = _read_pair(repo, path, modes, ids, max_bytes)
        if reason:
            result["skipped"].append(dict(path=path, reason=reason))
            continue
        score, origin = _score_pair(scorer, *pair, cache)
        entry = dict(path=path, old_path=old_path, status=status,
                     computed=score.computed, reused=score.reused,
                     mean_loss=score.mean_loss)
        if cache is not None:
            entry["cache_hit"] = origin
        result["files"].append(entry)
        result["computed"] += score.computed
        result["reused"] += score.reused
    if cache is not None:
        result.update(cache_hits=cache.hits, cache_misses=cache.misses)
    return result
