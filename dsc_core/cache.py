"""Optional local disk cache for scores of committed blobs.

Only use a trusted directory. Checksums detect corruption, not malicious edits.
Entries contain predicted bytes and losses, never the input text or filenames.
"""
from hashlib import sha256
import os
from pathlib import Path
import re
from stat import S_ISREG
import tempfile

import numpy as np

from .model import WINDOW
from .scoring import Score


class PredictionCache:
    """One cache key space per scorer version, window and exact weight snapshot."""

    def __init__(self, directory, params, max_bytes):
        if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
            raise ValueError("max_cache_bytes must be a positive integer")
        self.root = Path(directory) / "dsc-scores-v1"
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.limit = max_bytes
        self.hits = self.misses = 0
        # Bump the schema version whenever the meaning of a prediction changes.
        self._model = sha256(f"dsc-score-v1/{WINDOW}\n".encode())
        for p in params:
            self._model.update(f"{p.dtype.str}/{p.shape}\n".encode())
            self._model.update(p.tobytes())
        self._trim()

    def _key(self, data):
        digest = self._model.copy()
        digest.update(data)
        return digest.digest()

    def get(self, data):
        n = len(data) - WINDOW
        if n <= 0:
            return None
        score = self._load(self._key(data), n)
        if score is None:
            self.misses += 1
        else:
            self.hits += 1
        return score

    def _load(self, key, n):
        """Validate the fixed-width record before using either array."""
        path = self.root / (key.hex() + ".dsc")
        size = 32 + n * 9  # checksum, n uint8 predictions, n float64 losses
        if size > self.limit:
            return None
        try:
            with path.open("rb") as stream:
                record = stream.read(size + 1)
        except (FileNotFoundError, PermissionError):  # Windows: the record is being replaced
            return None
        if len(record) != size or record[:32] != sha256(key + record[32:]).digest():
            return None
        predictions = np.frombuffer(record, np.uint8, count=n, offset=32)
        losses = np.frombuffer(record, "<f8", count=n, offset=32 + n).astype(np.float64, copy=False)
        if not np.isfinite(losses).all() or (losses < 0).any():
            return None
        try:
            os.utime(path, None)
        except (FileNotFoundError, PermissionError):
            pass
        return Score(predictions, losses, reused=n, computed=0, strategy="identical")

    def put(self, data, score):
        n = len(data) - WINDOW
        if n <= 0 or 32 + n * 9 > self.limit:
            return
        key = self._key(data)
        payload = score.predictions.tobytes() + score.losses.astype("<f8", copy=False).tobytes()
        # Atomic replacement keeps concurrent readers from seeing partial records.
        stream = tempfile.NamedTemporaryFile(dir=self.root, delete=False)
        tmp = Path(stream.name)
        try:
            with stream:
                stream.write(sha256(key + payload).digest())
                stream.write(payload)
            try:
                tmp.replace(self.root / (key.hex() + ".dsc"))
            except PermissionError:  # Windows: another process holds this record, which has the same content
                pass
        finally:
            tmp.unlink(missing_ok=True)
        self._trim()

    def _trim(self):
        """Evict the least recently touched records across all model snapshots."""
        records = []
        for path in self.root.glob("*.dsc"):
            if not re.fullmatch("[0-9a-f]{64}[.]dsc", path.name):
                continue
            try:
                stat = path.lstat()
            except FileNotFoundError:
                continue
            if S_ISREG(stat.st_mode):
                records.append((stat.st_mtime_ns, path, stat.st_size))
        excess = sum(size for _, _, size in records) - self.limit
        if excess <= 0:
            return
        for _, path, size in sorted(records):
            try:
                path.unlink(missing_ok=True)
            except PermissionError:  # Windows: open elsewhere; a later trim removes it
                continue
            excess -= size
            if excess <= 0:
                break
