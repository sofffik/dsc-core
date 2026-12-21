"""Run the initial model download branch without network access or large files."""
import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dsc_core import gpt_checkpoint


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "model"
        self.blob = b"small checkpoint fixture"
        self.name = "model.safetensors"
        self.file = self.path / self.name
        self.files = {self.name: hashlib.sha256(self.blob).hexdigest()}

    def test_new_directory_download_then_offline_reuse(self):
        with patch.object(gpt_checkpoint, "FILES", self.files), patch.object(
                gpt_checkpoint, "urlopen", return_value=BytesIO(self.blob)) as fetch:
            gpt_checkpoint.checkpoint(self.path, True)
            self.assertEqual(self.file.read_bytes(), self.blob)
            gpt_checkpoint.checkpoint(self.path, False)
            gpt_checkpoint.checkpoint(self.path, True)
            fetch.assert_called_once_with(
                f"https://huggingface.co/{gpt_checkpoint.MODEL}/resolve/"
                f"{gpt_checkpoint.REVISION}/{self.name}", timeout=120)

    def test_bad_download_never_published(self):
        with patch.object(gpt_checkpoint, "FILES", self.files), patch.object(
                gpt_checkpoint, "urlopen", return_value=BytesIO(b"incomplete")):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                gpt_checkpoint.checkpoint(self.path, True)
            self.assertEqual(list(self.path.iterdir()), [])

    def test_offline_missing_and_wrong_existing_file(self):
        with patch.object(gpt_checkpoint, "FILES", self.files), patch.object(
                gpt_checkpoint, "urlopen", side_effect=AssertionError("unexpected download")):
            with self.assertRaises(ValueError):
                gpt_checkpoint.checkpoint(self.path, False)
            self.path.mkdir()
            self.file.write_bytes(b"keep this")
            with self.assertRaises(ValueError):
                gpt_checkpoint.checkpoint(self.path, True)
            self.assertEqual(self.file.read_bytes(), b"keep this")
