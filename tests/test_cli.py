"""Continuous editor process, checkpoint round-trips and CLI contracts."""
import contextlib
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from dsc_core import load_model, save_model, train
from dsc_core.cli import main


class TestCLI(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.before = folder / "before.txt"
        self.after = folder / "after.txt"
        self.model = folder / "example.npz"
        self.before.write_text("Testing a local document.\n" * 10, encoding="utf-8")
        self.after.write_bytes(b"Intro\n" + self.before.read_bytes())

    def invoke(self, *args):
        result = StringIO()
        with contextlib.redirect_stdout(result):
            self.assertEqual(main([str(arg) for arg in args]), 0)
        return json.loads(result.getvalue())

    def test_train_compare_tune(self):
        result = self.invoke("train", self.before, "--steps", 2, "-o", self.model,
                             "--validation", self.after)
        self.assertEqual(result["parameters"], 35072)
        self.assertEqual(result["method"], "fast")
        self.assertGreater(result["validation_nats_per_byte"], 0)
        compared = self.invoke("compare", self.before, self.after, "--model", self.model)
        self.assertTrue(compared["verified"])
        self.assertEqual(compared["local"]["computed"], len(b"Intro\n"))
        self.assertEqual(compared["prefix"]["reused"], 0)
        self.assertEqual(compared["auto"]["strategy"], "ends")
        self.assertEqual(compared["auto"]["reused"], compared["ends"]["reused"])
        tuned = self.model.with_name("adapted.npz")
        self.invoke("tune", self.after, "--model", self.model, "--epochs", 2, "-o", tuned)
        original, current = load_model(self.model), load_model(tuned)
        for a, b in zip(original[:5], current[:5]):
            np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(original[-1], current[-1]))

    def test_avoid_unnecessary_work(self):
        result = self.invoke("train", self.before, self.after, "--sampling", "aligned",
                             "--steps", 1, "-o", self.model)
        self.assertEqual(result["method"], "adaptive")
        tuned = self.model.with_name("one.npz")
        single = self.invoke("tune", self.after, "--model", self.model,
                             "--max-cache-mib", 0, "--epochs", 1, "-o", tuned)
        self.assertFalse(single["feature_cache"])

    def test_checkpoint(self):
        params = train([self.before.read_bytes()], steps=1)
        save_model(self.model, params)
        with self.assertRaises(FileExistsError):
            save_model(self.model, params)
        for a, b in zip(params, load_model(self.model)):
            np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            load_model(self.before)
        np.savez(self.model, mystery=np.array([{}], dtype=object))
        with self.assertRaises(ValueError):
            load_model(self.model)
        params[-1][0] = np.inf
        with self.assertRaises(ValueError):
            save_model(self.after, params)

    def test_process(self):
        self.invoke("train", self.before, "--steps", 1, "-o", self.model)
        text = "Проверка текста с переносом\n" * 3
        record = json.dumps({"text": text}, ensure_ascii=False)
        lines = [record, "bad json", '{"text":33}', record, '{"reset":true}', record]
        result = subprocess.run([sys.executable, "-m", "dsc_core", "stream", "--model",
                                 str(self.model)], check=True, input="\n".join(lines).encode(),
                                capture_output=True, timeout=30)
        output = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(output), len(lines))
        self.assertEqual(output[0]["computed"], len(text.encode()) - 16)
        self.assertIn("error", output[1])
        self.assertIn("error", output[2])
        self.assertEqual(output[3]["computed"], 0)
        self.assertEqual(output[4], {"reset": True})
        self.assertEqual(output[0], output[5])
