"""Optional PyTorch checks. Run the same cases with and without the torch extra."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from dsc_core.torch_backend import (
        ByteTransformer, TorchScorer, batch_loss, device_for, fit, load_transformer, save_transformer
    )


@unittest.skipUnless(torch is not None, "install the torch extra")
class TransformerTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        torch.manual_seed(23)
        self.model = ByteTransformer(24, 3, 2)
        self.data = b"def first(value):\n    return value + 5\n" * 5

    def test_conflicting_labels_and_gradient_equivalence(self):
        x = np.arange(64, dtype=np.uint8).reshape(4, 16).repeat(8, 0)
        y = np.arange(32, dtype=np.uint8)
        model = self.model.double()
        reference = copy.deepcopy(model)
        base, n = batch_loss(reference, x, y, "baseline")
        auto, m = batch_loss(model, x, y, "auto")
        self.assertEqual((n, m), (32, 4))
        base.backward()
        auto.backward()
        torch.testing.assert_close(base, auto, atol=1e-12, rtol=0)
        for a, b in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=1e-11, rtol=0)

    def test_frozen_session_and_shift(self):
        session = TorchScorer(self.model)
        before = session.score(self.data)
        edit = self.data[:45] + b"XYZ" + self.data[45:]
        fit(self.model, [self.data], steps=2, batch_size=16)
        changed = session.score(edit, "auto")
        full = session.score(edit, "full")
        self.assertGreater(changed.reused, 0)
        np.testing.assert_array_equal(changed.predictions, full.predictions)
        np.testing.assert_allclose(changed.losses, full.losses, atol=1e-5, rtol=0)
        self.assertFalse(np.array_equal(before.losses, TorchScorer(self.model).score(self.data).losses))

    def test_checkpoint_and_unique_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.npz"
            save_transformer(self.model, path)
            with self.assertRaises(FileExistsError):
                save_transformer(self.model, path)
            other = load_transformer(path)
            for a, b in zip(self.model.parameters(), other.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            np.savez(path, architecture=np.array([999, 0, 1, 1]))
            with self.assertRaises(ValueError):
                load_transformer(path)
        x = np.arange(256, dtype=np.uint8).reshape(16, 16)
        _, n = batch_loss(self.model, x, x[:, 0], "auto")
        self.assertEqual(n, 16)

    def test_validation_and_device(self):
        self.model.readout.double()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixed.npz"
            with self.assertRaises(ValueError):
                save_transformer(self.model, path)
            self.assertFalse(path.exists())
        with self.assertRaises(ValueError):
            ByteTransformer(32, 3)
        with self.assertRaises(ValueError):
            batch_loss(self.model, [[0] * 16], [256])
        with self.assertRaises(TypeError):
            TorchScorer(torch.nn.Identity())
        self.assertEqual(device_for("cpu").type, "cpu")
        if not torch.cuda.is_available():
            with self.assertRaises(ValueError):
                device_for("cuda")

    def test_accelerator_if_available(self):
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        model = self.model.to("cuda")
        result = fit(model, [self.data] * 4, steps=2, batch_size=32, sampling="aligned")
        self.assertLessEqual(result["encoded"], 16)
        session = TorchScorer(model)
        session.score(self.data)
        edit = b"inserted paragraph" + self.data
        score = session.score(edit, "auto")
        ref = session.score(edit, "full")
        np.testing.assert_array_equal(score.predictions, ref.predictions)
        np.testing.assert_allclose(score.losses, ref.losses, atol=1e-4, rtol=0)
