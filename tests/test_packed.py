"""Check chunk boundaries, exact grouping and the original sampling order."""
import unittest
from unittest.mock import patch

import numpy as np

from dsc_core.model import WINDOW
from dsc_core.training import batches

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from dsc_core.packed import packed_batches


@unittest.skipUnless(torch is not None, "install the torch extra")
class PackedTests(unittest.TestCase):
    def assert_batch(self, batch, original, grouped, device="cpu"):
        x, y, inverse = batch
        rows, targets = original
        for t in batch:
            if t is not None:
                self.assertEqual(t.dtype, torch.long)
                self.assertEqual(t.device.type, device)
                self.assertTrue(t.is_contiguous())
        np.testing.assert_array_equal(y.cpu().numpy(), targets)
        unique = sorted(set(map(bytes, rows)))
        combine = grouped and len(rows) >= 16 and len(unique) * 8 <= len(rows) * 7
        if combine:
            self.assertIsNotNone(inverse)
            self.assertEqual(list(map(bytes, x.byte().cpu().numpy())), unique)
            x = x.index_select(0, inverse)
        else:
            self.assertIsNone(inverse)
        np.testing.assert_array_equal(x.cpu().numpy(), rows)

    def test_random_and_aligned_samples_across_chunks(self):
        data = np.random.default_rng(2).bytes(512)
        corpus = [data, data[:300], data[:150] + b"new tail"]
        for sampling in ("random", "aligned"):
            for grouped in (True, False):
                for chunk in (1, 3, 32):
                    with self.subTest(sampling=sampling, grouped=grouped, chunk=chunk):
                        expected = batches(corpus, 7, 37, np.random.default_rng(4), sampling)
                        actual = list(packed_batches(corpus, 7, 37, 4, sampling,
                                                     torch.device("cpu"), grouped, chunk))
                        self.assertEqual(len(actual), 7)
                        for batch, reference in zip(actual, expected, strict=True):
                            self.assert_batch(batch, reference, grouped)
                        # Keep all views alive so allocator reuse cannot mask aliasing.
                        stores = [x.untyped_storage().data_ptr() for x, _, _ in actual]
                        self.assertEqual(len(set(stores)), (7 + chunk - 1) // chunk)
                        pos = 0
                        for i, batch in enumerate(actual):
                            if i % chunk == 0:
                                pos = 0
                            for t in batch:
                                if t is not None:
                                    self.assertEqual(t.untyped_storage().data_ptr(), stores[i])
                                    self.assertEqual(t.storage_offset(), pos)
                                    pos += t.numel()

    def test_no_search_in_baseline_or_small_batch(self):
        corpus = [bytes(WINDOW) + bytes([255]), bytes(WINDOW) + b"\x01"]
        with patch("dsc_core.packed.np.unique", side_effect=AssertionError("unexpected search")):
            for size, grouped in ((1, True), (15, True), (64, False)):
                packed = list(packed_batches(corpus, 2, size, 9, "aligned", "cpu", grouped))
                for x, y, inverse in packed:
                    self.assertEqual(x.shape, (size, WINDOW))
                    self.assertEqual(len(y), size)
                    self.assertIsNone(inverse)

    def test_identical_contexts_keep_every_conflicting_target(self):
        corpus = [bytes(WINDOW) + bytes([label]) for label in (0, 128, 255, 255)]
        expected = batches(corpus, 5, 19, np.random.default_rng(3), "aligned")
        actual = packed_batches(corpus, 5, 19, 3, "aligned", "cpu", chunk_steps=2)
        for batch, reference in zip(actual, expected, strict=True):
            self.assertEqual(len(batch[0]), 1)
            self.assert_batch(batch, reference, True)

    def test_mixed_batch_threshold_within_one_chunk(self):
        rows = np.zeros((16, WINDOW), dtype=np.uint8)
        rows[:, -1] = np.arange(16)
        targets = np.arange(16, dtype=np.uint8)
        schedule = []
        for repeats in (1, 2, 0, 15):
            x = rows.copy()
            x[:repeats] = x[-1]
            schedule.append((x, targets))
        with patch("dsc_core.packed.batches", return_value=iter(schedule)):
            actual = list(packed_batches([], 4, 16, 0, "random", "cpu"))
        self.assertEqual([len(x) for x, _, _ in actual], [16, 14, 16, 1])
        for batch, reference in zip(actual, schedule, strict=True):
            self.assert_batch(batch, reference, True)

    def check_wide_indices(self, device):
        x = np.random.default_rng(5).integers(256, size=(384, WINDOW), dtype=np.uint8)
        x[300:] = x[:84]
        reference = x, x[:, 0].copy()
        with patch("dsc_core.packed.batches", return_value=iter([reference])):
            batch = next(packed_batches([], 1, len(x), 0, "random", device))
        self.assertGreater(int(batch[2].max()), 255)
        self.assert_batch(batch, reference, True, device)

    def test_wide_indices(self):
        self.check_wide_indices("cpu")

    def test_cuda_copies_if_available(self):
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        self.check_wide_indices("cuda")
        corpus = [bytes(range(256))] * 4
        expected = batches(corpus, 9, 256, np.random.default_rng(3), "aligned")
        # Enqueue several transfers before reading back any batch.
        actual = list(packed_batches(corpus, 9, 256, 3, "aligned", "cuda", chunk_steps=2))
        for batch, reference in zip(actual, expected, strict=True):
            self.assert_batch(batch, reference, True, "cuda")

    def test_invalid_inputs(self):
        args = dict(corpus=[bytes(WINDOW + 1)], steps=2, batch_size=16, seed=1,
                    sampling="random", device="cpu")
        for invalid in (dict(chunk_steps=0), dict(chunk_steps=-1), dict(chunk_steps=0.5),
                        dict(chunk_steps=True), dict(steps=0), dict(batch_size=0),
                        dict(corpus=[bytes(WINDOW)]), dict(sampling="unknown"),
                        dict(device="meta")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                list(packed_batches(**(args | invalid)))
        with self.assertRaises(TypeError):
            list(packed_batches(**args, grouped="auto"))


if __name__ == "__main__":
    unittest.main()
