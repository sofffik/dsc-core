"""Incremental results must agree with a fresh calculation of every byte."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from dsc_core.model import WINDOW, forward, initialise
from dsc_core.scoring import Scorer


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)
        self.params = initialise(self.rng, dim=8)
        self.scorer = Scorer(self.params)

    def check(self, data, method="local"):
        result = self.scorer.score(data, method)
        size = max(len(data) - WINDOW, 0)
        self.assertEqual(result.predictions.shape, (size,))
        self.assertEqual(result.losses.shape, (size,))
        self.assertEqual(result.predictions.dtype, np.uint8)
        self.assertEqual(result.losses.dtype, np.float64)
        self.assertEqual(result.reused + result.computed, size)
        self.assertGreaterEqual(result.reused, 0)
        self.assertGreaterEqual(result.computed, 0)
        if size:
            tokens = np.frombuffer(data, np.uint8)
            examples = np.lib.stride_tricks.sliding_window_view(tokens, WINDOW + 1)
            probs = forward(self.params, examples[:, :-1])[0]
            expected = -np.log(probs[np.arange(size), examples[:, -1]])
            np.testing.assert_array_equal(result.predictions, probs.argmax(axis=1))
            np.testing.assert_allclose(result.losses, expected, rtol=0, atol=1e-12)
            self.assertAlmostEqual(result.mean_loss, expected.mean(), places=12)
        else:
            self.assertIsNone(result.mean_loss)
        return result

    def test_insert_delete_and_prefix_control(self):
        original = bytes(range(200))
        inserted = original[:40] + b"ABC" + original[40:]
        self.assertEqual(self.check(original).reused, 0)
        self.assertEqual(self.check(inserted).computed, WINDOW + 3)
        self.assertEqual(self.check(original).computed, WINDOW)
        self.assertEqual(self.check(inserted, "prefix").reused, 40 - WINDOW)
        self.assertEqual(self.check(inserted, "full").reused, 0)
        self.assertEqual(self.check(inserted).computed, 0)
        self.scorer.clear()
        self.assertEqual(self.check(inserted).reused, 0)

    def test_boundaries_and_replacement_of_cache(self):
        data = self.rng.bytes(100)
        self.check(data)
        self.assertEqual(self.check(data + b"123").computed, 3)
        self.assertEqual(self.check(data).computed, 0)
        for length in (WINDOW, 1, 0):
            self.check(data[:length])
            self.assertEqual(self.check(data).reused, 0)
        self.assertEqual(self.check(data[:WINDOW + 1]).reused, 1)

    def test_target_byte_is_part_of_cache_key(self):
        before = self.check(bytes(range(100)))
        after = self.check(bytes(range(99)) + b"!")
        self.assertEqual(after.computed, 1)
        self.assertEqual(before.predictions[-1], after.predictions[-1])
        self.assertNotEqual(before.losses[-1], after.losses[-1])

    def test_model_input_and_outputs_are_isolated(self):
        data = bytearray(range(64))
        result = self.scorer.score(data)
        data[-1] = 255
        updated = self.check(data)
        self.assertEqual(updated.computed, 1)
        with self.assertRaises(ValueError):
            updated.losses.setflags(write=True)
        with self.assertRaises(ValueError):
            result.predictions[0] = 0
        saved = updated.losses.copy()
        updated.losses.shape = (1, -1)
        self.params[-1][7] += 80
        np.testing.assert_array_equal(self.scorer.score(data).losses, saved)
        np.testing.assert_array_equal(self.scorer.score(data, "full").losses, saved)
        self.assertTrue(np.all(Scorer(self.params).score(data).predictions == 7))

    def test_multiple_edits_line_endings_and_batches(self):
        text = b"some ordinary example text\n" * 100
        self.check(text)
        self.check(text.replace(b"\n", b"\r\n"))
        self.check(b"new" + text[:500] + b"changed" + text[510:] + b"end")
        self.check(self.rng.bytes(4200))

    def test_random_binary_edits(self):
        for method in ("ends", "auto", "local"):
            with self.subTest(method=method):
                data = self.rng.integers(0, 5, size=350, dtype=np.uint8).tobytes()
                self.check(data, method)
                for _ in range(40):
                    for _ in range(int(self.rng.integers(1, 4))):
                        start = int(self.rng.integers(0, len(data) + 1))
                        end = start + int(self.rng.integers(0, 25))
                        data = data[:start] + self.rng.bytes(int(self.rng.integers(0, 25))) + data[end:]
                    self.check(data, method)

    def test_auto_skips_search_for_single_edits_and_unrelated_files(self):
        data = bytes(range(200))
        self.assertEqual(self.check(data, "auto").strategy, "full")
        with patch("dsc_core.scoring._matching_rows", side_effect=AssertionError):
            inserted = data[:50] + b"\xff" * 100 + data[50:]
            result = self.check(inserted, "auto")
            self.assertEqual((result.strategy, result.computed), ("ends", 100 + WINDOW))
            self.assertEqual(self.check(data, "auto").computed, WINDOW)
            result = self.check(data[:50] + b"!" + data[51:], "auto")
            self.assertEqual((result.strategy, result.computed), ("ends", WINDOW + 1))
            result = self.check(b"X" * 300, "auto")
            self.assertEqual((result.strategy, result.reused), ("full", 0))

    def test_auto_finds_interior_passage_and_ends_does_not(self):
        data = bytes(range(200))
        updated = b"changed" + data[10:190] + b"ending"
        self.check(data)
        ends = self.check(updated, "ends")
        self.assertEqual((ends.strategy, ends.reused), ("ends", 0))
        self.check(data, "full")
        auto = self.check(updated, "auto")
        self.assertEqual((auto.strategy, auto.reused), ("local", 180 - WINDOW))

    def test_overlapping_ends_and_short_suffix(self):
        for method in ("ends", "auto", "local"):
            self.check(b"x" * 60, "full")
            self.assertEqual(self.check(b"x" * 70, method).computed, 0)
            self.assertEqual(self.check(b"x" * 60, method).computed, 0)
            self.assertEqual(self.check(b"y" * 80 + b"x" * WINDOW, method).reused, 0)
            self.check(b"x" * 60, "full")
            self.assertEqual(self.check(b"y" * 80 + b"x" * (WINDOW + 1), method).reused, 1)

    def test_identical_input_returns_immutable_views_and_full_bypasses(self):
        for data in (b"", self.rng.bytes(40)):
            first = self.check(data)
            with patch.object(Scorer, "_predict_rows", side_effect=AssertionError):
                for method in ("prefix", "ends", "local", "auto"):
                    again = self.check(bytearray(data), method)
                    self.assertEqual((again.strategy, again.computed), ("identical", 0))
                    self.assertIs(first.predictions.base, again.predictions.base)
                    self.assertIs(first.losses.base, again.losses.base)
            full = self.check(data, "full")
            self.assertEqual((full.strategy, full.reused), ("full", 0))

    def test_restore_copies_inputs_and_rejects_malformed_scores_atomically(self):
        data = bytes(range(80))
        source = Scorer(self.params).score(data)
        mutable = replace(source, predictions=source.predictions.copy(), losses=source.losses.copy())
        changed = bytearray(data)
        self.scorer.restore(changed, mutable)
        changed[0] = 42
        mutable.predictions[:] = 0
        mutable.losses[:] = 0
        self.assertEqual(self.check(data).strategy, "identical")
        for bad in (replace(source, predictions=source.predictions[:-1]),
                    replace(source, predictions=source.predictions.astype(np.int32)),
                    replace(source, losses=source.losses[:, None]),
                    replace(source, losses=source.losses.astype(np.float32)),
                    replace(source, losses=np.full_like(source.losses, np.nan)),
                    replace(source, losses=-source.losses),
                    replace(source, reused=-1, computed=source.computed + 1),
                    replace(source, computed=1)):
            with self.assertRaises(ValueError):
                self.scorer.restore(changed, bad)
        with self.assertRaises(TypeError):
            self.scorer.restore(data, None)
        self.assertEqual(self.check(data + b"+", "auto").computed, 1)

    def test_subclass_receives_only_missing_rows_in_bounded_batches(self):
        batches = []

        class SmallBatchScorer(Scorer):
            batch_size = 7

            def _predict_rows(self, tokens, rows):
                batches.append(rows.copy())
                return super()._predict_rows(tokens, rows)

        self.scorer = SmallBatchScorer(self.params)
        data = bytes(range(120))
        self.check(data)
        batches.clear()
        self.check(data[:20] + b"!" + data[21:95] + b"!" + data[96:], "auto")
        self.assertEqual([len(batch) for batch in batches], [7, 7, 7, 7, 6])
        np.testing.assert_array_equal(np.concatenate(batches), np.r_[4:21, 79:96])

    def test_bad_request_leaves_previous_cache_valid(self):
        data = bytes(range(64))
        self.check(data)
        with self.assertRaises(TypeError):
            self.scorer.score("text")
        with self.assertRaises(ValueError):
            self.scorer.score(b"example", "unknown")
        self.assertEqual(self.check(data).computed, 0)
        self.params[0][0, 0] = np.inf
        with self.assertRaises(ValueError):
            Scorer(self.params)
