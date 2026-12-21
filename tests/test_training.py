"""Equivalence and correctness of minibatch reuse for the byte predictor."""
import unittest
from unittest.mock import patch

import numpy as np

from dsc_core.model import WINDOW, initialise, forward, validate_params
from dsc_core.training import batches, gradients, train


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)
        self.params = initialise(self.rng, dim=4)
        # Identical rows may have different labels. Some labels also repeat.
        unique = np.zeros((4, WINDOW), dtype=np.uint8)
        unique[1, -1] = 255
        unique[2, 0] = 255
        unique[3, 7] = 1
        self.x = unique[[0, 2, 0, 1, 1, 0, 3, 1]]
        self.target = np.array([3, 0, 3, 255, 23, 4, 4, 255], dtype=np.uint8)

    def assert_matches(self, expected, actual, atol=1e-13):
        self.assertEqual(len(actual), 7)
        for ref, value in zip(expected, actual):
            np.testing.assert_allclose(value, ref, atol=atol, rtol=0, equal_nan=False)

    def test_conflicting_targets_and_noncontiguous_input(self):
        x = self.x.astype(np.int64)[:, ::-1]
        ref = gradients(self.params, x, self.target, "baseline")
        self.assert_matches(ref, gradients(self.params, x, self.target, "grouped"))
        # Repeating each example in a minibatch preserves its mean gradient.
        self.assert_matches(ref, gradients(self.params, x.repeat(4, 0), self.target.repeat(4), "auto"))

    def test_all_contexts_identical(self):
        x = np.zeros((300, WINDOW), dtype=np.uint8)
        y = np.full(len(x), 255, dtype=np.uint8)
        y[-2:] = [0, 16]
        ref = gradients(self.params, x, y, "baseline")
        self.assert_matches(ref, gradients(self.params, x, y, "auto"))

    def test_auto_uses_fewer_forward_rows_and_falls_back(self):
        unique = self.rng.integers(0, 256, (64, WINDOW), dtype=np.uint8)
        for x, count in [(unique, 64), (self.x.repeat(8, 0), 4), (self.x, 8)]:
            y = np.zeros(len(x), dtype=np.uint8)
            with patch("dsc_core.training.forward", wraps=forward) as monitored:
                gradients(self.params, x, y, "auto")
                self.assertEqual(monitored.call_count, 1)
                self.assertEqual(len(monitored.call_args.args[1]), count)

    def test_gradient_matches_finite_differences(self):
        def loss():
            prob = forward(self.params, self.x)[0]
            return -np.log(prob[np.arange(len(self.x)), self.target]).mean()

        g = gradients(self.params, self.x, self.target, "grouped")
        for data, grad in zip(self.params, g):
            idx = np.unravel_index(np.abs(grad).argmax(), grad.shape)
            original, h = data[idx], 1e-5
            data[idx] = original + h
            plus = loss()
            data[idx] = original - h
            minus = loss()
            data[idx] = original
            self.assertAlmostEqual((plus - minus) / (2 * h), grad[idx], delta=1e-8)

    def test_adam_updates_use_current_weights(self):
        corpus = [b"abcd" * 15 + tail for tail in [b"xy", b"aa", b"xy"]]
        for steps in (1, 7):
            args = dict(steps=steps, batch_size=80, seed=17)
            expected = train(corpus, method="baseline", **args)
            for method in ("auto", "grouped", "fast", "adaptive"):
                actual = train(corpus, method=method, **args)
                self.assert_matches(expected, actual, atol=1e-10)
                validate_params(actual)

    def test_fast_gradients_preserve_position_weights_and_conflicting_labels(self):
        # Exercise the full byte range, repeated positions, noncontiguous
        # contexts, repeated labels and a non-default embedding dimension.
        params = initialise(self.rng, dim=7)
        params[4][:] = self.rng.normal(size=params[4].shape)
        x = self.rng.integers(256, size=(257, WINDOW), dtype=np.uint8)
        x[:, -1] = np.arange(len(x), dtype=np.uint8)
        for batch in (x[:1], x, x[:14].repeat(10, 0), self.x.repeat(4, 0)):
            batch = batch[:, ::-1]
            targets = self.rng.integers(256, size=len(batch), dtype=np.uint8)
            ref = gradients(params, batch, targets, "baseline")
            for method in ("fast", "adaptive"):
                with self.subTest(method=method, size=len(batch)):
                    self.assert_matches(ref, gradients(params, batch, targets, method))

    def test_fast_preserves_non_float64_gradient_types(self):
        params = [p.astype(np.float32) for p in self.params]
        ref = gradients(params, self.x, self.target, "baseline")
        for method in ("fast", "adaptive"):
            actual = gradients(params, self.x, self.target, method)
            self.assertEqual([p.dtype for p in actual], [p.dtype for p in ref])
            self.assert_matches(ref, actual, atol=0)

    def test_adaptive_threshold_and_fresh_standalone_calls(self):
        unique = np.zeros((16, WINDOW), dtype=np.uint8)
        unique[:, 0] = np.arange(16)
        for size, repeats, expected in [(15, 14, 15), (16, 1, 16), (16, 2, 14)]:
            x = unique[:size].copy()
            x[:repeats] = x[-1]
            y = np.arange(size)
            with patch("dsc_core.training.forward", wraps=forward) as spy:
                gradients(self.params, x, y, "adaptive")
                self.assertEqual(len(spy.call_args.args[1]), expected)

    def test_adaptive_skips_exact_checks_then_reconsiders(self):
        unique = self.rng.integers(256, size=(32, WINDOW), dtype=np.uint8)
        repeated = self.x.repeat(4, 0)
        y = self.target.repeat(4)
        # A miss, 15 bypasses, two hits and another miss.
        schedule = [(unique, y)] + [(repeated, y)] * 17 + [(unique, y)]
        with patch("dsc_core.training.batches", return_value=schedule):
            baseline = train([], method="baseline")
            with patch("dsc_core.training.np.unique", wraps=np.unique) as searches, \
                    patch("dsc_core.training.forward", wraps=forward) as forwards:
                adaptive = train([], method="adaptive")
                self.assertEqual(searches.call_count, 4)
                rows = [len(call.args[1]) for call in forwards.call_args_list]
                self.assertEqual(rows, [32] * 16 + [4, 4, 32])
        self.assert_matches(baseline, adaptive, atol=1e-10)

    def test_adaptive_preserves_real_samples_and_updates(self):
        data = self.rng.bytes(2048)
        corpus = [data, data[:-200] + b"alternative suffix", data]
        for sampling in ("aligned", "random"):
            args = dict(steps=20, batch_size=43, sampling=sampling, seed=3)
            baseline = train(corpus, method="baseline", **args)
            for method in ("fast", "adaptive"):
                with self.subTest(method=method, sampling=sampling):
                    self.assert_matches(baseline, train(corpus, method=method, **args), atol=1e-10)

    def test_sampling_stays_inside_files(self):
        # Uniform over valid starts gives these two files a 1:3 ratio.
        corpus = [b"a" * 17, b"short", b"b" * 19]
        x, y = next(batches(corpus, 1, 4096, self.rng))
        self.assertEqual(x.shape, (4096, WINDOW))
        self.assertTrue((x == y[:, None]).all())
        self.assertEqual(set(y), {97, 98})
        self.assertAlmostEqual(float(np.mean(y == 97)), 0.25, delta=0.04)

    def test_aligned_offsets_are_uniform_and_exclude_longer_suffixes(self):
        data = [bytes(range(start, start + length)) for start, length in
                [(0, 20), (64, 27), (128, 25)]]
        x, y = next(batches(data, 1, 12000, self.rng, sampling="aligned"))
        rows = y.reshape(-1, 3)
        np.testing.assert_array_equal(rows[:, 1], rows[:, 0] + 64)
        np.testing.assert_array_equal(rows[:, 2], rows[:, 0] + 128)
        np.testing.assert_array_equal(x[:, -1], y - 1)
        self.assertEqual(set(rows[:, 0]), {16, 17, 18, 19})
        hist = np.bincount(rows[:, 0] - 16)
        np.testing.assert_allclose(hist / hist.sum(), 0.25, atol=0.04)

    def test_aligned_partial_groups_and_label_counts(self):
        data = [b"z" * WINDOW + bytes([i]) for i in range(3)]
        for size in (1, 8, 50):
            counts = np.zeros(3)
            for x, y in batches(data, 210, size, self.rng, sampling="aligned"):
                self.assertEqual(len(y), size)
                self.assertEqual(len(set(y[size // 3 * 3:])), size % 3)
                counts += np.bincount(y, minlength=3)
            np.testing.assert_allclose(counts / counts.sum(), 1 / 3, atol=0.08)
            ref = gradients(self.params, x, y, "baseline")
            self.assert_matches(ref, gradients(self.params, x, y, "grouped"))
        args = dict(steps=5, batch_size=50, sampling="aligned", seed=77)
        self.assert_matches(train(data, method="baseline", **args),
                            train(data, method="auto", **args), atol=1e-10)

    def test_input_validation(self):
        for x, y in [(self.x[:, :-1], self.target), (self.x, self.target[:-1]),
                     (self.x, self.target.astype(float)), (self.x[:1], [-1]),
                     (self.x[:1], [256]), (self.x.astype(int) - 1, self.target),
                     (self.x[:0], self.target[:0])]:
            with self.assertRaises(ValueError):
                gradients(self.params, x, y)
        with self.assertRaises(ValueError):
            gradients(self.params, self.x, self.target, "unknown")
        for kwargs in [dict(steps=0), dict(batch_size=-3), dict(lr=0), dict(lr=np.inf),
                       dict(lr=np.nan), dict(method="unknown"), dict(sampling="unknown")]:
            with self.assertRaises(ValueError):
                train([b"test" * 8], **kwargs)
        with self.assertRaises(TypeError):
            train(["not bytes"])
        for corpus in ([], [b"x" * WINDOW]):
            with self.assertRaises(ValueError):
                train(corpus)
        with self.assertRaises(ValueError):
            train([b"x" * 17, b"x" * 16], sampling="aligned")

    def test_parameter_validation(self):
        validate_params(self.params)
        for bad in [self.params[:-1], [self.x] + self.params[1:],
                    self.params[:-1] + [np.zeros(255)], self.params[:-1] + [np.full(256, np.inf)]]:
            with self.assertRaises(ValueError):
                validate_params(bad)

    def test_probability_normalisation(self):
        prob, hidden, weights = forward(self.params, self.x)
        self.assertEqual(hidden.shape, (len(self.x), 4))
        self.assertEqual(prob.shape, (len(self.x), 256))
        self.assertEqual(weights.shape, self.x.shape)
        for matrix in (prob, weights):
            np.testing.assert_allclose(matrix.sum(axis=1), 1, atol=1e-14, rtol=0)


if __name__ == "__main__":
    unittest.main()
