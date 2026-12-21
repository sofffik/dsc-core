"""Checks for repeated-epoch training of the output matrix and bias."""
import unittest
from unittest.mock import patch

import numpy as np

from dsc_core.finetune import tune_head
from dsc_core.model import WINDOW, hidden_states, initialise
from dsc_core.training import gradients


class TuneHeadTests(unittest.TestCase):
    def setUp(self):
        self.params = initialise(np.random.default_rng(11), dim=7)
        self.corpus = [b"ab" * 13, b"x", bytes(range(39)), b"z" * (WINDOW + 1)]
        self.count = sum(max(0, len(b) - WINDOW) for b in self.corpus)

    def test_cached_and_recomputed_adam_steps(self):
        original = [p.copy() for p in self.params]
        for p in self.params:
            p.setflags(write=False)
        for epochs, size in ((1, 64), (3, 8), (4, 1)):
            args = dict(seed=5, epochs=epochs, batch_size=size)
            cached = tune_head(self.params, self.corpus, cache=True, **args)
            plain = tune_head(self.params, self.corpus, cache=False, **args)
            self.assertEqual(len(cached), 7)
            for i, (a, b) in enumerate(zip(cached, plain)):
                self.assertFalse(np.shares_memory(a, self.params[i]))
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
                np.testing.assert_array_equal(original[i], self.params[i])
                if i < 5:
                    np.testing.assert_array_equal(a, original[i])
                else:
                    self.assertFalse(np.array_equal(a, original[i]))

    def test_one_full_batch_matches_independent_adam_step(self):
        # Include each valid target exactly once, with no cross-file windows.
        examples = [data[i - WINDOW:i + 1] for data in self.corpus
                    for i in range(WINDOW, len(data))]
        matrix = np.array([list(example) for example in examples])
        g = gradients(self.params, matrix[:, :-1], matrix[:, -1], "baseline")
        result = tune_head(self.params, self.corpus, epochs=1, batch_size=self.count)
        for i in (5, 6):
            expected = self.params[i] - 0.01 * g[i] / (np.abs(g[i]) + 1e-8)
            np.testing.assert_allclose(result[i], expected, atol=1e-12, rtol=0)

    def test_encoder_work_respects_epoch_and_batch_boundaries(self):
        for cache, multiplier in ((False, 3), (True, 1)):
            with patch("dsc_core.finetune.hidden_states", wraps=hidden_states) as encoded:
                tune_head(self.params, iter(self.corpus), epochs=3, batch_size=5, cache=cache)
                sizes = [len(call.args[1]) for call in encoded.call_args_list]
                self.assertEqual(sum(sizes), self.count * multiplier)
                self.assertLessEqual(max(sizes), 5)

    def test_cache_limit_is_checked_before_encoding(self):
        required = self.count * 7 * 8
        with patch("dsc_core.finetune.hidden_states") as encoded:
            with self.assertRaisesRegex(ValueError, f"needs {required} bytes"):
                tune_head(self.params, self.corpus, max_cache_bytes=required - 1)
            encoded.assert_not_called()
        cached = tune_head(self.params, self.corpus, max_cache_bytes=required)
        plain = tune_head(self.params, self.corpus, cache=False, max_cache_bytes=0)
        np.testing.assert_allclose(cached[5], plain[5], atol=1e-12, rtol=0)

    def test_invalid_inputs(self):
        for kwargs in [dict(epochs=0), dict(batch_size=2.5), dict(max_cache_bytes=-1),
                       dict(lr=0), dict(lr=np.inf), dict(lr=np.nan)]:
            with self.assertRaises(ValueError):
                tune_head(self.params, self.corpus, **kwargs)
        with self.assertRaises(TypeError):
            tune_head(self.params, ["text"])
        with self.assertRaises(TypeError):
            tune_head(self.params, self.corpus, cache="off")
        with self.assertRaises(ValueError):
            tune_head(self.params, [b"x" * WINDOW])
        with self.assertRaises(ValueError):
            tune_head(self.params[:-1], self.corpus)
