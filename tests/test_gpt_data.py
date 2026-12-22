"""GPT sampler checks with local tokenizers and NumPy only."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "benchmarks"), *sys.path]):
    from gpt_data import CORPUS, REVISION_SOURCE, SOURCES, corpus, token_batches


class GPTDataTests(unittest.TestCase):
    def test_sources_and_constructed_revisions(self):
        data = corpus()
        self.assertEqual(data, corpus())
        self.assertEqual(list(data), ["varied", "revisions"])
        self.assertEqual(len(set(data["varied"])), 4)
        self.assertEqual(data["varied"], [(CORPUS / p).read_text(encoding="utf-8") for p in SOURCES])
        self.assertFalse(any("\r" in text for text in data["varied"]))
        base = data["varied"][SOURCES.index(REVISION_SOURCE)]
        self.assertEqual(len(set(data["revisions"])), 4)
        for seed, text in enumerate(data["revisions"], 42):
            self.assertEqual(len(text.encode()), len(base.encode()))
            self.assertEqual(text.replace(f"seed={seed}", "seed=42"), base)

    def test_deterministic_batches(self):
        for mode, texts in corpus().items():
            args = dict(batch_size=7, length=32, steps=3, seed=31)
            first = list(token_batches(texts, str.encode, mode, **args))
            second = list(token_batches(texts, str.encode, mode, **args))
            self.assertEqual(len(first), 3)
            for x, y in zip(first, second):
                self.assertEqual(x.shape, (7, 33))
                self.assertEqual(x.dtype, np.int64)
                np.testing.assert_array_equal(x, y)

    def test_varied_samples_starts_uniformly_within_files(self):
        # The middle files are too short. Every allowed start is listed here.
        texts = ["ABC", "D", "", "αβγδε"]
        encode = lambda text: list(map(ord, text))
        choices = np.array([encode(s) for s in ("ABC", "αβγ", "βγδ", "γδε")])
        got = next(token_batches(texts, encode, "varied", batch_size=32, length=2,
                                 steps=1, seed=9))
        indices = np.random.default_rng(9).integers(4, size=32)
        self.assertEqual(set(indices), {0, 1, 2, 3})
        np.testing.assert_array_equal(got, choices[indices])

    def test_revisions_share_starts_even_with_partial_groups(self):
        tokens = {"a": [0, 1, 2, 3], "b": [10, 11, 12, 13, 14], "c": [20, 21, 22, 23, 24, 25]}
        for size in (2, 3, 5, 7):
            starts = set()
            for x in token_batches(tokens, tokens.get, "revisions", batch_size=size,
                                   length=2, steps=12, seed=6):
                self.assertEqual(x.shape, (size, 3))
                for i in range(0, size, 3):
                    group = x[i:i + 3]
                    versions = group[:, 0] // 10
                    self.assertEqual(len(set(versions)), len(group))
                    if len(group) == 3:
                        np.testing.assert_array_equal(versions, [0, 1, 2])
                    offset = group[0, 0] % 10
                    starts.add(offset)
                    np.testing.assert_array_equal(group, versions[:, None] * 10 + offset + np.arange(3))
            self.assertEqual(starts, {0, 1})

    def test_exact_fit_and_invalid_inputs(self):
        opts = dict(batch_size=1, length=2, steps=1, seed=7)
        for mode in ("varied", "revisions"):
            batch = next(token_batches(["abc"], str.encode, mode, **opts))
            np.testing.assert_array_equal(batch, [[97, 98, 99]])
            for texts in ([], ["ab"]):
                with self.assertRaises(ValueError):
                    next(token_batches(texts, str.encode, mode, **opts))
        with self.assertRaises(ValueError):
            next(token_batches(["ab", "abcd"], str.encode, "revisions", **opts))
        with self.assertRaises(ValueError):
            next(token_batches(["abc"], str.encode, "other", **opts))
        for key in ("batch_size", "length", "steps"):
            for value in (0, True, 1.5):
                with self.assertRaises(ValueError):
                    next(token_batches(["abc"], str.encode, "varied", **{**opts, key: value}))
        for ids in ([0, 1, -1], [0.5, 1, 2], [[0, 1, 2]], [0, 1, 2**63]):
            with self.assertRaises(ValueError):
                next(token_batches(["abc"], lambda _: ids, "varied", **opts))


if __name__ == "__main__":
    unittest.main()
