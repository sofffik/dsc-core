"""Check the final-position optimization and one update per original batch."""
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
        ByteTransformer, TorchScorer, batch_loss, fit, load_transformer, save_transformer
    )


@unittest.skipUnless(torch is not None, "install the torch extra")
class FastTransformerTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(109)
        self.corpus = [b"same 16 bytes!  " + bytes([i]) for i in range(4)]

    def test_logits_and_gradients_with_conflicting_labels(self):
        # Groups share contexts but the target distribution is not constant.
        x = np.arange(64, dtype=np.uint8).reshape(4, 16).repeat(8, axis=0)
        y = np.arange(32, dtype=np.uint8)
        for depth in (1, 3):
            model = ByteTransformer(24, 3, depth).double()
            ids = torch.as_tensor(x, dtype=torch.long)
            torch.testing.assert_close(model(ids), model(ids, last_only=True), atol=1e-11, rtol=0)
            ref, count = batch_loss(model, x, y, "baseline")
            ref.backward()
            self.assertEqual(count, 32)
            for method, expected in (("fast", 32), ("fast-auto", 4)):
                candidate = copy.deepcopy(model)
                candidate.zero_grad(set_to_none=True)
                actual, count = batch_loss(candidate, x, y, method)
                actual.backward()
                self.assertEqual(count, expected)
                torch.testing.assert_close(actual, ref, atol=1e-11, rtol=0)
                for p, q in zip(model.parameters(), candidate.parameters()):
                    torch.testing.assert_close(p.grad, q.grad, atol=1e-11, rtol=0)

    def test_last_block_projects_just_the_final_position(self):
        model = ByteTransformer(24, 3, 2)
        shapes = []
        for block in model.blocks:
            hook = block.ff.register_forward_pre_hook(lambda m, args: shapes.append(tuple(args[0].shape)))
            self.addCleanup(hook.remove)
        model(torch.zeros((5, 16), dtype=torch.long), last_only=True)
        self.assertEqual(shapes, [(5, 16, 24), (5, 24)])

    def test_multiple_updates_and_partial_chunk(self):
        initial = ByteTransformer(16, 2, 2).double()
        for control, optimized in (("baseline", "fast"), ("auto", "fast-auto")):
            models = [copy.deepcopy(initial) for _ in range(2)]
            stats = [fit(m, self.corpus, method=method, sampling="aligned", seed=109,
                         steps=35, batch_size=19)
                     for m, method in zip(models, (control, optimized))]
            self.assertEqual(stats[0]["encoded"], stats[1]["encoded"])
            self.assertEqual(stats[1]["targets"], 35 * 19)
            self.assertAlmostEqual(stats[0]["last_batch_nll"], stats[1]["last_batch_nll"], places=9)
            for p, q in zip(*[m.parameters() for m in models]):
                torch.testing.assert_close(p, q, atol=1e-9, rtol=0)

    def test_checkpoint_and_shifted_scores(self):
        model = ByteTransformer(24, 3, 3)
        fit(model, self.corpus, steps=2, batch_size=24, method="fast-auto")
        with tempfile.TemporaryDirectory() as td:
            file = Path(td) / "model.npz"
            save_transformer(model, file)
            fast = TorchScorer(load_transformer(file), last_only=True)
        before = b"short example with an edit in the middle of this file. " * 4
        after = before[:61] + b"inserted" + before[61:]
        fast.score(before)
        result = fast.score(after, "auto")
        reference = TorchScorer(model).score(after, "full")
        self.assertGreater(result.reused, 0)
        np.testing.assert_array_equal(result.predictions, reference.predictions)
        np.testing.assert_allclose(result.losses, reference.losses, atol=1e-5, rtol=0)

    def test_cuda_fused_training(self):
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        init = ByteTransformer(64, 2, 2).cuda()
        x = torch.arange(64, dtype=torch.long, device="cuda").reshape(4, 16)
        ref = copy.deepcopy(init)
        actual = copy.deepcopy(init)
        settings = dict(steps=35, batch_size=64, seed=109, sampling="aligned")
        fit(ref, self.corpus, method="baseline", **settings)
        result = fit(actual, self.corpus, method="fast-auto", **settings)
        self.assertEqual(result["encoded"], 35)
        with torch.inference_mode():
            torch.testing.assert_close(actual(x, last_only=True), ref(x), atol=1e-3, rtol=1e-3)
