"""Check the CUDA update and input-reuse paths on a tiny offline GPT-2."""
import copy
import unittest

try:
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
except ModuleNotFoundError as exc:
    if exc.name not in ("torch", "transformers"):
        raise
    torch = None
else:
    from dsc_core.causal import causal_loss_stats
    from dsc_core.sgd import sgd_step


@unittest.skipUnless(torch is not None, "install the gpt2 extra")
@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA is not available")
class CudaPathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1222)
        cfg = GPT2Config(vocab_size=257, n_positions=128, n_embd=64, n_layer=2, n_head=4)
        cfg._attn_implementation = "sdpa"
        self.model = GPT2LMHeadModel(cfg).cuda().eval()

    def check_updates(self, update):
        lr = 0.05
        batches = [torch.randint(257, (4, 17)) for _ in range(3)]
        start = [p.detach().clone() for p in self.model.parameters()]
        ref = copy.deepcopy(self.model)
        opt = torch.optim.SGD(ref.parameters(), lr=lr, foreach=False)
        with sgd_step(self.model, lr, update) as step:
            for tokens in batches:
                opt.zero_grad(set_to_none=True)
                causal_loss_stats(ref, tokens, "baseline")[0].backward()
                opt.step()
                step(causal_loss_stats(self.model, tokens, "baseline")[0])
        for (name, p), q, old in zip(self.model.named_parameters(), ref.parameters(), start,
                                     strict=True):
            with self.subTest(name=name):
                self.assertEqual(p.device.type, "cuda")
                self.assertTrue(p.requires_grad)
                self.assertIsNone(p.grad)
                self.assertLess((p - q).abs().max().item(), 1e-5)
        # The comparison is meaningful only if the parameters moved.
        self.assertGreater(max((p - old).abs().max().item()
                               for p, old in zip(self.model.parameters(), start)), 1e-4)
        self.assertIs(self.model.transformer.wte.weight, self.model.lm_head.weight)

    def test_direct_matches_sgd(self):
        self.check_updates("direct")

    def test_in_backward_matches_sgd(self):
        self.check_updates("in-backward")

    def check_loss(self, tokens, method):
        ref = copy.deepcopy(self.model)
        expected, rows, positions = causal_loss_stats(ref, tokens, "baseline")
        self.assertEqual((rows, positions), (len(tokens), tokens[:, 1:].numel()))
        loss, rows, positions = causal_loss_stats(self.model, tokens, method)
        self.assertEqual(loss.device.type, "cuda")
        self.assertLess(abs(loss.item() - expected.item()), 1e-5)
        expected.backward()
        loss.backward()
        for (name, p), q in zip(self.model.named_parameters(), ref.parameters(), strict=True):
            with self.subTest(name=name):
                self.assertLess((p.grad - q.grad).abs().max().item(), 1e-5)
        return rows, positions

    def test_prefix_matches_baseline(self):
        tokens = torch.randint(257, (4, 17))
        tokens[:, :8] = tokens[0, :8].clone()
        # Force the rows to branch immediately after the shared half.
        tokens[:, 8] = torch.arange(4)
        rows, positions = self.check_loss(tokens, "prefix")
        # Eight shared nodes plus eight separate nodes in each of four rows.
        self.assertEqual((rows, positions), (4, 40))
        self.assertLess(positions, tokens[:, 1:].numel())

    def test_grouped_matches_baseline(self):
        tokens = torch.randint(257, (2, 17)).repeat(3, 1)
        # Repeated inputs keep their own final targets.
        tokens[:, -1] = torch.arange(6)
        self.assertEqual(self.check_loss(tokens, "grouped"), (2, 32))


if __name__ == "__main__":
    unittest.main()
