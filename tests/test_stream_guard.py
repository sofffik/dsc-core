"""SGD(max_change=...) in direct-stream: each piece of the update is the plain SGD step scaled by
min(1, max_change * max(RMS(w), 1e-3) / RMS(lr * g)), exactly (fp64)."""
import copy
import math
import unittest

import torch

from dsc_core.stream import SGD, _sq_product, stream_step

try:
    from transformers import LlamaConfig, LlamaForCausalLM
except ImportError:  # pragma: no cover
    LlamaForCausalLM = None


def plain_loss(model, tokens):
    logits = model(tokens).logits[:, :-1]
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())


def chunked_loss(model, tokens, chunk=7):
    h = model.model(tokens).last_hidden_state[:, :-1]
    t = tokens[:, 1:]
    total = sum(torch.nn.functional.cross_entropy(model.lm_head(h[:, s:s + chunk]).flatten(0, 1),
                                                  t[:, s:s + chunk].flatten(), reduction="sum")
                for s in range(0, h.shape[1], chunk))
    return total / t.numel()


def reference_step(model, loss, lr, cap, row_params=(), ids=None):
    """Autograd gradient, then the guarded step per parameter (an untied embedding: the rows of the input ids,
    also those whose gradient happens to be zero)."""
    loss.backward()
    clipped = 0
    with torch.no_grad():
        for p in model.parameters():
            g = p.grad
            if any(p is q for q in row_params):
                rows = torch.zeros(p.shape[0], dtype=torch.bool)
                rows[ids.unique()] = True
                w, gg = p[rows], g[rows]
            else:
                rows, w, gg = None, p, g
            limit = cap * max(w.pow(2).mean().sqrt().item(), 1e-3)
            size = lr * gg.pow(2).mean().sqrt().item()
            s = 1.0 if size <= limit else limit / size
            clipped += s < 1.0
            if rows is None:
                p.sub_(g, alpha=lr * s)
            else:
                p[rows] = p[rows] - lr * s * g[rows]
            p.grad = None
    return clipped


@unittest.skipIf(LlamaForCausalLM is None, "transformers not installed")
class StreamGuardTest(unittest.TestCase):
    def make(self):
        torch.manual_seed(0)
        cfg = LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                          tie_word_embeddings=False)
        cfg._attn_implementation = "sdpa"
        return LlamaForCausalLM(cfg).double()

    def run_pair(self, loss_fn, lr, cap):
        base = self.make()
        a, b = copy.deepcopy(base), copy.deepcopy(base)
        batches = [torch.randint(0, 97, (2, 24), generator=torch.Generator().manual_seed(i)) for i in range(3)]
        clipped = sum(reference_step(a, loss_fn(a, t), lr, cap, [a.model.embed_tokens.weight], t) for t in batches)
        rule = SGD(max_change=cap)
        with stream_step(b, lr, rule) as step:
            for t in batches:
                step(loss_fn(b, t))
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=1e-12)
        self.assertEqual(rule.clipped, clipped)
        return rule, max((p - q).abs().max().item() for p, q in zip(base.parameters(), b.parameters()))

    def test_large_cap_is_plain_sgd(self):
        base = self.make()
        a, b = copy.deepcopy(base), copy.deepcopy(base)
        t = torch.randint(0, 97, (2, 24))
        plain_loss(a, t).backward()
        torch.optim.SGD(a.parameters(), lr=0.05).step()
        rule = SGD(max_change=1e9)
        with stream_step(b, 0.05, rule) as step:
            step(plain_loss(b, t))
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=1e-12)
        self.assertEqual(rule.clipped, 0)
        self.assertGreater(rule.pieces, 0)

    def test_small_cap_matches_reference(self):
        rule, moved = self.run_pair(plain_loss, 2.0, 1e-3)
        self.assertGreater(rule.clipped, 0)
        self.assertLess(rule.clipped, rule.pieces)  # some pieces stay unclipped
        self.assertGreater(moved, 1e-6)

    def test_head_called_several_times(self):
        rule, _ = self.run_pair(chunked_loss, 2.0, 1e-3)
        self.assertGreater(rule.clipped, 0)

    def test_bf16_respects_the_cap(self):
        model = self.make().to(torch.bfloat16)
        before = [p.detach().float().clone() for p in model.parameters()]
        with stream_step(model, 10.0, SGD(max_change=1e-2)) as step:
            step(plain_loss(model, torch.randint(0, 97, (2, 24))))
        for p, w in zip(model.parameters(), before):
            if p.dim() == 2 and p.shape[0] != 97:  # whole-matrix pieces (embedding rows are guarded per row set)
                change = (p.float() - w).pow(2).mean().sqrt().item()
                self.assertLess(change, 1e-2 * max(w.pow(2).mean().sqrt().item(), 1e-3) * 1.05 + 4e-3)

    def test_rejects_bad_cap(self):
        with self.assertRaises(ValueError):
            SGD(max_change=0)


class SquaredNormTest(unittest.TestCase):
    def test_gram_and_row_block_forms(self):
        g = torch.Generator().manual_seed(1)
        for a, n, b, block in ((64, 10, 80, 2048), (64, 10, 80, 3), (5, 40, 7, 2048), (300, 9, 200, 4)):
            left = torch.randn(a, n, dtype=torch.float64, generator=g)
            right = torch.randn(n, b, dtype=torch.float64, generator=g)
            want = (left @ right).square().sum().item()
            got = _sq_product(left, right, token_block=block).item()
            self.assertTrue(math.isclose(got, want, rel_tol=1e-12), (a, n, b, block, got, want))


if __name__ == "__main__":
    unittest.main()
