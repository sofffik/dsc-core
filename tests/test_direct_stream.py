"""direct-stream must give exactly the plain SGD update, also with checkpointing, dropout and a chunked loss."""
import copy
import unittest

import torch

try:
    from transformers import GPT2Config, GPT2LMHeadModel
except ImportError:  # pragma: no cover
    GPT2LMHeadModel = None

from dsc_core.sgd import sgd_step


def plain_loss(model, tokens):
    logits = model(tokens).logits[:, :-1]
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())


def chunked_loss(model, tokens, chunk=8):
    from torch.utils.checkpoint import checkpoint
    h = model.transformer(tokens).last_hidden_state[:, :-1]
    targets = tokens[:, 1:]

    def head(hh, tt):
        return torch.nn.functional.cross_entropy(model.lm_head(hh).flatten(0, 1), tt.flatten(), reduction="sum")
    total = sum(checkpoint(head, h[:, s:s + chunk], targets[:, s:s + chunk], use_reentrant=False)
                for s in range(0, h.shape[1], chunk))
    return total / targets.numel()


@unittest.skipIf(GPT2LMHeadModel is None, "transformers not installed")
class DirectStreamTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        cfg = GPT2Config(vocab_size=101, n_positions=64, n_embd=32, n_layer=2, n_head=4)
        cfg._attn_implementation = "sdpa"
        self.base = GPT2LMHeadModel(cfg).double()
        self.tokens = [torch.randint(0, 101, (3, 40)) for _ in range(3)]

    def compare(self, train, checkpointing, loss_fn):
        a, b = copy.deepcopy(self.base), copy.deepcopy(self.base)
        for m in (a, b):
            m.train(train)
            if checkpointing:
                m.gradient_checkpointing_enable(dict(use_reentrant=False))
                m.train()
        opt = torch.optim.SGD(a.parameters(), lr=0.05)
        for i, t in enumerate(self.tokens):
            torch.manual_seed(100 + i)
            loss_fn(a, t).backward()
            opt.step()
            opt.zero_grad()
        with sgd_step(b, 0.05, "direct-stream") as step:
            for i, t in enumerate(self.tokens):
                torch.manual_seed(100 + i)
                step(loss_fn(b, t))
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=1e-12)
        moved = max((p - q).abs().max().item() for p, q in zip(a.parameters(), self.base.parameters()))
        self.assertGreater(moved, 1e-3)
        self.assertTrue(all(p.requires_grad for p in b.parameters()))

    def test_eval(self):
        self.compare(False, False, plain_loss)

    def test_chunked_loss_calls_the_head_several_times(self):
        self.compare(False, False, chunked_loss)

    def test_dropout(self):
        self.compare(True, False, plain_loss)

    def test_checkpointing(self):
        self.compare(True, True, plain_loss)

    def test_checkpointing_and_chunked_loss(self):
        self.compare(True, True, chunked_loss)

    def test_refuses_autocast(self):
        model = copy.deepcopy(self.base).float()
        with sgd_step(model, 0.05, "direct-stream") as step, torch.autocast("cpu", dtype=torch.bfloat16):
            with self.assertRaises(ValueError):
                step(plain_loss(model, self.tokens[0]))


if __name__ == "__main__":
    unittest.main()
