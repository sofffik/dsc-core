"""A shared prompt run once must give the log-probabilities and gradients of K separate sequences."""
import copy
import unittest

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

try:
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
except ImportError:  # pragma: no cover
    LlamaForCausalLM = None

from dsc_core.shared_prefix import batch_logprobs, group_logprobs, separate_logprobs


def llama(tied=False):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                      tie_word_embeddings=tied)
    cfg._attn_implementation = "sdpa"
    return LlamaForCausalLM(cfg).double().eval()


def qwen():
    torch.manual_seed(1)
    cfg = Qwen2Config(vocab_size=89, hidden_size=48, intermediate_size=96, num_hidden_layers=3,
                      num_attention_heads=6, num_key_value_heads=2, max_position_embeddings=128,
                      tie_word_embeddings=True)
    cfg._attn_implementation = "sdpa"
    return Qwen2ForCausalLM(cfg).double().eval()


def grpo_loss(logprobs, advantages, mask):
    return -(advantages[:, None] * logprobs * mask).sum() / mask.sum()


@unittest.skipIf(LlamaForCausalLM is None, "transformers not installed")
class SharedPrefixTest(unittest.TestCase):
    # HF's RMSNorm computes in float32 even for float64 models, which rounds every gradient passing through it
    # (eager and SDPA attention then differ by ~1e-7 without any sharing). For an exactness test the norms are
    # patched to stay in the input dtype; attention uses the math kernel.
    def setUp(self):
        from transformers.models.llama.modeling_llama import LlamaRMSNorm
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

        def forward(norm, x):
            return norm.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon))
        self._saved = [(c, c.forward) for c in (LlamaRMSNorm, Qwen2RMSNorm)]
        for c, _ in self._saved:
            c.forward = forward
        self._kernel = sdpa_kernel(SDPBackend.MATH)
        self._kernel.__enter__()

    def tearDown(self):
        self._kernel.__exit__(None, None, None)
        for c, f in self._saved:
            c.forward = f

    def check(self, model, P=13, K=5, C=9, ckpt=False, budget=1 << 25):
        g = torch.Generator().manual_seed(3)
        V = model.config.vocab_size
        prompt, comps = torch.randint(0, V, (P,), generator=g), torch.randint(0, V, (K, C), generator=g)
        adv = torch.randn(K, generator=g, dtype=torch.float64)
        mask = (torch.rand(K, C, generator=g) > 0.2).double()
        a, b = copy.deepcopy(model), copy.deepcopy(model)
        if ckpt:
            b.gradient_checkpointing_enable(dict(use_reentrant=False))
            b.train()
        ref = separate_logprobs(a, prompt, comps)
        got = group_logprobs(b, prompt, comps, logits_budget=budget)
        torch.testing.assert_close(got, ref, rtol=0, atol=1e-12)
        grpo_loss(ref, adv, mask).backward()
        grpo_loss(got, adv, mask).backward()
        for (n, p), q in zip(a.named_parameters(), b.parameters()):
            torch.testing.assert_close(q.grad, p.grad, rtol=0, atol=1e-12, msg=lambda m: n + " " + m)
        # ordinary calls after the switch: same outputs as the untouched model, padding mask included
        x = torch.randint(0, V, (2, 10), generator=g)
        pad = torch.ones(2, 10, dtype=torch.long)
        pad[1, :3] = 0
        b.eval()
        torch.testing.assert_close(b(x, attention_mask=pad).logits, a(x, attention_mask=pad).logits,
                                   rtol=0, atol=1e-12)

    def test_llama_gqa(self):
        self.check(llama())

    def test_qwen_tied_checkpointed_small_logit_chunks(self):
        self.check(qwen(), ckpt=True, budget=89 * 5 * 2)

    def test_single_token_completions(self):
        self.check(llama(), C=1)

    def test_one_completion_one_prompt_token(self):
        self.check(llama(tied=True), P=1, K=1, C=6)

    def test_several_prompts_in_one_pass(self):
        model = qwen()
        g = torch.Generator().manual_seed(5)
        V = model.config.vocab_size
        groups = [(torch.randint(0, V, (P,), generator=g), torch.randint(0, V, (K, C), generator=g))
                  for P, K, C in ((7, 3, 5), (1, 2, 1), (12, 4, 8))]
        adv = [torch.randn(K, generator=g, dtype=torch.float64) for _, (K, _) in
               ((p, c.shape) for p, c in groups)]
        a, b = copy.deepcopy(model), copy.deepcopy(model)
        b.gradient_checkpointing_enable(dict(use_reentrant=False))
        b.train()
        ref = [separate_logprobs(a, p, c) for p, c in groups]
        got = batch_logprobs(b, groups, logits_budget=97 * 3)
        for x, y in zip(got, ref):
            torch.testing.assert_close(x, y, rtol=0, atol=1e-12)
        sum(-(w[:, None] * x).mean() for w, x in zip(adv, ref)).backward()
        sum(-(w[:, None] * x).mean() for w, x in zip(adv, got)).backward()
        for (n, p), q in zip(a.named_parameters(), b.parameters()):
            torch.testing.assert_close(q.grad, p.grad, rtol=0, atol=1e-12, msg=lambda m: n + " " + m)

    def test_direct_stream_step_equals_separate_sgd(self):
        from dsc_core.sgd import sgd_step
        model = qwen()
        g = torch.Generator().manual_seed(4)
        a, b = copy.deepcopy(model), copy.deepcopy(model)
        opt = torch.optim.SGD(a.parameters(), lr=0.05)
        data = [(torch.randint(0, 89, (11,), generator=g), torch.randint(0, 89, (4, 7), generator=g),
                 torch.randn(4, generator=g, dtype=torch.float64)) for _ in range(3)]
        for prompt, comps, adv in data:
            grpo_loss(separate_logprobs(a, prompt, comps), adv, torch.ones(4, 7)).backward()
            opt.step()
            opt.zero_grad()
        with sgd_step(b, 0.05, "direct-stream") as step:
            for prompt, comps, adv in data:
                step(grpo_loss(group_logprobs(b, prompt, comps), adv, torch.ones(4, 7)))
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(q, p, rtol=0, atol=1e-12)

    def test_prefix_tree_loss_any_model(self):
        from dsc_core.causal import causal_loss_stats
        for model in (llama(), qwen()):
            V = model.config.vocab_size
            g = torch.Generator().manual_seed(5)
            stem = torch.randint(0, V, (12,), generator=g)
            rows = torch.stack([torch.cat([stem[:12 - k % 3 * 4], torch.randint(0, V, (k % 3 * 4 + 6,),
                                                                              generator=g)]) for k in range(6)])
            a, b = copy.deepcopy(model), copy.deepcopy(model)
            logits = a(rows[:, :-1]).logits
            ref = torch.nn.functional.cross_entropy(logits.flatten(0, 1), rows[:, 1:].flatten())
            got, encoded, positions = causal_loss_stats(b, rows, "prefix")
            self.assertLess(positions, rows[:, :-1].numel())
            torch.testing.assert_close(got, ref, rtol=0, atol=1e-12)
            ref.backward()
            got.backward()
            for p, q in zip(a.parameters(), b.parameters()):
                torch.testing.assert_close(q.grad, p.grad, rtol=0, atol=1e-12)

    def test_tree_of_rows_of_different_lengths(self):
        # A conversation tree: threads share beginnings and end at different lengths, one is a prefix of another.
        from dsc_core.prefix import tree_of
        from dsc_core.shared_prefix import tree_loss
        for model in (llama(), qwen()):
            V = model.config.vocab_size
            g = torch.Generator().manual_seed(7)
            stem = torch.randint(0, V, (9,), generator=g).tolist()
            mid = torch.randint(0, V, (5,), generator=g).tolist()
            rows = [stem + mid + torch.randint(0, V, (4,), generator=g).tolist(), stem + mid,
                    stem + torch.randint(0, V, (11,), generator=g).tolist(), stem[:6], stem + mid + mid]
            a, b = copy.deepcopy(model), copy.deepcopy(model)
            ref = sum(torch.nn.functional.cross_entropy(a(torch.tensor([r[:-1]])).logits[0], torch.tensor(r[1:]),
                                                        reduction="sum") for r in rows)
            ref = ref / sum(len(r) - 1 for r in rows)
            tree = tree_of([r[:-1] for r in rows])
            longest = max(len(r) for r in rows) - 1
            targets = torch.tensor([r[1:] + [-100] * (longest - len(r) + 1) for r in rows])
            got = tree_loss(b, tree, targets, logits_budget=V * len(rows) * 3)
            self.assertLess(len(tree.ids), sum(len(r) - 1 for r in rows))
            torch.testing.assert_close(got, ref, rtol=0, atol=1e-12)
            ref.backward()
            got.backward()
            for p, q in zip(a.parameters(), b.parameters()):
                torch.testing.assert_close(q.grad, p.grad, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
