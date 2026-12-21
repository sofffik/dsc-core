"""Check the adapter against the unmodified GPT-2 training objective, offline."""
import unittest

try:
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
except ModuleNotFoundError as exc:
    if exc.name not in ("torch", "transformers"):
        raise
    torch = None
else:
    from dsc_core.causal import causal_loss


@unittest.skipUnless(torch is not None, "install the gpt2 extra")
class GPT2IntegrationTests(unittest.TestCase):
    def check_model(self, device):
        torch.manual_seed(81)
        cfg = GPT2Config(vocab_size=521, n_positions=16, n_layer=2, n_head=2, n_embd=32,
                         use_cache=False, attn_pdrop=0.1, resid_pdrop=0.1, embd_pdrop=0.1)
        net = GPT2LMHeadModel(cfg).to(device).eval()
        x = torch.randint(521, (8, 9), dtype=torch.long)
        x[4:, :-1] = x[:4, :-1]
        x[4:, -1] = (x[:4, -1] + 5) % 521
        batch = x.to(device)
        # Hugging Face shifts labels internally. The final token is an extra
        # input for that interface and has no supervised output of its own.
        original = net(input_ids=batch, labels=batch, use_cache=False).loss
        parameters = tuple(net.parameters())
        reference = torch.autograd.grad(original, parameters)
        for method, expected in (("baseline", 8), ("adaptive", 4)):
            actual, count = causal_loss(net, x, method)
            self.assertEqual(count, expected)
            torch.testing.assert_close(actual, original, atol=1e-5, rtol=1e-5)
            gradients = torch.autograd.grad(actual, parameters)
            for p, q in zip(reference, gradients, strict=True):
                torch.testing.assert_close(p, q, atol=2e-5, rtol=2e-5)

    def test_all_position_loss_and_every_gradient(self):
        self.check_model("cpu")

    def test_all_position_loss_and_every_gradient_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        self.check_model("cuda")
