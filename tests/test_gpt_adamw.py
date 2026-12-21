"""Check the optimizer lifecycle against PyTorch with no model download."""
import copy
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from dsc_core.causal import causal_loss
    from dsc_core.sgd import resolve_weight_decay, training_step


@unittest.skipUnless(torch is not None, "install the torch extra")
class AdamWTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(813)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def assert_same_parameters(self, model, reference):
        for p, q in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=0, rtol=0)
            self.assertIsNone(p.grad)

    def test_multiple_steps_preserve_moments_and_skip_frozen_bias(self):
        for decay in (None, 0.0, 0.2):
            with self.subTest(decay=decay):
                model = torch.nn.Linear(3, 2).double()
                model.bias.requires_grad_(False)
                reference = copy.deepcopy(model)
                options = {} if decay is None else {"weight_decay": decay}
                opt = torch.optim.AdamW(reference.parameters(), lr=0.003, foreach=False, **options)
                model.weight.grad = torch.ones_like(model.weight)
                with training_step(model, 0.003, optimizer="adamw", weight_decay=decay) as step:
                    self.assertIsNone(model.weight.grad)
                    for _ in range(6):
                        x = torch.randn(4, 3, dtype=torch.float64)
                        step(model(x).square().mean())
                        reference(x).square().mean().backward()
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        self.assert_same_parameters(model, reference)

    def test_gpt2_tied_weights_with_repeated_inputs(self):
        try:
            from transformers import GPT2Config, GPT2LMHeadModel
        except ModuleNotFoundError as exc:
            if exc.name != "transformers":
                raise
            self.skipTest("install the gpt2 extra")
        cfg = GPT2Config(vocab_size=32, n_positions=8, n_layer=1, n_head=2, n_embd=16)
        model = GPT2LMHeadModel(cfg).eval()
        reference = copy.deepcopy(model)
        opt = torch.optim.AdamW(reference.parameters(), lr=0.001, foreach=False)
        batches = [torch.tensor([[1, 1, 3, 7], [1, 1, 3, 2]]),
                   torch.tensor([[3, 4, 5], [6, 7, 8]]), torch.tensor([[2, 1]])]
        with training_step(model, 0.001, optimizer="adamw") as step:
            for batch, count in zip(batches, (1, 2, 1), strict=True):
                loss, rows = causal_loss(model, batch)
                self.assertEqual(rows, count)
                step(loss)
                causal_loss(reference, batch)[0].backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                self.assert_same_parameters(model, reference)
                self.assertIs(model.lm_head.weight, model.transformer.wte.weight)

    def test_cleanup_after_interruption(self):
        model = torch.nn.Linear(3, 2)
        x = torch.randn(4, 3)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with training_step(model, 0.001, optimizer="adamw") as step:
                step(model(x).sum())
                model(x).sum().backward()
                raise RuntimeError("interrupted")
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_invalid_options_fail_before_updating(self):
        model = torch.nn.Linear(3, 2)
        reference = copy.deepcopy(model)
        self.assertEqual(resolve_weight_decay("sgd"), 0.0)
        self.assertEqual(resolve_weight_decay("adamw"), 0.01)
        for optimizer, update, lr, decay in (
                ("adamw", "direct", 0.1, None), ("adamw", "in-backward", 0.1, None),
                ("adamw", "standard", 0.0, None), ("adamw", "standard", float("nan"), None),
                ("adamw", "standard", 0.1, -0.1), ("adamw", "standard", 0.1, float("inf")),
                ("sgd", "standard", 0.1, 0.01), ("unknown", "standard", 0.1, None)):
            with self.subTest(optimizer=optimizer, update=update, lr=lr, decay=decay):
                with self.assertRaises(ValueError):
                    with training_step(model, lr, update, optimizer, decay):
                        self.fail("accepted invalid settings")
        model.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "trainable"):
            with training_step(model, 0.001, optimizer="adamw"):
                self.fail("accepted an entirely frozen model")
        self.assert_same_parameters(model, reference)
