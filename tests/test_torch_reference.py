"""Compare standard PyTorch encoder layers with the local byte Transformer."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    # The standalone notebook places this test directly beside benchmarks/.
    here = Path(__file__).resolve().parent
    root = here.parent if here.name == "tests" else here
    with patch.object(sys, "path", [str(root / "benchmarks"), str(root), *sys.path]):
        from torch_reference import ByteReference
        from dsc_core.torch_backend import ByteTransformer


@unittest.skipUnless(torch is not None, "install the torch extra")
class TorchReferenceTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(41)

    def test_default_parameter_count(self):
        reference = ByteReference()
        self.assertEqual(sum(p.numel() for p in reference.parameters()), 1_434_304)

    def test_full_logits_and_gradients(self):
        x = torch.randint(256, (7, 16))
        x[1] = x[0]
        labels = torch.arange(len(x))
        for depth in (1, 3):
            with self.subTest(layers=depth):
                model = ByteTransformer(24, 3, depth).double()
                reference = ByteReference(*model.config).double().copy_from_dsc(model)
                pairs = list(reference.parameter_pairs(model))
                self.assertEqual({id(r) for r, _ in pairs}, {id(p) for p in reference.parameters()})
                self.assertEqual({id(p) for _, p in pairs}, {id(p) for p in model.parameters()})
                self.assertEqual(sum(p.numel() for p in reference.parameters()),
                                 sum(p.numel() for p in model.parameters()))
                expected, actual = reference(x), model(x)
                torch.testing.assert_close(actual, expected, rtol=0, atol=1e-11)
                for logits in (expected, actual):
                    torch.nn.functional.cross_entropy(logits, labels).backward()
                for ref, dsc in pairs:
                    self.assertNotEqual(ref.data_ptr(), dsc.data_ptr())
                    self.assertIsNotNone(ref.grad)
                    self.assertIsNotNone(dsc.grad)
                    torch.testing.assert_close(dsc.grad, ref.grad, rtol=0, atol=1e-11)

    def test_rejects_mismatched_head_counts(self):
        reference = ByteReference(24, 3, 1)
        with self.assertRaises(ValueError):
            reference.copy_from_dsc(ByteTransformer(24, 4, 1))

    def test_final_query_matches_full_encoder_and_gradients(self):
        x = torch.randint(256, (7, 16))
        labels = torch.arange(len(x))
        for depth in (1, 3):
            with self.subTest(layers=depth):
                reference = ByteReference(24, 3, depth).double()
                params = tuple(reference.parameters())
                full = reference(x)
                final = reference(x, last_only=True)
                torch.testing.assert_close(final, full, atol=1e-11, rtol=0)
                grads = [torch.autograd.grad(torch.nn.functional.cross_entropy(logits, labels), params)
                         for logits in (full, final)]
                for expected, actual in zip(*grads, strict=True):
                    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=0)
