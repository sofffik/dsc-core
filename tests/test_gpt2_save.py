"""Exercise local GPT-2 training and checkpoint reuse with no Hub access."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import math
import os
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast
    from tokenizers import ByteLevelBPETokenizer
except ModuleNotFoundError as exc:
    if exc.name not in ("torch", "transformers", "tokenizers"):
        raise
    torch = None
else:
    from dsc_core.causal import causal_loss
    from dsc_core.tune_gpt2 import chunk_batches, fine_tune, main, train_files


@unittest.skipUnless(torch is not None, "install the gpt2 extra")
class GPT2SaveTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(81)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.start = self.root / "initial"
        self.start.mkdir()
        text = "alpha beta gamma\ncafé alpha beta"
        self.files = []
        for i, ending in enumerate((".", ".", "!")):
            path = self.root / f"sample {i}.txt"
            path.write_text(text + ending, encoding="utf-8")
            self.files.append(path)

        backend = ByteLevelBPETokenizer()
        backend.train_from_iterator([text, "alpha beta gamma"], vocab_size=272,
                                    special_tokens=["<|endoftext|>"], show_progress=False)
        backend.save(str(self.start / "tokenizer.json"))
        self.ids = [backend.encode(path.read_text(encoding="utf-8")).ids for path in self.files]
        eos = backend.token_to_id("<|endoftext|>")
        config = GPT2Config(vocab_size=backend.get_vocab_size(), n_positions=16, n_embd=16,
                            n_head=2, n_layer=1, bos_token_id=eos, eos_token_id=eos)
        model = GPT2LMHeadModel(config)
        self.initial = model.transformer.wte.weight.detach().clone()
        model.save_pretrained(self.start, safe_serialization=True)

    def load(self, folder):
        self.assertTrue((folder / "model.safetensors").is_file())
        self.assertTrue((folder / "tokenizer.json").is_file())
        tokenizer = GPT2TokenizerFast.from_pretrained(str(folder), local_files_only=True)
        actual = [tokenizer.encode(p.read_text(encoding="utf-8"), add_special_tokens=False)
                  for p in self.files]
        self.assertEqual(actual, self.ids)
        return GPT2LMHeadModel.from_pretrained(str(folder), local_files_only=True,
                                              use_safetensors=True, attn_implementation="sdpa")

    def test_prefix_cli_saves_all_targets_and_matches_the_local_preview(self):
        files = []
        for i in range(3):
            path = self.root / f"branch{i}.txt"
            path.write_text(f"123456{i}89", encoding="utf-8")
            files.append(str(path))
        args = [*files, "--method", "prefix", "--batch-size", "3", "--length", "8",
                "--model-dir", str(self.start)]

        def run(*options):
            stream = StringIO()
            with redirect_stdout(stream):
                main([*args, *options])
            return json.loads(stream.getvalue())

        plan = run("--plan-only")
        out = self.root / "branches"
        fit = run("--update", "direct", "--output", str(out))
        self.assertEqual((fit["targets"], fit["encoded_positions"]), (24, 12))
        self.assertEqual(plan["ordered_positions"], fit["encoded_positions"])
        self.assertEqual(fit["positions_avoided"], 0.5)
        self.assertEqual(plan["adaptive_ordered_positions"], 24)
        self.assertEqual(plan["adaptive_auto_positions"], 24)
        self.load(out)
        # Since the CUDA port, a prefix preview no longer depends on the device.
        self.assertEqual(run("--plan-only", "--device", "cuda"), plan)

    def test_preview_with_only_tokenizer_and_then_auto_training(self):
        tokenizer_dir = self.root / "tokenizer"
        tokenizer_dir.mkdir()
        name = "tokenizer.json"
        (tokenizer_dir / name).write_bytes((self.start / name).read_bytes())
        args = [*map(str, self.files), "--batch-size", "2", "--length", "4",
                "--lookahead", "4", "--max-steps", "5", "--model-dir"]
        output = StringIO()
        with redirect_stdout(output):
            main([*args, str(tokenizer_dir), "--plan-only"])
        stats = json.loads(output.getvalue())
        self.assertTrue(stats["plan_only"])
        self.assertEqual(list(tokenizer_dir.iterdir()), [tokenizer_dir / name])
        self.assertNotIn("output", stats)
        folder = self.root / "reordered"
        output = StringIO()
        with redirect_stdout(output):
            main([*args, str(self.start), "--batching", "auto",
                  "--update", "in-backward", "-o", str(folder)])
        actual = json.loads(output.getvalue())
        self.assertEqual(actual["batching"], "auto")
        self.assertFalse(actual["private_weights"])
        self.assertEqual(actual["optimizer"], "sgd")
        self.assertEqual(actual["weight_decay"], 0.0)
        self.assertEqual(actual["update"], "in-backward")
        self.assertAlmostEqual(actual["tokens_per_s"], actual["targets"] / actual["train_s"])
        self.assertIsNone(actual["peak_cuda_bytes"])
        if sys.platform.startswith("linux"):
            self.assertGreater(actual["peak_rss_bytes"], 0)
        self.assertEqual(actual["lookahead"], 4)
        self.assertEqual(stats["auto_encoded"], actual["encoded"])
        for key in ("steps", "targets", "rows"):
            self.assertEqual(actual[key], stats[key])
        self.load(folder)

    def test_direct_cli_saved_weights_match_standard_sgd(self):
        output = StringIO()
        folder = self.root / "direct"
        with redirect_stdout(output):
            main([*map(str, self.files), "--model-dir", str(self.start), "--batch-size", "3",
                  "--length", "4", "--lr", "0.005", "--update", "direct", "--private-weights",
                  "-o", str(folder)])
        actual = json.loads(output.getvalue())
        self.assertEqual(actual["update"], "direct")
        self.assertTrue(actual["private_weights"])
        reference = self.load(self.start)
        result = fine_tune(reference, self.ids, batch_size=3, length=4, lr=0.005)
        self.assertEqual(actual["targets"], result["targets"])
        restored = self.load(folder)
        self.assertIs(restored.lm_head.weight, restored.transformer.wte.weight)
        for p, q in zip(restored.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=1e-5, rtol=0)

    def test_auto_adamw_cli_matches_native_optimizer_across_epochs(self):
        output = StringIO()
        folder = self.root / "adamw"
        with redirect_stdout(output):
            main([*map(str, self.files), "--model-dir", str(self.start), "--batch-size", "3",
                  "--length", "4", "--epochs", "2", "--lr", "0.001", "--update", "auto",
                  "--optimizer", "adamw", "--weight-decay", "0.02", "-o", str(folder)])
        actual = json.loads(output.getvalue())
        self.assertEqual(actual["optimizer"], "adamw")
        self.assertEqual(actual["weight_decay"], 0.02)
        self.assertEqual(actual["requested_update"], "auto")
        self.assertEqual(actual["update"], "standard")
        self.assertEqual(actual["update_reason"], "adamw")

        reference = self.load(self.start).eval()
        opt = torch.optim.AdamW(reference.parameters(), lr=0.001, weight_decay=0.02, foreach=False)
        steps = targets = 0
        for _ in range(2):
            for batch in chunk_batches(self.ids, batch_size=3, length=4):
                opt.zero_grad(set_to_none=True)
                causal_loss(reference, batch)[0].backward()
                opt.step()
                steps += 1
                targets += len(batch) * (batch.shape[1] - 1)
        self.assertEqual(actual["steps"], steps)
        self.assertEqual(actual["targets"], targets)
        restored = self.load(folder)
        self.assertIs(restored.lm_head.weight, restored.transformer.wte.weight)
        for p, q in zip(restored.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=1e-7, rtol=0)

    def test_cli_rejects_incompatible_optimizer_options_without_saving(self):
        folder = self.root / "invalid"
        for options in (["--optimizer", "adamw", "--update", "direct"],
                        ["--optimizer", "adamw", "--update", "in-backward"],
                        ["--optimizer", "sgd", "--weight-decay", "0.02"]):
            with self.subTest(options=options), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main([*map(str, self.files), "--model-dir", str(self.start), *options,
                          "-o", str(folder)])
                self.assertEqual(error.exception.code, 2)
                self.assertFalse(folder.exists())

    def test_private_weights_need_cpu_training(self):
        for preview, device in ((True, "cpu"), (False, "cuda")):
            with self.assertRaisesRegex(ValueError, "private-weights"):
                train_files(SimpleNamespace(plan_only=preview, private_weights=True, device=device,
                                           output=None if preview else self.root / "new"))

    def test_preview_checks_position_limit_before_any_download(self):
        with patch("dsc_core.tune_gpt2.checkpoint") as download:
            for length, fetch in ((17, False), (1025, True)):
                with self.assertRaisesRegex(ValueError, "position limit"):
                    train_files(SimpleNamespace(plan_only=True, output=None, threads=1,
                                               batch_size=2, epochs=1, max_steps=None,
                                               length=length, model_dir=self.start,
                                               download=fetch))
            download.assert_not_called()

    @patch.dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    @patch("dsc_core.tune_gpt2.checkpoint", side_effect=AssertionError("unexpected download"))
    def test_save_reload_refuse_overwrite_and_continue(self, _download):
        args = SimpleNamespace(files=self.files, model_dir=self.start, output=self.root / "first",
                               method="adaptive", device="cpu", threads=1, download=False,
                               batch_size=3, length=4, epochs=1, lr=0.01, max_steps=None)
        first = train_files(args)
        trained = self.load(args.output)
        self.assertFalse(torch.equal(self.initial, trained.transformer.wte.weight))
        self.assertLess(first["encoded"], first["rows"])
        self.assertGreater(first["rows_avoided"], 0)
        saved = (args.output / "model.safetensors").read_bytes()
        with self.assertRaises(FileExistsError):
            train_files(args)
        self.assertEqual((args.output / "model.safetensors").read_bytes(), saved)

        # A second run must resume from the newly saved weights. Compare it
        # with an in-memory update starting from that exact checkpoint.
        args.model_dir = args.output
        args.output = self.root / "second"
        args.method = "baseline"
        second = train_files(args)
        continued = self.load(args.output)
        self.assertFalse(torch.equal(trained.transformer.wte.weight, continued.transformer.wte.weight))
        fine_tune(trained, self.ids, batch_size=args.batch_size, length=args.length,
                  lr=args.lr, method="baseline")
        for actual, expected in zip(continued.parameters(), trained.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)
        self.assertEqual(second["encoded"], second["rows"])
        self.assertEqual(second["rows_avoided"], 0)
        self.assertEqual(first["steps"], second["steps"])
        for result, method, folder in ((first, "adaptive", "first"), (second, "baseline", "second")):
            self.assertEqual(result["method"], method)
            self.assertEqual(result["output"], str(self.root / folder))
            self.assertEqual(result["device"], "cpu")
            self.assertEqual(result["update"], "standard")
            self.assertEqual(result["files"], len(self.files))
            self.assertEqual(result["targets"], sum(len(ids) - 1 for ids in self.ids))
            self.assertEqual(result["rows"], sum(math.ceil((len(ids) - 1) / args.length)
                                                 for ids in self.ids))
            self.assertTrue(math.isfinite(result["mean_nll"]))
