"""Build the standalone Colab speed comparison from the checked-in source files."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = []


def cell(body, kind="code", hidden=False):
    record = dict(cell_type=kind, metadata={}, id=f"speed-{len(CELLS):02d}",
                  source=body.splitlines(keepends=True))
    if kind == "code":
        compile(body, record["id"], "exec")
        record.update(execution_count=None, outputs=[])
        if hidden:
            record["metadata"]["jupyter"] = {"source_hidden": True}
    CELLS.append(record)


def md(text):
    cell(text, "markdown")


def bundle(name, dest=None):
    raw = (ROOT / name).read_text(encoding="utf-8")
    if "'''" in raw:
        raise ValueError(f"Can't embed triple quotes in {name}")
    cell(f"# {name}\nsource = r'''{raw}'''\n"
         f"_ = (work / {dest or name!r}).write_text(source, encoding='utf-8')", hidden=True)


md("""# DSC Core 0.2.1 • Is the new path faster on your GPU?

Select a GPU runtime and run all cells. The default matches the earlier T4 history test with four public C revisions, 120 training steps, six seeds and three batch sizes. No tokens, project uploads or model downloads are needed. The notebook downloads five pinned files from sofffik/mlcodec and verifies their hashes. The files are read as bytes only.

Each trial compares four ways to train the same local Transformer with the same starting weights, targets and number of optimizer updates. Compare results within one dataset, sampler and batch size. The methods run in different orders to balance which method runs first. For a quick check set HISTORY_BATCHES to [256]. For the original short Python demo set RUN_ORIGINAL_DEMO to True, HISTORY_BATCHES to [], STEPS to 36 and REPEATS to 3.""")
cell('''import hashlib, json, subprocess, sys, tempfile, torch
from pathlib import Path
STEPS = 120
REPEATS = 6
HISTORY_BATCHES = [64, 256, 1024]
RUN_ORIGINAL_DEMO = False
if not torch.cuda.is_available():
    raise RuntimeError("Switch to a CUDA GPU runtime and run the notebook again.")
print(torch.__version__, torch.cuda.get_device_name(0))
work = Path(tempfile.mkdtemp(prefix="dsc-speed-"))
(work / "dsc_core").mkdir()
(work / "benchmarks").mkdir()''')
md("""## Bundled source

Expand a source cell to inspect it. Code is written to an isolated temporary directory. The original noncommercial terms and notices are included.""")
for file in ("LICENSE.md", "COMMERCIAL.md", "dsc_core/__init__.py", "dsc_core/training.py",
             "dsc_core/model.py", "dsc_core/finetune.py", "dsc_core/scoring.py", "dsc_core/weights.py",
             "dsc_core/packed.py", "dsc_core/torch_backend.py", "benchmarks/edits.py",
             "benchmarks/transformer.py", "benchmarks/speed.py"):
    bundle(file)
for file in ("test_transformer.py", "test_packed.py", "test_fast_transformer.py"):
    bundle("tests/" + file, file)
manifest = json.loads((ROOT / "benchmarks/history.json").read_text(encoding="utf-8"))
manifest["files"] = {name: manifest["files"][name][:count]
                     for name, count in (("src_c/fdl4.c", 4), ("src_c/fdli.c", 1))}
cell("manifest = " + json.dumps(manifest, indent=2) +
     '\n_ = (work / "benchmarks/history.json").write_text(json.dumps(manifest), encoding="utf-8")', hidden=True)
md("""## Check the model

The GPU checks cover a partial final chunk, index widths, fused AdamW and prediction reuse. The CPU tests also check logits and every parameter gradient in double precision.""")
cell('''checks = subprocess.run([sys.executable, "-m", "unittest", "discover", "-v"], cwd=work,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print(checks.stdout)
checks.check_returncode()''')
md("""## Time the four methods

- **baseline** runs the original model without grouping.
- **auto** runs the original model with automatic grouping.
- **fast** computes only the final output position in the last block, packs transfers across steps and uses fused AdamW on CUDA.
- **fast-auto** adds duplicate-aware training to fast.

The median paired ratio compares times for the same seed. Values above 1 favour the candidate. The timer includes preparation and transfers. CUDA is synchronized at the boundaries. Memory is peak PyTorch allocation during fitting, including the model. It does not measure all usage on the GPU. A validation difference above 0.001 nats per byte invalidates the comparison. The 512 validation targets check numerical agreement, not convergence.""")
cell('''from urllib.request import urlopen

def snapshots():
    for filename, entries in manifest["files"].items():
        folder = work / "snapshots" / filename
        folder.mkdir(parents=True, exist_ok=True)
        for i, (revision, digest) in enumerate(entries):
            path = folder / f"{i:02d}.bin"
            if not path.exists():
                url = f"https://raw.githubusercontent.com/sofffik/mlcodec/{revision}/{filename}"
                with urlopen(url, timeout=45) as response:
                    data = response.read()
            else:
                data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Snapshot mismatch for {filename} at {revision}")
            path.write_bytes(data)

output = work / "dsc-speed-results.json"
experiment = dict(protocol="DSC Core 0.2.1 / paired speed", steps=STEPS,
                  repeats=REPEATS, batches=HISTORY_BATCHES, gpu=torch.cuda.get_device_name(0),
                  torch=torch.__version__, runs=[], errors=[], manifest=manifest)
def save():
    output.write_text(json.dumps(experiment, indent=2, allow_nan=False), encoding="utf-8")

def run(label, size):
    print(f"\\n{label}, batch {size}, {STEPS} steps, {REPEATS} seeds", flush=True)
    args = [sys.executable, "benchmarks/speed.py", "--device", "cuda",
            "--steps", str(STEPS), "--repeats", str(REPEATS), "--batch-size", str(size)]
    if label == "history":
        args.extend(["--snapshots", "snapshots"])
    proc = subprocess.run(args, cwd=work, capture_output=True, text=True)
    if proc.returncode:
        print(proc.stderr[-2000:])
        raise RuntimeError(proc.stderr[-2000:] or f"Benchmark exited with {proc.returncode}")
    report = json.loads(proc.stdout)
    assert report["device"] == "cuda" and len(report["trials"]) == 2 * REPEATS
    experiment["runs"].append(report)
    save()
    for mode, stats in report["summary"].items():
        print(mode, "verified" if stats["verified"] else "FAILED quality check")
        for name, info in stats["methods"].items():
            if not info["verified"]:
                print(name, "invalid", info)
                continue
            print(f"  {name:10s} {info['median_s']:.4f} s, {info['peak_cuda_bytes']/2**20:.2f} MiB, "
                  f"avoided {info['rows_avoided']:.1%}, loss difference {info['max_loss_diff']:.2g}")
        for name, c in stats["comparisons"].items():
            if c["verified"]:
                print(f"  {name:24s} {c['median_paired_ratio']:.3f}x paired, "
                      f"{1-1/c['ratio']:.1%} time saved from medians, {c['wins']}/{c['pairs']} wins")
            else:
                print(f"  {name:24s} failed comparison, loss difference {c['max_loss_diff']}")

configurations = [("demo", 64)] if RUN_ORIGINAL_DEMO else []
if HISTORY_BATCHES:
    try:
        snapshots()
        configurations.extend(("history", size) for size in HISTORY_BATCHES)
    except Exception as exc:
        experiment["errors"].append(dict(stage="history download", reason=str(exc)))
        print("History data unavailable. No synthetic substitution.", exc)
for label, size in configurations:
    try:
        run(label, size)
    except Exception as exc:
        experiment["errors"].append(dict(stage=label, size=size, reason=str(exc)))
        print("Failed trial", label, size, exc)
    finally:
        save()
experiment["verified"] = bool(experiment["runs"]) and not experiment["errors"] and all(
    report["verified"] for report in experiment["runs"])
save()
print("All requested trials verified", experiment["verified"])''')
md("""## Save the evidence

The complete report includes every seed, timing, loss check, memory maximum and any failed trial. It is printed into the notebook and downloaded in Colab. Look at fast-auto versus auto to see the change since 0.2.0. Use fast-auto versus fast to measure grouping on the new path. The original experiment compared auto with baseline.""")
cell('''print(output.read_text(encoding="utf-8"))
try:
    from google.colab import files
except ImportError:
    print(output)
else:
    files.download(str(output))''')
notebook = dict(cells=CELLS, metadata={"accelerator":"GPU",
                "kernelspec":{"display_name":"Python 3","name":"python3","language":"python"},
                "language_info":{"name":"python"}}, nbformat=4, nbformat_minor=5)
(ROOT / "examples/DSC-Core-Speed.ipynb").write_text(
    json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
