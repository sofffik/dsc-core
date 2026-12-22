"""Build the Colab comparisons without running the benchmarks."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def cell(text, *, markdown=False, hidden=False):
    entry = dict(id=f"both-{len(cells):02d}", metadata={}, source=text.splitlines(keepends=True),
                 cell_type="markdown" if markdown else "code")
    if not markdown:
        compile(text, entry["id"], "exec")
        entry.update(execution_count=None, outputs=[])
        if hidden:
            entry["metadata"]["jupyter"] = {"source_hidden": True}
    cells.append(entry)


def bundle(path):
    source = (ROOT / path).read_text(encoding="utf-8")
    literal = repr(source) if "'''" in source else f"r'''{source}'''"
    cell(f"# {path}\nsource = {literal}\n"
         f"_ = (work / {path!r}).write_text(source, encoding='utf-8')", hidden=True)


cell("""# DSC Core • GPU comparisons and time to a validation target

Select a GPU runtime in Colab and run all cells. The first experiment compares eight training methods on a small byte Transformer. The second tests input reuse on all 124,439,808 trainable parameters of pretrained GPT-2. Each benchmark runs in a separate process so the GPU can release its allocations before the next experiment starts.

The final check records when GPT-2 first reaches a fixed validation target and checks a third file at that point. The notebook downloads six public C snapshots at pinned revisions, GPT-2 weights (about 523 MiB) and Python dependencies. It requires no access token or private data. All benchmark code and licence notices are included below. Files and extra packages stay in a temporary directory.

Compare methods within each workload. A paired speedup above 1 means adaptive training was faster. The validation checks measure numerical agreement after a short run. They cannot establish training time to convergence.""", markdown=True)
cell('''import hashlib, json, os, subprocess, sys, tempfile, torch, numpy
from pathlib import Path
from urllib.request import urlopen

if not torch.cuda.is_available():
    raise RuntimeError("Select a CUDA GPU runtime and run all cells again.")
work = Path(tempfile.mkdtemp(prefix="dsc-both-"))
for folder in ("benchmarks", "dsc_core", "tests"):
    (work / folder).mkdir()
print("GPU", torch.cuda.get_device_name(0), "• PyTorch", torch.__version__)''')

for path in ("LICENSE",):
    bundle(path)
for module in ("__init__", "finetune", "model", "scoring", "weights", "training", "packed",
               "torch_backend", "causal", "prefix", "batching", "sgd", "direct", "gpt_checkpoint", "tune_gpt2"):
    bundle(f"dsc_core/{module}.py")
for module in ("controls", "torch_reference", "edits", "transformer", "gpt_data", "gpt2",
               "gpt_target", "check_target"):
    bundle(f"benchmarks/{module}.py")
cell("(work / 'benchmarks/corpus/dsc_core').mkdir(parents=True, exist_ok=True)", hidden=True)
for module in ("model", "scoring", "training", "review", "torch_backend", "weights"):  # the frozen 0.9.0 text the benchmarks read
    bundle(f"benchmarks/corpus/dsc_core/{module}.py")
for module in ("test_gpt2_integration", "test_causal", "test_gpt_batching", "test_gpt_sgd",
               "test_gpt_direct", "test_gpt_prefix", "test_gpt_adamw", "test_tune_gpt2"):
    bundle(f"tests/{module}.py")
manifest = json.loads((ROOT / "benchmarks/history.json").read_text(encoding="utf-8"))
manifest["files"] = {name: manifest["files"][name][:count]
                     for name, count in (("src_c/fdl4.c", 4), ("src_c/fdli.c", 1), ("src_c/ggufq.c", 1))}
cell(f"manifest = {manifest!r}\n"
     '_ = (work / "benchmarks/history.json").write_text(json.dumps(manifest), encoding="utf-8")',
     hidden=True)

cell('''output = work / "dsc-both-results.json"
report = dict(protocol="DSC Core 0.9.0 / byte controls, GPT-2 and validation target",
              gpu=torch.cuda.get_device_name(0), torch=torch.__version__, manifest=manifest,
              controls=None, gpt2=None, target=None, errors=[])

def save():
    report["verified"] = not report["errors"] and bool(report["target"]) and (
        report["target"]["summary"]["verified"]) and all(
        report[key] is not None and report[key].get("verified") is True for key in ("controls", "gpt2"))
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

def record_error(stage, exc):
    report["errors"].append(dict(stage=stage, reason=str(exc)))
    save()
    print(stage, "failed", exc)

def command(args, env=None):
    proc = subprocess.run([sys.executable, *args], cwd=work, capture_output=True, text=True, env=env)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-2000:] or f"Process exited with {proc.returncode}")
    return proc.stdout

def run(key, args, env=None):
    result = json.loads(command([f"benchmarks/{key}.py", "--device", "cuda", *args], env))
    if result.get("device") != "cuda" or not result.get("workloads") or "verified" not in result:
        raise ValueError("Missing CUDA benchmark results")
    report[key] = result
    save()
    return result["workloads"]

def snapshots():
    for name, entries in manifest["files"].items():
        folder = work / "snapshots" / name
        folder.mkdir(parents=True, exist_ok=True)
        for i, (revision, digest) in enumerate(entries):
            url = f"https://raw.githubusercontent.com/sofffik/mlcodec/{revision}/{name}"
            with urlopen(url, timeout=45) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Snapshot mismatch for {name} at {revision}")
            (folder / f"{i:02d}.bin").write_bytes(data)

history_ready = False
try:
    snapshots()
    history_ready = True
    print("Six public snapshots verified.")
except Exception as exc:
    record_error("history download", exc)
    print("Skipping the history controls. GPT-2 can still run on the bundled Python sources.")''')

cell("""## 1. Byte Transformer controls

Each method trains for 36 steps per seed at batch size 256. Eight seeds balance execution order. The table shows median fitting time, maximum PyTorch memory allocated during fitting and paired adaptive speedups. Validation uses 512 targets. GPU memory outside the PyTorch allocator is excluded.""", markdown=True)
cell('''if history_ready:
    try:
        print("Running eight methods on three workloads…", flush=True)
        workloads = run("controls", ["--steps", "36", "--batch-size", "256",
                                     "--repeats", "8", "--snapshots", "snapshots"])
        for name, w in workloads.items():
            print(f"{name} • {w['avoided_fraction']:.1%} of encoder rows skipped")
            for method, s in w["summary"].items():
                peak = max(t["results"][method]["peak_cuda_bytes"] for t in w["trials"]) / 2**20
                note = "validation failed"
                if w["verified"] and s["verified"]:
                    note = "candidate" if method == "adaptive" else (
                        f"adaptive {s['median_paired_speedup_of_adaptive']:.3f}×, "
                        f"{s['adaptive_wins']}/{s['pairs']} wins")
                print(f"  {method:14s} {s['median_s']:.4f} s  {peak:.1f} MiB  {note}")
    except Exception as exc:
        record_error("controls", exc)''')

cell("""## 2. GPT-2

The benchmark uses four paired repeats of six steps, with eight 32-token contexts per batch. It tests varied Python code, deliberately similar revisions and, when available, four real C revisions. SGD updates all weights with dropout disabled. Every target is scored. Extra packages are installed into a separate directory used only by the GPT-2 process. Both experiments use the existing CUDA-enabled PyTorch installation.""", markdown=True)
cell('''gpt_ready = False
try:
    deps = Path(tempfile.mkdtemp(dir=work, prefix="gpt-packages-"))
    print("Preparing the GPT-2 environment…", flush=True)
    command(["-m", "pip", "install", "--quiet", "--no-cache-dir", "--target", str(deps),
             "transformers==4.57.6", "safetensors>=0.4.3", "numpy==" + numpy.__version__])
    paths = [str(deps), str(work), os.environ.get("PYTHONPATH")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in paths if p))
    print("Checking the all-token loss and gradients on a small GPT-2 configuration…", flush=True)
    command(["-m", "unittest", "discover", "-s", "tests", "-v"], env)
    gpt_ready = True
    args = ["--steps", "6", "--repeats", "4", "--batch-size", "8", "--length", "32",
            "--model-dir", "gpt2-local", "--download"]
    if history_ready:
        args.extend(["--snapshots", "snapshots"])
    print("Downloading the public model and training GPT-2…", flush=True)
    for name, w in run("gpt2", args, env).items():
        s = w["summary"]
        if not s["verified"]:
            print(name, "failed validation", s)
            continue
        print(f"{name} • baseline {s['baseline_s']:.3f} s, adaptive {s['adaptive_s']:.3f} s, "
              f"{s['median_paired_speedup']:.3f}× paired, {s['wins']}/{s['pairs']} wins, "
              f"{s['rows_avoided']:.1%} rows skipped, validation gap {s['max_validation_diff']:.3g}")
except Exception as exc:
    record_error("gpt2", exc)''')

cell("""## 3. Time to the same validation target

The target is fixed before training at 0.02 nats per token below the initial validation loss. Validation runs every two steps up to step eight. A separate file checks the first qualifying weights or the final weights if the method misses. A numerical agreement check can pass even if the target is missed. Compare the hit counts before reading any speed ratios.""", markdown=True)
cell('''if history_ready and gpt_ready:
    try:
        print("Timing the matched validation target…", flush=True)
        payload = command(["benchmarks/gpt_target.py", "--model-dir", "gpt2-local",
                           "--download", "--device", "cuda", "--snapshots", "snapshots"], env)
        target = json.loads(payload)
        if target["device"] != "cuda":
            raise RuntimeError("Expected a CUDA experiment")
        path = work / "target.json"
        path.write_text(payload, encoding="utf-8")
        print(command(["benchmarks/check_target.py", str(path)], env))
        report["target"] = target
        save()
    except Exception as exc:
        record_error("validation target", exc)''')

cell("""## Save the measurements

The JSON file includes raw reports and any errors. Completed measurements remain available if a later experiment fails. A passed numerical check says nothing about which method was faster.""", markdown=True)
cell('''save()
print("All comparisons passed numerical checks", report["verified"])
print(output)
try:
    from google.colab import files
except ImportError:
    pass
else:
    files.download(str(output))''')

notebook = dict(cells=cells, nbformat=4, nbformat_minor=5, metadata={
    "accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"},
    "language_info": {"name": "python"}})
(ROOT / "examples/DSC-Core-Both.ipynb").write_text(
    json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
