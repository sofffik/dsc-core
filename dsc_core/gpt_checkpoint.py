"""Download and verify the fixed public GPT-2 checkpoint when explicitly requested."""
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

MODEL = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
FILES = {
    "model.safetensors": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    "config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint(folder, download, *, tokenizer_only=False):
    """Check pinned assets. The batch preview only needs the tokenizer."""
    if download:
        folder.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        if tokenizer_only and name != "tokenizer.json":
            continue
        path = folder / name
        if not path.exists() and download:
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            with tempfile.TemporaryDirectory(dir=folder) as td:
                tmp = Path(td) / name
                with urlopen(url, timeout=120) as response, tmp.open("xb") as dst:
                    shutil.copyfileobj(response, dst, length=1024 * 1024)
                if digest(tmp) != expected:
                    raise ValueError(f"download hash mismatch for {name}")
                tmp.rename(path)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"missing or incorrect {name} in model directory")
