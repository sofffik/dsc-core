"""Versioned NumPy weights for the local byte model. Load trusted files only."""
import zipfile

import numpy as np

from .model import validate_params


_FIELDS = ("query", "key", "value", "residual", "relative", "output", "bias")


def save_model(path, params):
    """Write a new checkpoint. Existing files are never overwritten."""
    validate_params(params)
    with open(path, "xb") as dest:
        np.savez(dest, version=np.int64(1), **dict(zip(_FIELDS, params)))


def load_model(path):
    """Return validated arrays without loading Python objects."""
    if not zipfile.is_zipfile(path):
        raise ValueError("expected a DSC Core .npz checkpoint")
    try:
        with np.load(path, allow_pickle=False) as archive:
            if sorted(archive.files) != sorted((*_FIELDS, "version")):
                raise ValueError("checkpoint has missing or unexpected fields")
            version = archive["version"]
            if version.shape != () or version.dtype.kind != "i" or version.item() != 1:
                raise ValueError("unsupported checkpoint version")
            params = [archive[name] for name in _FIELDS]
    except (zipfile.BadZipFile, EOFError) as exc:
        raise ValueError("corrupt checkpoint") from exc
    validate_params(params)
    return params
