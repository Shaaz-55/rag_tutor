import json
import secrets
import tempfile
import shutil
from pathlib import Path
import numpy as np
from . import config as C


def save_figures(path, key, folder, items, vectors):
    """Publish the PNGs, URLs and vectors together, including on legacy topics."""
    with tempfile.TemporaryDirectory(dir=path) as tmp:
        bundle = Path(tmp) / "figures"
        shutil.copytree(folder, bundle)
        metadata = []
        for item in items:
            if "page" in item:
                item = dict(item, url=f"/images/{key}/{item['filename']}")
            metadata.append(item)
        (bundle / "images.json").write_text(json.dumps(metadata))
        np.save(bundle / "image_vectors.npy", vectors)
        bundle.rename(path / "figures")


def save(chunks, vectors, items, iv, folder):
    C.DATA.mkdir(parents=True, exist_ok=True)
    key = secrets.token_hex(6)
    with tempfile.TemporaryDirectory(dir=C.DATA) as tmp:
        path = Path(tmp)
        save_figures(path, key, folder, items, iv)
        (path / "chunks.json").write_text(json.dumps(chunks))
        np.save(path / "vectors.npy", vectors)
        (path / "model").write_text("fake" if C.FAKE_MODELS else C.EMBED_MODEL)
        path.rename(C.DATA / key)
    return key


def load(key):
    path = C.DATA / key
    if not (path / "model").exists():
        return None
    if (path / "model").read_text() != ("fake" if C.FAKE_MODELS else C.EMBED_MODEL):
        raise ValueError("Embedding model changed. Upload the PDF again.")
    bundle = path / "figures"
    if not (bundle / "images.json").exists():
        bundle = path
    return (
        json.loads((path / "chunks.json").read_text()),
        np.load(path / "vectors.npy"),
        json.loads((bundle / "images.json").read_text()),
        np.load(bundle / "image_vectors.npy"),
    )
