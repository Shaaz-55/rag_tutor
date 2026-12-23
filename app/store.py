import json
import secrets
import tempfile
from pathlib import Path
import numpy as np
from . import config as C


def save(chunks, vectors, items, iv):
    C.DATA.mkdir(parents=True, exist_ok=True)
    key = secrets.token_hex(6)
    with tempfile.TemporaryDirectory(dir=C.DATA) as tmp:
        path = Path(tmp)
        for name, obj in (("chunks", chunks), ("images", items)):
            (path / f"{name}.json").write_text(json.dumps(obj))
        np.save(path / "vectors.npy", vectors)
        np.save(path / "image_vectors.npy", iv)
        (path / "model").write_text("fake" if C.FAKE_MODELS else C.EMBED_MODEL)
        path.rename(C.DATA / key)
    return key


def load(key):
    path = C.DATA / key
    if not (path / "model").exists():
        return None
    if (path / "model").read_text() != ("fake" if C.FAKE_MODELS else C.EMBED_MODEL):
        raise ValueError("Embedding model changed. Upload the PDF again.")
    return (
        json.loads((path / "chunks.json").read_text()),
        np.load(path / "vectors.npy"),
        json.loads((path / "images.json").read_text()),
        np.load(path / "image_vectors.npy"),
    )
