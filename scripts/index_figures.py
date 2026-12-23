"""Attach figures from the original PDF to saved pre-figure topics without rewriting text."""

import argparse
import re
import tempfile
from pathlib import Path
from app import chunker, config as C, extract, figures, images, store


def attach(source, keys):
    data = source.read_bytes()
    chunks = chunker.chunk_pages(extract.extract_pages(data))
    for key in keys:
        if not re.fullmatch("[a-f0-9]{12}", key):
            raise ValueError("Invalid topic ID")
        existing = store.load(key)
        if not existing or existing[0] != chunks or (C.DATA / key / "figures").exists():
            raise ValueError(
                f"{key} is missing, has different text, or already has figures"
            )
    with tempfile.TemporaryDirectory() as folder:
        found = figures.extract_figures(data, folder, chunks)
        items, iv = images.upload_catalog(data, found)
        for key in keys:
            store.save_figures(C.DATA / key, key, folder, items, iv)
            print(key, len(found), "PDF figures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    attach(args.source, args.keys)
