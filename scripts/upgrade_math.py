"""Re-index an existing chapter from the original PDF, retaining the old index."""

import argparse
import re
import tempfile
from pathlib import Path
from app import chunker, config as C, extract, figures, images, rag, store


def upgrade(source, keys):
    data = source.read_bytes()
    original = chunker.chunk_pages(extract.extract_pages(data, layout_math=False))
    targets = {}
    for key in keys:
        if not re.fullmatch("[a-f0-9]{12}", key):
            raise ValueError("Invalid topic ID")
        saved = store.load(key)
        if not saved or saved[0] != original or store.topic_path(key) != C.DATA / key:
            raise ValueError(
                f"{key} is missing, has different text or has already been upgraded"
            )
        targets[key] = C.DATA / key / "layout-v2"
    chunks = chunker.chunk_pages(extract.extract_pages(data))
    with tempfile.TemporaryDirectory() as folder:
        found = figures.extract_figures(data, folder, chunks)
        if not any("equation" in i for i in found):
            raise ValueError("No numbered equations found")
        for key in targets:
            for old in (C.DATA / key / "figures").glob("pdf_*.png"):
                new = Path(folder) / old.name
                if not new.exists() or new.read_bytes() != old.read_bytes():
                    raise ValueError(f"PDF figures differ for {key}")
        items, iv = images.upload_catalog(data, found)
        vectors = rag.index(chunks)
        for key, target in targets.items():
            store.publish(target, key, chunks, vectors, items, iv, folder)
            print(
                key,
                len(chunks),
                "passages",
                sum("equation" in i for i in items),
                "equations",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    upgrade(args.source, args.keys)
