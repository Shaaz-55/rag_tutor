"""Verify the saved evaluation against this checkout and print a compact review sheet."""

import inspect
import json
import platform
from pathlib import Path
from app import chunker, config as C, extract, images, llm, main, rag
from .eval import report

pages = extract.extract_pages("Sound.pdf")
chunks = chunker.chunk_pages(pages)
by_id = {c["id"]: c for c in chunks}
rows = json.loads(Path("data/eval/review.json").read_text())
print(
    platform.python_version(),
    "pages",
    len(pages),
    "chunks",
    len(chunks),
    "questions",
    len(rows),
)
print("overlap", inspect.signature(chunker.chunk_pages), "batch and prompts")
print(
    inspect.getsource(llm.embed), inspect.getsource(llm.chat), rag.SYSTEM, rag.TEMPLATE
)
print(inspect.getsource(images.candidate))
print(
    "MB",
    C.MAX_BYTES // 1024**2,
    "question",
    main.Chat.model_json_schema()["properties"]["question"],
)
print("table", pages[6]["text"].count("m/s."), "rows")
print(
    "Duplicate pages",
    [
        (a["page"], b["page"])
        for a, b in zip(pages, pages[1:])
        if a["text"] == b["text"]
    ],
)
for row in rows:
    assert all(by_id[c["id"]] == c for c, s in row["hits"])
    if row["score"] >= C.MIN_SIM and row["grounded"]:
        picked = row["candidate"] if row["image_score"] >= C.IMG_MIN_SIM else "-"
        print(
            row["split"],
            row["q"],
            row["answer"],
            picked,
            [s["chunk"] for s in row["sources"]],
        )
for split in ("tune", "held"):
    group = [r for r in rows if r["split"] == split]
    print(
        split,
        "min in",
        min(r["score"] for r in group if not r["expect_refusal"]),
        "max out",
        max(r["score"] for r in group if r["expect_refusal"]),
    )
report(rows, C.MIN_SIM, C.IMG_MIN_SIM)
