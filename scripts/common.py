import json, sys
from pathlib import Path
from app import config as C, chunker, extract, rag, images, llm


def inputs(tune=False):
    if C.FAKE_MODELS:
        raise SystemExit("Quality runs require Ollama.")
    pages = extract.extract_pages(sys.argv[1] if len(sys.argv) > 1 else "Sound.pdf")
    gold = [
        g
        for g in json.loads(Path("tests/golden.json").read_text())
        if not tune or g["split"] == "tune"
    ]
    return pages, gold, llm.embed([g["q"] for g in gold], query=True)


def experiment(pages, gold, vectors, size, labels=True):
    chunks = chunker.chunk_pages(pages, size)
    matrix = rag.index(chunks, labels)
    rows = []
    for g, v in zip(gold, vectors):
        hits = rag.retrieve(v, chunks, matrix, g["q"])
        hit = any(
            term.lower() in c["text"].lower() for term in g["evidence"] for c, _ in hits
        )
        rows.append(dict(**g, hits=hits, hit=hit, score=hits[0][1]))
    print(
        size,
        labels,
        len(chunks),
        sum(r["hit"] for r in rows),
        "/",
        sum(not r["expect_refusal"] for r in rows),
        flush=True,
    )
    return rows


def generate(rows, vectors, threshold):
    items, iv = images.catalog()
    for r, v in zip(rows, vectors):
        res = rag.answer(r["q"], r["hits"], threshold)
        img = (
            images.candidate(r["q"], v, res["answer"], items, iv)
            if res["grounded"]
            else {}
        )
        r.update(res, candidate=img.get("id"), image_score=img.get("score", -1))
        print(
            round(r["score"], 3),
            r["q"],
            res["answer"],
            img.get("id"),
            round(r["image_score"], 3),
            flush=True,
        )
