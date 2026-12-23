"""Score paired decisions, retaining the exact contexts for manual review."""

import json
from pathlib import Path
from app import config as C
from .common import inputs, experiment, generate


def report(rows, minimum, img_min):
    for split in ("tune", "held"):
        subset = [r for r in rows if r["split"] == split]
        positives = [r for r in subset if not r["expect_refusal"]]
        negatives = len(subset) - len(positives)
        hits = sum(r["hit"] for r in positives)
        correct = refusals = words = pictures = gates = 0
        for r in subset:
            open_gate = r["score"] >= minimum
            answered = open_gate and r["grounded"]
            gates += open_gate != r["expect_refusal"]
            correct += answered != r["expect_refusal"]
            refusals += not answered and r["expect_refusal"]
            words += (
                answered
                and all(w in r["answer"].lower() for w in r["expect_words"])
                and not r["expect_refusal"]
            )
            picked = (
                r["candidate"] if answered and r["image_score"] >= img_min else None
            )
            pictures += picked == r["expect_image"]
        print(
            split,
            len(subset),
            "hits",
            hits,
            len(positives),
            "gate",
            gates,
            "decisions",
            correct,
            "refused",
            refusals,
            negatives,
            "words",
            words,
            "images",
            pictures,
        )


if __name__ == "__main__":
    pages, gold, vs = inputs()
    rows = experiment(pages, gold, vs, C.WORDS)
    generate(rows, vs, min(0.45, C.MIN_SIM))
    for a, b in [(0.45, 0.5), (C.MIN_SIM, 0.5), (C.MIN_SIM, C.IMG_MIN_SIM)]:
        print(a, b)
        report(rows, a, b)
    out = Path("data/eval")
    out.mkdir(exist_ok=True)
    (out / "review.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(
        "settings",
        C.WORDS,
        C.TOP_K,
        C.MAX_BYTES,
        C.CHAT_MODEL,
        C.EMBED_MODEL,
        len(pages),
    )
