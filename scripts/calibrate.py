from .common import inputs, experiment, generate
import json
from pathlib import Path


def cutoff(samples):
    # Maximise balanced accuracy. Prefer recall, then the wider gap.
    values = sorted({s for s, _ in samples})

    def quality(pair):
        lo, hi = pair
        t = (lo + hi) / 2
        recall, specificity = [
            sum((s >= t) == label for s, y in samples if y == label)
            / sum(y == label for s, y in samples)
            for label in (True, False)
        ]
        return recall + specificity, recall, hi - lo

    pair = max(zip(values, values[1:]), key=quality)
    print(
        "min positive",
        min(s for s, y in samples if y),
        "max negative",
        max(s for s, y in samples if not y),
    )
    return round(sum(pair) / 2, 5)


if __name__ == "__main__":
    pages, gold, vs = inputs(True)
    trials = {}
    for labels in (False, True):
        for size in (80, 140, 250):
            rows = experiment(pages, gold, vs, size, labels)
            if labels:
                trials[size] = rows
    size = max(trials, key=lambda n: (sum(r["hit"] for r in trials[n]), -n))
    rows = trials[size]
    for r in rows:
        if not r["hit"]:
            print("miss/out", r["score"], r["q"])
    minimum = cutoff([(r["score"], not r["expect_refusal"]) for r in rows])
    print("WORDS", size, "MIN_SIM", minimum, flush=True)
    generate(rows, vs, minimum)
    samples = [
        (
            r["image_score"],
            bool(r["expect_image"]) and r["candidate"] == r["expect_image"],
        )
        for r in rows
        if r["grounded"]
    ]
    print("IMG_MIN_SIM", cutoff(samples))
    Path("data/tuning").mkdir(exist_ok=True)
    Path("data/tuning/rows.json").write_text(json.dumps(rows, indent=2))
