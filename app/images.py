import re
import json
from pathlib import Path
import numpy as np
from . import config as C, llm


def catalog():
    items = json.loads(Path("data/images.json").read_text())
    for item in items:
        item["url"] = "/static/images/" + item["filename"]
    return items, llm.embed(
        [
            i["title"] + ". " + ", ".join(i["keywords"]) + ". " + i["description"]
            for i in items
        ]
    )


def candidate(query, qv, answer, items, iv):
    av = llm.embed([answer[:500]], query=True)[0]
    scores = iv @ (0.6 * qv + 0.4 * av)
    for j, item in enumerate(items):
        matches = sum(
            bool(re.search(r"\b" + re.escape(k) + r"\b", query, re.I))
            for k in item["keywords"]
        )
        scores[j] += 0.03 * min(matches, 3)
    j = int(np.argmax(scores))
    return dict(items[j], score=float(scores[j]))


def pick_image(query, qv, result, items, iv, threshold=C.IMG_MIN_SIM):
    if result["grounded"]:
        image = candidate(query, qv, result["answer"], items, iv)
        if image["score"] >= threshold:
            return image
