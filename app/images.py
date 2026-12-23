import re
import json
from pathlib import Path
import numpy as np
from . import config as C, llm, rag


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
    if result["grounded"] and items:
        # Keep the calibrated Sound behavior for ordinary questions.
        curated = [j for j, i in enumerate(items) if "page" not in i]
        if curated:
            items, iv = [items[j] for j in curated], iv[curated]
        else:
            eligible = [
                j
                for j, i in enumerate(items)
                if i["number"]
                and terms(query) & terms(i["description"])
                and any(i["page"] in src["pages"] for src in result["sources"])
            ]
            if not eligible:
                return None
            items, iv = [items[j] for j in eligible], iv[eligible]
        image = candidate(query, qv, result["answer"], items, iv)
        if image["score"] >= threshold:
            return image


def upload_catalog(pdf, figures):
    """Scope the supplied illustrations to their source textbook."""
    items = list(figures)
    vectors = []
    if items:
        vectors.append(llm.embed([f"{i['description']} {i['section']}" for i in items]))
    sample = Path("Sound.pdf")
    if sample.exists() and sample.read_bytes() == pdf:
        curated, matrix = catalog()
        items.extend(curated)
        vectors.append(matrix)
    return items, np.vstack(vectors) if vectors else np.empty((0, 0), dtype="float32")


VISUAL = re.compile(
    r"\b(?:images?|diagrams?|pictures?|illustrations?|figures?|fig\.?|graphs?|photos?|charts?|plots?)\b",
    re.I,
)
FIGURE_NO = re.compile(
    r"\b(?:fig(?:ure)?\.?|diagram|chart|illustration|plate)\s*(\d+(?:[.-]\d+)*)\b", re.I
)
PAGE_NO = re.compile(r"\b(?:page|p\.)\s*(\d+)\b", re.I)
FILLER = re.compile(
    r"\b(?:please|its|their|can|could|you|i|me|a|an|the|my|of|for|from|form|in|on|to|about|with|and|this|that|it|is|there|any|give|display|provide|show|see|want|find|get|draw|pdf|chapter|textbook|book|file|uploaded|representing|showing|related)\b",
    re.I,
)


def visual_request(q):
    if FIGURE_NO.search(q):
        return True
    if not VISUAL.search(q):
        return False
    return bool(
        re.search(
            r"\b(show|display|give|provide|find|want|draw|see|get|picture|diagram|illustration|photo)\b",
            q,
            re.I,
        )
        or VISUAL.match(q)
        or VISUAL.search(q.rstrip(" ?!.").split()[-1])
    )


def terms(text):
    return {word.removesuffix("s") for word in re.findall(r"[^\W_]{2,}", text.lower())}


def search(q, previous, items, iv):
    """Rank actual PDF figures independently of the prose retrieval gate."""
    number = FIGURE_NO.search(q)
    page = PAGE_NO.search(q)
    indices = [
        j
        for j, i in enumerate(items)
        if "page" in i
        and "equation" not in i
        and (not page or str(i["page"]) == page[1])
        and (not number or i["number"] == number[1])
    ]
    if not indices:
        return None
    if number:
        return dict(items[indices[0]], score=1.0)
    subject = " ".join(
        re.findall(r"\w+", FILLER.sub(" ", VISUAL.sub(" ", PAGE_NO.sub(" ", q))))
    )
    if not subject and page:
        return dict(items[indices[0]], score=1.0)
    if not subject and previous:
        subject = rag.subject(previous)
    if not subject:
        return None
    query_words = terms(subject)
    if not query_words:
        return None
    vector = llm.embed([subject], query=True)[0]
    best = None
    for j in indices:
        item = items[j]
        caption = terms(item["description"])
        heading_match = query_words == terms(FILLER.sub(" ", item["section"]))
        overlap = len(query_words & caption) / len(query_words)
        similarity = float(iv[j] @ vector)
        # A related chapter alone does not establish that this figure depicts the request.
        if not (item["number"] and heading_match) and (
            overlap < 0.5 or (overlap < 1 and similarity < 0.67)
        ):
            continue
        score = 0.52 * similarity + 0.33 * overlap + 0.15 * heading_match
        if not item["number"]:
            if overlap < 1:
                continue
            score -= 0.06
        if best is None or score > best["score"]:
            best = dict(item, score=score)
    return best


def visual_reply(q, previous, items, iv):
    image = search(q, previous, items, iv)
    if not image:
        return dict(
            answer="I couldn't find a matching figure in this PDF. Try a figure number, a page number or words from its caption.",
            image=None,
            sources=[],
            debug=dict(grounded=False, reason="no_figure"),
        )
    n = image["page"]
    label = image["title"]
    answer = (
        f"{label} (PDF page {n})."
        if image["number"]
        else f"Illustration from PDF page {n}."
    )
    source = dict(
        figure=image["id"],
        pages=[n],
        section=image["section"],
        score=round(image["score"], 4),
    )
    return dict(
        answer=answer,
        image=image,
        sources=[source],
        debug=dict(grounded=True, reason="figure"),
    )
