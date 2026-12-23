"""Recover simple numbered display fractions from glyph coordinates and rule lines.

Keep the printed version for verification, including when the notation is too
complex for linear transcription. Never ask the chat model to guess a fraction.
"""

import re
import pymupdf as pdf

LABEL = re.compile(r"\((\d+(?:\.\d+){0,3})\)")
SUPER = str.maketrans("0123456789+-−", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻")
SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def linear(glyphs):
    """Read one baseline, including small superscripts and subscripts."""
    if not glyphs:
        return ""
    size = max(g[2] for g in glyphs)
    baseline = next(g[1] for g in glyphs if g[2] == size)
    out = ""
    for x, y, height, char in sorted(glyphs):
        if not char.isprintable():
            return ""
        if height < 0.81 * size:
            if y < baseline - 1:
                char = char.translate(SUPER) if char.isdigit() else "^" + char
            else:
                char = char.translate(SUB) if char.isdigit() else "_" + char
        elif abs(y - baseline) > size * 0.32:
            return ""
        out += char
    return re.sub(
        r"(_[a-z])(?:_[a-z])+", lambda m: "_{" + m[0].replace("_", "") + "}", out
    )


def transcribe(glyphs, rules):
    """Support adjacent fractions. Reject nested fractions and ambiguous baselines."""
    if not rules or sum(g[3] == "=" for g in glyphs) != 1:
        return ""
    size = max(g[2] for g in glyphs)
    remaining = glyphs[:]
    parts = []
    for r in sorted(rules, key=lambda b: b.x0):
        inside = [g for g in remaining if r.x0 <= g[0] <= r.x1]
        remaining = [g for g in remaining if g not in inside]
        num = linear([g for g in inside if g[1] < r.y0])
        den = linear([g for g in inside if g[1] > r.y0])
        if not num or not den or not re.fullmatch(r"[\wπµμ⁰¹²³⁴⁵⁶⁷⁸⁹]+", num + den):
            return ""
        parts.append((r.x0, r.y0 + size * 0.28, size, f"({num})/({den})"))
    text = linear(remaining + parts)
    if not text or not text.split("=")[0]:
        return ""
    return text.replace(")(", ") × (").replace("=", " = ")


def detect(page, blocks):
    """Find compact display blocks with a separate right-hand equation label."""
    if not any(re.search(r"(?m)^\(\d+(?:\.\d+)*\)$", b[4]) for b in blocks):
        return []
    lines = []
    for block in page.get_text("rawdict", flags=0)["blocks"]:
        for line in block.get("lines", []):
            if line["dir"][0] < 0.99:
                continue
            glyphs = [
                ((c["bbox"][0] + c["bbox"][2]) / 2, c["origin"][1], s["size"], c["c"])
                for s in line["spans"]
                for c in s["chars"]
                if c["c"].strip()
            ]
            if glyphs:
                lines.append((pdf.Rect(line["bbox"]), glyphs, block["number"]))
    rules = [
        d["rect"]
        for d in page.get_drawings()
        if d["rect"].height < 1 and d["rect"].width > 4
    ]
    result = []
    for label, chars, idx in lines:
        match = LABEL.fullmatch("".join(c[3] for c in chars))
        if not match or label.x0 < page.rect.width * 0.5:
            continue
        y = chars[0][1]
        size = chars[0][2]
        row = [
            (r, g, k)
            for r, g, k in lines
            if r.x1 < label.x0
            and abs(g[0][1] - y) < size * 0.6
            and any(c[3] == "=" for c in g)
        ]
        if not row:
            continue
        baseline = next(c[1] for c in row[0][1] if c[3] == "=")
        row = [
            (r, g, k)
            for r, g, k in lines
            if r.x1 < label.x0 and abs(g[0][1] - baseline) < size * 1.1 and len(g) < 26
        ]
        if not row:
            continue
        # Exclude an unrelated folio or text in the neighbouring column.
        row.sort(key=lambda t: t[0].x0)
        groups = []
        for item in row:
            if not groups or item[0].x0 > max(t[0].x1 for t in groups[-1]) + 2 * size:
                groups.append([])
            groups[-1].append(item)
        row = next(
            (
                group
                for group in groups
                if any(c[3] == "=" for _, g, _ in group for c in g)
            ),
            [],
        )
        if not row:
            continue
        box = pdf.Rect(row[0][0])
        for r, _, _ in row:
            box |= r
        bars = [
            r
            for r in rules
            if box.x0 - size * 0.6 <= r.x0
            and r.x1 <= box.x1 + size * 0.6
            and box.y0 < r.y0 < box.y1
        ]
        formula = transcribe([c for _, g, _ in row for c in g], bars)
        before = [
            (r, g)
            for r, g, _ in lines
            if r.y1 <= box.y0 + 2
            and r.y1 > box.y0 - 55
            and r.x0 <= box.x1
            and r.x1 >= box.x0
            and len(g) > 10
        ]
        before = sorted(before, key=lambda x: x[0].y0)[-3:]
        intro = " ".join(
            " ".join(page.get_text(clip=r + (-1, -1, 1, 1), sort=True).split())
            for r, _ in before
        )
        if before:
            close = before[-1][0]
            if len(before) > 1 and close.y0 - before[-2][0].y1 > 5:
                intro = " ".join(
                    page.get_text(clip=close + (-1, -1, 1, 1), sort=True).split()
                )
        ids = {idx} | {k for _, _, k in row}
        # Replace only blocks that contain no surrounding prose.
        isolated = all(
            box.y0 - 3 <= b[1] and b[3] <= box.y1 + 4 for b in blocks if b[5] in ids
        )
        result.append(
            dict(
                number=match[1],
                formula=formula if isolated else "",
                box=box,
                description=intro,
                blocks=ids if isolated else set(),
            )
        )
    return result


REQUEST = re.compile(r"\b(?:formula|equation|expression|eq)\b", re.I)
NUMBER = re.compile(r"\b(?:equation|eq\.?|formula)\s*\(?(\d+(?:\.\d+)*)\)?", re.I)
FILLER = set(
    """what whats explain define is are give tell get can you write down me please show display provide find the its it that this their for of in on a an at from to where which by chapter pdf textbook book form mathematical math""".split()
)


def keywords(text):
    return [
        word
        for word in re.findall(r"[a-z]{2,}", REQUEST.sub(" ", text.lower()))
        if word not in FILLER
    ]


def lookup(q, items):
    """Require the named concept in the lead-in, or a unique printed label."""
    number = NUMBER.search(q)
    candidates = [i for i in items if "equation" in i]
    if number:
        found = [i for i in candidates if i["equation"] == number[1]]
        return found[0] if len(found) == 1 else None
    # Only drop a far-distance qualifier if the printed condition supports it.
    short = re.sub(
        r"\bat (?:a )?large distances?(?: r)?(?: from its cent(?:re|er))?[?.!]*$",
        "",
        q,
        flags=re.I,
    )
    words = keywords(short)
    if not words:
        return None
    matches = []
    for item in candidates:
        intro = item["description"]
        if short != q and not re.search(
            r"\b(?:large distances?|r\s*(?:>>|≫))", intro, re.I
        ):
            continue
        last = re.split(r"(?<=[.?!])\s+(?=[A-Z])", intro)[-1]
        tokens = keywords(last)
        if len(words) == 1 and not re.search(
            r"\b(?:the |define |called )"
            + words[0]
            + r"\b(?: \w{1,3})? (?:is|as|of a sample|=)\b",
            last,
            re.I,
        ):
            continue
        # A descriptive adjective can be implicit in the book's notation.
        tokens.extend([w + "ic" for w in tokens if len(w) >= 4])
        if set(words) <= set(tokens):
            matches.append(item)
    return matches[0] if len(matches) == 1 else None


def reference(item):
    text = f"{item['title']} on PDF page {item['page']}"
    condition = re.search(
        r"\bfor ([a-zA-Z] *(?:>>|<<|≫|≪) *[a-zA-Z])\b", item["description"]
    )
    if condition:
        text += f" applies for {condition[1].replace('>>','≫').replace('<<','≪')}"
    return text


def reply(item, followup):
    if not item:
        return dict(
            answer="I couldn't identify a unique equation. Try its equation number or the subject as written in the PDF.",
            sources=[],
            image=None,
            debug=dict(grounded=False, reason="no_equation"),
        )
    n = item["page"]
    text = reference(item)
    if item["formula"]:
        text += ".\n" + item["formula"]
    else:
        text += ". See the original notation below."
    return dict(
        answer=text,
        image=item,
        sources=[dict(equation=item["equation"], pages=[n], section=item["section"])],
        debug=dict(grounded=True, reason="equation", followup=followup),
    )
