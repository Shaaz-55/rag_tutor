"""Find illustrations in page coordinates. Render the visible PDF, including vector art."""

import re
from pathlib import Path
import pymupdf as pdf
from . import equations

LABEL = re.compile(
    r"^(?:fig(?:ure)?\.?|diagram|plate|chart|illustration)\s*(\d+(?:[.-]\d+)*)\b", re.I
)


def page_lines(page):
    lines = []
    for block in page.get_text("dict", flags=0)["blocks"]:
        for line in block.get("lines", []):
            text = " ".join("".join(s["text"] for s in line["spans"]).split())
            if text and line["dir"][0] > 0.9:
                lines.append((pdf.Rect(line["bbox"]), text))
    return sorted(lines, key=lambda pair: pair[0].y0)


def captions(page, lines):
    seen = set()
    for rect, text in lines:
        match = LABEL.match(text)
        if not match or (match[1], round(rect.y0)) in seen:
            continue
        # References in ordinary prose can also start with "Figure 1".
        if re.match(
            r"\([a-z]\)|\.\s+(?:you|then)\b|\s*(?:shows?|illustrates?|represents?|depicts?|is|and)\b",
            text[match.end() :],
            re.I,
        ):
            continue
        seen.add((match[1], round(rect.y0)))
        box = pdf.Rect(rect)
        for other, part in lines:
            if other.y0 < rect.y0 - 1:
                continue
            if other.y0 > box.y1 + 5:
                break
            if (
                abs(other.height - rect.height) > 1.1
                or other.x1 < box.x0 - 2
                or other.x0 > box.x1 + (12 if abs(other.y0 - rect.y0) < 1 else 2)
            ):
                continue
            if other.y0 > box.y0 + 2 and LABEL.match(part):
                break
            if box.height < 9 * rect.height:
                box |= other
        # Coordinate sorting collapses overprinted bold fragments within this caption.
        raw = page.get_text(clip=box + (-1, -1, 1, 1), sort=True)
        yield match[1], box, re.sub(r":(?=\w)", ": ", " ".join(raw.split())) or text


def graphics(page, lines):
    # Ignore large background fills, watermarks and page furniture.
    bounds = page.rect * page.derotation_matrix
    for kind, coords in page.get_bboxlog():
        if kind not in ("fill-image", "stroke-path", "fill-path"):
            continue
        rect = pdf.Rect(coords) & bounds
        if rect.is_empty or rect.get_area() > 0.85 * bounds.get_area():
            continue
        if rect.get_area() > 0.32 * bounds.get_area():
            # Large illustrations can be legitimate. Ignore page-wide background
            # layers when regular body text is printed over them.
            if any(len(text) > 30 and rect.intersects(r) for r, text in lines):
                continue
        if rect.width > 0.92 * bounds.width and kind == "fill-path":
            continue
        if rect.y1 < 0.065 * bounds.height or rect.y0 > 0.94 * bounds.height:
            continue
        yield rect, kind == "fill-image"


def near_caption(bounds, caption, lines, marks, above):
    """Find the whitespace around the caption bounded by neighbouring prose."""
    cx = (caption.x0 + caption.x1) / 2
    top, bottom = (0, caption.y0) if above else (caption.y1, bounds.height)
    left, right = 0, bounds.width
    prose = [r for r, t in lines if len(t) > 15 or LABEL.match(t)]
    for r in prose:
        if r.x0 <= cx <= r.x1:
            if above and r.y1 <= bottom + 1:
                top = max(top, r.y1)
            if not above and r.y0 >= top - 1:
                bottom = min(bottom, r.y0)
    if bottom - top < 24:
        return None
    # A short last line of the preceding paragraph can end beside the caption.
    for r in prose:
        if r.y0 >= bottom - 1 or r.y0 < top + 4:
            continue
        if r.x1 <= caption.x0 + 2:
            left = max(left, r.x1)
        if r.x0 >= caption.x1 - 2:
            right = min(right, r.x0)
    # A facing column may contain short table cells instead of prose.
    for r, t in lines:
        if r.y0 < top + 5 or r.y1 > bottom or len(t) < 4:
            continue
        if r.x1 < caption.x0 - 30 and r.x1 < cx - bounds.width * 0.21:
            left = max(left, r.x1)
        if r.x0 > caption.x1 + 30 and r.x0 > cx + bounds.width * 0.21:
            right = min(right, r.x0)
    region = pdf.Rect(left, top, right, bottom)
    nearby = []
    for r, _ in marks:
        if region.contains(r) and (
            r.y1 > bounds.height * 0.125 or (top > 0 and r.y0 > top)
        ):
            nearby.append(r)
    if not nearby:
        return None
    # Stop at a large vertical gap so adjacent figures do not merge.
    nearby.sort(key=lambda r: -r.y1 if above else r.y0)
    box = pdf.Rect(nearby[0])
    if (bottom - box.y1 if above else box.y0 - top) > 45:
        return None
    for r in nearby[1:]:
        if (box.y0 - r.y1 if above else r.y0 - box.y1) > 55:
            break
        box |= r
    if box.width < 34 or box.height < 24 or not box.x0 - 15 <= cx <= box.x1 + 15:
        return None
    return (box + (-8, -10, 8, 12)) & region


def unlabelled(page, marks, lines, used):
    # Standalone raster photos and clusters of connected vector strokes.
    paths = []
    for r, raster in marks:
        if any(box.intersects(r) for box in used):
            continue
        if raster:
            if min(r.width, r.height) >= 40:
                paths.append(r)
        elif r.width > 1 or r.height > 1:
            paths.append(r)
    if not paths:
        return
    for box in page.cluster_drawings(
        drawings=[{"rect": r} for r in paths], x_tolerance=6, y_tolerance=6
    ):
        if (
            box.width < 48
            or box.height < 36
            or box.height > 6 * box.width
            or any(box.intersects(r) for r in used)
        ):
            continue
        if box.y1 < page.rect.height * 0.18 or box.y0 > page.rect.height * 0.9:
            continue
        if sum(r.intersects(box) and len(s) > 25 for r, s in lines) > 1:
            continue
        nearby = [
            (min(abs(box.y1 - r.y0), abs(box.y0 - r.y1)), s)
            for r, s in lines
            if r.x0 < box.x1 and r.x1 > box.x0 and len(s) > 4
        ]
        context = " ".join(s for gap, s in sorted(nearby)[:4] if gap < 65)
        if context or any(raster and box.intersects(r) for r, raster in marks):
            yield box + (-3, -3, 3, 3), context


def extract_figures(data, folder, chunks):
    items = []
    seen = set()
    with pdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            n = page.number + 1
            lines = page_lines(page)
            marks = list(graphics(page, lines))
            if not marks:
                continue
            bounds = page.rect * page.derotation_matrix
            regions = []
            for number, caption, text in captions(page, lines):
                for above in (True, False):
                    box = near_caption(bounds, caption, lines, marks, above)
                    if box:
                        regions.append((box, number, text))
                        break
            used = [box for box, _, _ in regions]
            regions.extend(
                (box, None, text) for box, text in unlabelled(page, marks, lines, used)
            )
            passages = [c for c in chunks if n in c["pages"]]
            for box, number, text in regions:
                if number and (number, text) in seen:
                    continue
                seen.add((number, text))
                section = next(
                    (c["section"] for c in passages if text and text[:24] in c["text"]),
                    passages[0]["section"] if passages else "Illustration",
                )
                clip = (box * page.rotation_matrix) & page.rect
                if clip.is_empty:
                    continue
                scale = min(2.5, 1600 / max(clip.width, clip.height))
                ident = f"pdf_{len(items):04d}"
                filename = ident + ".png"
                pix = page.get_pixmap(
                    matrix=pdf.Matrix(scale, scale), clip=clip, annots=False
                )
                if not number and pix.color_topusage()[0] > 0.90:
                    continue
                pix.save(str(Path(folder) / filename))
                title = f"Figure {number}" if number else f"Illustration on page {n}"
                items.append(
                    dict(
                        id=ident,
                        filename=filename,
                        title=title,
                        description=text[:600],
                        keywords=[],
                        page=n,
                        section=section,
                        number=number,
                    )
                )
        # Append equation crops separately so figure numbers and URLs stay stable.
        for page in doc:
            for eq in equations.detect(page, page.get_text("blocks")):
                n = page.number + 1
                clip = (eq["box"] + (-5, -2, 6, 2)) * page.rotation_matrix & page.rect
                if clip.is_empty:
                    continue
                scale = min(5, 1600 / max(clip.width, clip.height))
                ident = f"pdf_{len(items):04d}"
                filename = ident + ".png"
                page.get_pixmap(
                    matrix=pdf.Matrix(scale, scale), clip=clip, annots=False
                ).save(str(Path(folder) / filename))
                section = next(
                    (
                        c["section"]
                        for c in chunks
                        if n in c["pages"] and f"({eq['number']})" in c["text"]
                    ),
                    "Equation",
                )
                items.append(
                    dict(
                        id=ident,
                        filename=filename,
                        title=f"Equation ({eq['number']})",
                        description=eq["description"],
                        section=section,
                        page=n,
                        equation=eq["number"],
                        formula=eq["formula"],
                        number=None,
                        keywords=[],
                    )
                )
    return items
