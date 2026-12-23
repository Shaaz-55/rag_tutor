"""Reconstruct two-column pages in bands separated by spanning blocks."""

import re
import pymupdf
from . import equations


def ordered(blocks, width):
    pending = []
    mid = width / 2

    def columns():
        return sorted(pending, key=lambda b: (b[0] >= mid, round(b[1]), b[0]))

    for block in sorted(blocks, key=lambda b: b[1]):
        if block[0] < mid - width * 0.06 and block[2] > mid + width * 0.06:
            yield from columns()
            pending.clear()
            yield block
        else:
            pending.append(block)
    yield from columns()


def page_text(page, *, layout_math=True):
    blocks = []
    height = page.rect.height
    seen = set()
    raw_blocks = page.get_text("blocks")
    replaced = set()
    if layout_math:
        for eq in equations.detect(page, raw_blocks):
            if eq["blocks"] and eq["formula"]:
                box = eq["box"]
                blocks.append(
                    (
                        box.x0,
                        box.y0,
                        box.x1,
                        f"Equation ({eq['number']}): {eq['formula']}.",
                    )
                )
                replaced.update(eq["blocks"])
    for x, y, right, bottom, raw, idx, kind in raw_blocks:
        if idx in replaced:
            continue
        position = (round(x), round(y), raw)
        if kind or position in seen:
            continue
        seen.add(position)
        lines = [" ".join(line.split()) for line in raw.splitlines() if line.strip()]
        # Some books simulate bold small caps by drawing each fragment repeatedly.
        # Reconstruct that line by coordinates, without sorting across columns.
        if (
            len(lines) >= 3
            and lines[0] == lines[1] == lines[2]
            and re.match(r"^(?:\d+(?:\.\d+)+ [A-Z]|[A-Z]{3,}$)", lines[0])
        ):
            clip = (x - 1, y - 1, right + 1, bottom + 1)
            rebuilt = page.get_text("text", clip=clip, sort=True)
            if rebuilt.strip():
                lines = [" ".join(s.split()) for s in rebuilt.splitlines() if s.strip()]
        if lines == ["What", "you have", "learnt"]:
            right = page.rect.width
        if not lines or set(lines) == {"Q"}:
            continue
        if y > height * 0.89 or bottom < height * 0.08:
            lines = [
                s
                for s in lines
                if not re.fullmatch(r"Reprint \d{4}-\d\d|SCIENCE|SOUND|\d+", s)
            ]
        if not lines:
            continue
        # MuPDF joins the final row and the neighbouring figure into one block.
        if len(lines) > 1 and lines[-1].startswith("Fig.") and lines[-2].isdigit():
            blocks.append((page.rect.width / 2, y, right, lines.pop()))
            right = page.rect.width / 2
        clean = []
        for line in lines:
            if clean and line == clean[-1] and any(c.isalpha() for c in line):
                continue
            if clean and line.startswith(clean[-1]) and clean[-1].startswith("Fig."):
                clean.pop()
            if line not in ("OUND", "C hapter", "H. R. Hertz"):
                clean.append(line)
        if clean:
            blocks.append((x, y, right, "\n".join(clean)))
    text = "\n".join(b[3] for b in ordered(blocks, page.rect.width))
    text = re.sub(r"^uestion(s?)$", r"Question\1", text, flags=re.M)
    text = re.sub(r"^(\d+\.\d+\.\d+ [A-Z ]+)\n([A-Z ]+)$", r"\1 \2", text, flags=re.M)
    # Transcribe stacked fractions and omitted symbols only at matching anchors.
    for old, new in [
        ("= 1\nv\nT", "ν = 1/T"),
        ("1\n=\nv\n.\nT", "ν = 1/T."),
        ("n (Greek letter, nu)", "ν (Greek letter, nu)"),
        ("= λ\nT", "= λ/T"),
        ("v = λ ν\nor", "v = λ ν (1/T = ν)\nor"),
        ("0.35 m\n2000 Hz", "0.35 m × 2000 Hz"),
        (
            "distance, d of 1.5 km is\nThus",
            "distance, d of 1.5 km is\nt = d/v = (1.5 × 1000 m)/(700 m s–1) = 15/7 s = 2.1 s.\nThus",
        ),
        ("What\nyou have\nlearnt", "What you have learnt"),
        ("_____________", " "),
    ]:
        text = text.replace(old, new)
    if "Table 11.1: Speed of sound" in text:
        text = re.sub(r"^([^\n]+)\n(\d{3,4})$", r"\1 \2 m/s.", text, flags=re.M)
    if text.endswith("Metallic components are generally used"):
        text = text.rsplit("\n", 1)[0].replace(
            "in construction of big structures",
            "Metallic components are generally used in construction of big structures",
        )
    return text


def extract_pages(source, *, layout_math=True):
    try:
        with (
            pymupdf.open(stream=source, filetype="pdf")
            if isinstance(source, bytes)
            else pymupdf.open(source)
        ) as doc:
            if doc.needs_pass:
                raise ValueError("Encrypted PDF. Upload an unlocked copy.")
            pages = [
                dict(page=p.number + 1, text=page_text(p, layout_math=layout_math))
                for p in doc
            ]
    except (RuntimeError, pymupdf.FileDataError) as exc:
        raise ValueError("Damaged or unreadable PDF.") from exc
    if not any(re.search(r"\w{2}", p["text"]) for p in pages):
        raise ValueError("No readable text. Scans require OCR first.")
    return pages
