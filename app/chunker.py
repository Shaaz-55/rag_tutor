import re
from . import config as C

HEAD = re.compile(
    r"^(?:\d+(?:\.\d+)+ [A-Z].{1,90}|What you have learnt|Exercises|Questions?|Activity +[\d.]+|Table [\d.]+:.*)$"
)
SENT = re.compile(r"(?<!Fig\.)(?<=[.!?])\s+(?=[A-Z0-9•(])")


def units(pages):
    previous = None
    section = "Introduction"
    for p in pages:
        if p["text"] == previous:
            continue
        previous = p["text"]
        paragraph = []
        sub = ""
        for line in [*previous.splitlines(), ""]:
            if not line or HEAD.fullmatch(line):
                for sentence in SENT.split(" ".join(paragraph)):
                    if sentence:
                        yield section + sub, sentence, p["page"]
                paragraph.clear()
                if line.startswith(("Question", "Activity", "Table")):
                    sub = " · " + line
                elif line:
                    section, sub = line, ""
            else:
                paragraph.append(line)


def chunk_pages(pages, target_words=C.WORDS, overlap_words=30):
    chunks, buf = [], []
    section = None
    fresh = False

    def flush():
        if fresh:
            chunks.append(
                dict(
                    id=f"c{len(chunks):03}",
                    section=section,
                    text=" ".join(s for s, _, _ in buf),
                    pages=sorted({p for _, p, _ in buf}),
                )
            )

    for heading, sentence, page in units(pages):
        if section != heading:
            flush()
            buf, section, fresh = [], heading, False
        words = sentence.split()
        for start in range(0, len(words), target_words):
            part = words[start : start + target_words]
            size = sum(n for _, _, n in buf)
            if size + len(part) > target_words:
                flush()
                fresh = False
                while buf and (size + len(part) > target_words or size > overlap_words):
                    size -= buf.pop(0)[2]
            buf.append((" ".join(part), page, len(part)))
            fresh = True
    flush()
    return chunks
