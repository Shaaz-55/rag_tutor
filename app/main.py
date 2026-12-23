import re
import tempfile
import httpx
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from threading import Lock
from . import config as C, extract, chunker, llm, store, images, rag, figures, equations

app = FastAPI(title="Chapter Tutor")
app.mount("/static", StaticFiles(directory="static"))
pdf_lock = Lock()


@app.exception_handler(httpx.HTTPError)
async def unavailable(request, exc):
    return JSONResponse(
        {
            "detail": "Ollama is unavailable or timed out. Start Ollama, check both models and retry."
        },
        503,
    )


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.post("/upload")
def upload(file: UploadFile):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Choose a .pdf file.")
    data = file.file.read(C.MAX_BYTES + 1)
    if len(data) > C.MAX_BYTES:
        raise HTTPException(413, "PDF exceeds the upload limit.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF.")
    try:
        with pdf_lock:
            pages = extract.extract_pages(data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    chunks = chunker.chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No usable chapter text.")
    with tempfile.TemporaryDirectory() as folder:
        try:
            with pdf_lock:
                found = figures.extract_figures(data, folder, chunks)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(
                422, "Could not read illustrations in this PDF."
            ) from exc
        items, iv = images.upload_catalog(data, found)
        key = store.save(chunks, rag.index(chunks), items, iv, folder)
    return dict(topicId=key, pages=len(pages), chunks=len(chunks))


def topic(key):
    if not re.fullmatch("[0-9a-f]{12}", key):
        raise HTTPException(400, "Invalid topicId.")
    try:
        obj = store.load(key)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if obj is None:
        raise HTTPException(404, "Unknown topic. Upload a PDF first.")
    return obj


class Chat(BaseModel):
    topicId: str
    question: str = Field(max_length=500)
    previousQuestion: str | None = Field(default=None, max_length=500)

    @field_validator("question")
    @classmethod
    def meaningful(cls, value):
        if not value.strip():
            raise ValueError("Enter a question.")
        return value.strip()


@app.post("/chat")
def chat(body: Chat):
    chunks, vectors, items, iv = topic(body.topicId)
    q = body.question
    previous = (body.previousQuestion or "").strip()
    technical = any("equation" in i for i in items)
    explain = bool(rag.FOLLOWUP.fullmatch(q))
    formula = bool(
        technical
        and equations.REQUEST.search(q)
        and not re.search(r"\b(why|derive|prove|explain|how)\b", q, re.I)
    )
    contextual = (
        formula and not equations.NUMBER.search(q) and not equations.keywords(q)
    )
    followup = explain or contextual
    if rag.ATTACK.search(q) or (followup and rag.ATTACK.search(previous)):
        return dict(
            answer=rag.REFUSE,
            image=None,
            sources=[],
            debug=dict(grounded=False, reason="instructions"),
        )
    if followup:
        if not previous or rag.FOLLOWUP.fullmatch(previous):
            return dict(
                answer="What would you like me to explain? Please name a topic from this chapter.",
                image=None,
                sources=[],
                debug=dict(grounded=False, reason="missing_subject"),
            )
        q = previous
    if formula:
        return equations.reply(equations.lookup(q, items), followup)
    if images.visual_request(q):
        return images.visual_reply(
            q, None if rag.ATTACK.search(previous) else previous, items, iv
        )
    if not re.search("[A-Za-z]", q):
        return dict(
            answer="Please ask in English.",
            image=None,
            sources=[],
            debug=dict(grounded=False, reason="language"),
        )
    qv = llm.embed([q], query=True)[0]
    hits = rag.retrieve(qv, chunks, vectors, q)
    equation = equations.lookup(q, items) if technical else None
    if equation and not any(equation["page"] in c["pages"] for c, _ in hits):
        equation = None
    discipline = None
    if technical:
        discipline = (
            "physics"
            if any(re.search(r"\bphysics\b", c["text"], re.I) for c in chunks)
            else "science"
        )
    result = rag.answer(q, hits, expand=explain, discipline=discipline)
    result["cosine"] = float((vectors @ qv).max())
    result["term_match"] = result["top_score"] > result["cosine"] + 1e-6
    result["followup"] = followup
    if equation and result["grounded"]:
        image = equation
        result["answer"] += "\n" + equations.reference(equation) + "."
    else:
        image = images.pick_image(q, qv, result, items, iv)
    return dict(
        image=image,
        answer=result.pop("answer"),
        sources=result.pop("sources"),
        debug=result,
    )


@app.get("/images/{topicId}")
def list_images(topicId: str):
    return topic(topicId)[2]


@app.get("/images/{topicId}/{filename}")
def figure_file(topicId: str, filename: str):
    if not re.fullmatch("[0-9a-f]{12}", topicId):
        raise HTTPException(400, "Invalid topicId.")
    if not re.fullmatch(r"pdf_[0-9]{4,}\.png", filename):
        raise HTTPException(404, "Unknown figure.")
    path = store.topic_path(topicId) / "figures" / filename
    if not path.is_file():
        raise HTTPException(404, "Unknown figure.")
    return FileResponse(path, media_type="image/png")


class UploadLimit:
    """Bound multipart spooling even for clients without Content-Length."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/upload":
            return await self.app(scope, receive, send)
        remaining = C.MAX_BYTES + 65536  # framing allowance, exact file cap in upload()

        async def limited():
            nonlocal remaining
            message = await receive()
            remaining -= len(message.get("body", b""))
            if remaining < 0:
                raise HTTPException(413, "PDF exceeds the upload limit.")
            return message

        await self.app(scope, limited, send)


app.add_middleware(UploadLimit)
