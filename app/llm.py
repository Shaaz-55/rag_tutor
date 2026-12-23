import re
import hashlib
import httpx
import numpy as np
from . import config as C


def request(endpoint, body, timeout):
    response = httpx.post(
        C.OLLAMA_URL + "/api/" + endpoint, json=body, timeout=timeout, trust_env=False
    )
    response.raise_for_status()
    return response.json()


def embed(texts, query=False):
    if C.FAKE_MODELS:
        matrix = np.zeros((len(texts), 256), dtype="float32")
        for row, text in zip(matrix, texts):
            for word in re.findall(r"\w{3,}", text.lower()):
                row[hashlib.sha256(word.encode()).digest()[0]] += 1
    else:
        prefix = "search_query: " if query else "search_document: "
        rows = []
        for i in range(0, len(texts), 16):
            rows.extend(
                request(
                    "embed",
                    dict(
                        model=C.EMBED_MODEL,
                        input=[prefix + t for t in texts[i : i + 16]],
                    ),
                    120,
                )["embeddings"]
            )
        matrix = np.asarray(rows, dtype="float32")
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def chat(system, user):
    if C.FAKE_MODELS:
        return "[fake-llm] " + user[:150]
    return request(
        "chat",
        dict(
            model=C.CHAT_MODEL,
            stream=False,
            options=dict(temperature=0, num_ctx=4096, num_predict=180, seed=42),
            messages=[
                dict(role="system", content=system),
                dict(role="user", content=user),
            ],
        ),
        180,
    )["message"]["content"].strip()
