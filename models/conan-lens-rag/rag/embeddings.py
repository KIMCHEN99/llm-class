"""임베딩: 문장을 768차원 벡터로 바꾼다 (Ollama의 embeddinggemma).

문서 벡터는 처음 한 번 계산해 data/index.json에 저장한다. 문서 내용이 바뀌면 hash가 달라져 다시 만든다.
"""

import hashlib
import json
import math
import urllib.request

from .data import DATA

OLLAMA = "http://127.0.0.1:11434"
EMBED_MODEL = "embeddinggemma:latest"
INDEX = DATA / "index.json"


def embed(texts, timeout=60):
    body = json.dumps({"model": EMBED_MODEL, "input": texts, "truncate": True}).encode()
    request = urllib.request.Request(OLLAMA + "/api/embed", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        vectors = json.load(response)["embeddings"]
    if len(vectors) != len(texts):
        raise RuntimeError("embedding count mismatch")
    return vectors


def document_input(doc):
    # EmbeddingGemma 권장 형식: 문서는 'title: ... | text: ...'
    return f"title: {doc['title']} | text: {doc['text']}\n{doc['keywords']}"


def query_input(question):
    return "task: search result | query: " + question


def corpus_hash(docs):
    return hashlib.sha256(json.dumps([document_input(d) for d in docs], ensure_ascii=False).encode()).hexdigest()


def load_or_build(docs):
    digest = corpus_hash(docs)
    if INDEX.exists():
        cached = json.loads(INDEX.read_text(encoding="utf-8"))
        if cached.get("hash") == digest and cached.get("model") == EMBED_MODEL:
            return cached["vectors"]
    vectors = dict(zip([d["id"] for d in docs], embed([document_input(d) for d in docs])))
    INDEX.write_text(json.dumps({"model": EMBED_MODEL, "hash": digest, "vectors": vectors}), encoding="utf-8")
    return vectors


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / max(math.sqrt(sum(x * x for x in a) * sum(y * y for y in b)), 1e-12)
