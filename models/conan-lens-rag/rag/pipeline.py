"""전체 흐름: 질문 분석 → (구조화 조회 | 하이브리드 검색 + LLM) → 근거 검증 → 답변.

                ┌─ card / collection / release ─→ structured.py (정확한 계산, LLM 없음)
질문 → intent ──┤
                └─ knowledge ─→ hybrid 검색 → LLM 생성 → 근거 검증 ─┬─ 통과: 생성 답변
                                                                    └─ 실패: 근거 원문
"""

import re
import time

from . import retrieval, structured
from .data import documents, load
from .embeddings import load_or_build, query_input, embed
from .intent import analyze
from .llm import stream_chat

INSUFFICIENT = "확인할 수 있는 근거가 부족해요. 카드 번호, 상품 코드, 규칙 항목을 넣어 다시 질문해 주세요."


class Session:
    """대화 하나. 직전 질문의 조건을 기억해 '그중 SRP만' 같은 후속 질문에 쓴다."""

    def __init__(self, model=None, retriever="hybrid"):
        self.knowledge = load()
        self.docs = documents(self.knowledge)
        self.bm25 = retrieval.BM25(self.docs)
        self.vectors = None
        self.model = model
        self.retriever = retriever
        self.previous = None

    def ensure_vectors(self):
        if self.vectors is None:
            self.vectors = load_or_build(self.docs)
        return self.vectors

    def search(self, question, product=None, mode=None):
        mode = mode or self.retriever
        if mode == "baseline":
            return retrieval.baseline(question, self.docs)
        if mode == "keyword":
            return retrieval.keyword(question, self.docs, self.bm25, product=product)
        qvec = embed([query_input(question)])[0]
        if mode == "vector":
            return retrieval.vector(question, self.docs, self.ensure_vectors(), product=product, qvec=qvec)
        return retrieval.hybrid(question, self.docs, self.bm25, self.ensure_vectors(), product=product, qvec=qvec)

    def ask(self, question, on_token=None, generate=True):
        started = time.perf_counter()
        query = analyze(question, self.knowledge.characters, self.previous)
        result = {"question": question, "intent": query.intent, "filters": query.filters(), "follow_up": query.follow_up}

        if query.intent == "out_of_scope":
            result.update(route="refused", text=INSUFFICIENT, sources=[])
        elif query.intent == "card":
            result.update(structured.card_answer(self.knowledge, query))
        elif query.intent == "collection":
            result.update(structured.collection_answer(self.knowledge, query))
        elif query.intent == "release":
            result.update(structured.release_answer(self.knowledge, query))
        else:
            result.update(self._rag(question, query, on_token, generate))

        if query.intent == "collection":
            self.previous = query  # 다음 후속 질문이 이어받을 조건
        result["seconds"] = round(time.perf_counter() - started, 3)
        return result

    def _rag(self, question, query, on_token, generate):
        t0 = time.perf_counter()
        rows = self.search(question, product=query.product)
        retrieval_seconds = time.perf_counter() - t0
        # 관련성 문턱: 하이브리드/벡터 검색은 의미 유사도가 0.30 미만인 문서를 버린다.
        # (2글자 조각 검색은 '케이크'와 '케이스'처럼 우연히 겹칠 수 있어, 의미가 전혀 다른 문서를 걸러야 한다.)
        if self.retriever in ("hybrid", "vector"):
            rows = [r for r in rows if r.get("vector", r["score"]) >= 0.30]
        rows = rows[:2]
        sources = [{"id": r["doc"]["id"], "title": r["doc"]["title"], "url": r["doc"]["source_url"], "text": r["doc"]["text"]} for r in rows]
        base = {"route": "rag", "sources": sources, "retrieved": [r["doc"]["id"] for r in rows], "retrieval_seconds": round(retrieval_seconds, 3)}
        if not rows:
            return {**base, "route": "rag-insufficient", "text": INSUFFICIENT}
        if not generate:
            return {**base, "text": " ".join(s["text"] for s in sources)}
        t1 = time.perf_counter()
        text = ""
        for piece in stream_chat(question, [{"title": s["title"], "text": s["text"]} for s in sources], model=self.model):
            text += piece
            if on_token:
                on_token(piece)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        generation_seconds = round(time.perf_counter() - t1, 3)
        if "근거가 부족" in text:
            return {**base, "route": "rag-insufficient", "text": INSUFFICIENT, "generation_seconds": generation_seconds}
        ok, missing = verify(text, rows[0]["doc"])
        if not ok:
            # 모델 답변이 근거의 핵심 단어를 빠뜨렸다 → 근거 원문을 대신 보여 준다.
            return {**base, "route": "rag-fallback", "text": rows[0]["doc"]["text"], "model_text": text, "missing_terms": missing,
                    "generation_seconds": generation_seconds}
        return {**base, "text": text, "generation_seconds": generation_seconds}


def verify(answer, doc):
    """근거 검증: 최상위 근거 문서의 필수 단어(required_terms)가 답변에 모두 들어 있어야 통과한다.
    예) 승리 조건 문서는 '증거', '사건 해결', '패배'. 승리와 패배를 섞은 답은 보통 이 중 하나를 빠뜨린다."""
    compact = re.sub(r"\s+", "", answer)
    missing = [term for term in doc.get("required_terms") or [] if re.sub(r"\s+", "", term) not in compact]
    return not missing, missing
