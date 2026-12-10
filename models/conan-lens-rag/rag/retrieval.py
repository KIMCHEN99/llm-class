"""문서 검색: 수업 mini-rag 방식(baseline) / 키워드(BM25) / 벡터 / 하이브리드를 같은 문서로 비교한다."""

import math
import re
import unicodedata

from .embeddings import cosine, query_input, embed

STOP = {"코난", "tcg", "공식", "규칙", "카드", "알려줘", "알려", "줘", "뭐야", "어떻게", "있어", "있나요", "해줘", "각각", "the", "is"}
# 한국어 조사·어미를 떼어 '규칙에서'와 '규칙'을 같은 단어로 본다 (긴 것부터).
PARTICLES = ("에서는", "에서", "으로", "에게", "까지", "부터", "이야", "인가요", "은", "는", "이", "가", "을", "를", "의", "에", "로", "과", "와", "도", "만")


def strip_particle(word):
    if re.fullmatch(r"[가-힣]+", word) and len(word) > 2:
        for particle in PARTICLES:
            if word.endswith(particle) and len(word) - len(particle) >= 2:
                return word[: -len(particle)]
    return word


def mini_rag_normalize(text):
    """수업 mini-rag/retriever.py의 normalize를 그대로 옮겼다."""
    return re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", text).casefold())


def baseline(question, docs, limit=2):
    """수업 mini-rag/retriever.py의 retrieve: 문서 키워드가 질문 문자열에 포함된 개수로 순위를 매긴다."""
    q = mini_rag_normalize(question)
    matches = []
    for doc in docs:
        keywords = doc["keywords"].split()
        hit = [k for k in keywords if mini_rag_normalize(k) and mini_rag_normalize(k) in q]
        if hit:
            matches.append((len(hit), doc))
    matches.sort(key=lambda row: row[0], reverse=True)  # 안정 정렬: 동점이면 원래 순서
    return [{"doc": doc, "score": float(score)} for score, doc in matches[:limit]]


def terms(text):
    """한국어는 띄어쓰기 단위 + 2글자 조각(bigram)을, 일본어·한자는 2글자 조각을 쓴다.
    '승리조건'과 '승리 조건'처럼 띄어쓰기가 달라도 '승리'라는 조각이 겹친다."""
    text = unicodedata.normalize("NFKC", text).casefold()
    words = [strip_particle(w) for w in re.findall(r"[\w\-]+", text)]
    words = [w for w in words if w not in STOP]
    grams = []
    for word in words:
        if re.search(r"[가-힣぀-ヿ一-鿿]", word) and len(word) > 2:
            grams += [word[i:i + 2] for i in range(len(word) - 1)]
    return words + grams


class BM25:
    def __init__(self, docs, k1=1.4, b=0.6):
        self.docs = docs
        self.k1, self.b = k1, b
        self.tokens = [terms(f"{d['title']} {d['title']} {d['keywords']} {d['text']}") for d in docs]
        self.avg = sum(map(len, self.tokens)) / len(self.tokens)
        df = {}
        for row in self.tokens:
            for term in set(row):
                df[term] = df.get(term, 0) + 1
        n = len(docs)
        self.idf = {term: math.log(1 + (n - count + 0.5) / (count + 0.5)) for term, count in df.items()}

    def scores(self, question):
        query = set(terms(question))
        out = []
        for doc, row in zip(self.docs, self.tokens):
            score = 0.0
            for term in query:
                tf = row.count(term)
                if tf:
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * len(row) / self.avg))
            out.append(score)
        return out


def keyword(question, docs, bm25, limit=3, product=None):
    rows = [{"doc": d, "score": s} for d, s in zip(docs, bm25.scores(question)) if s > 0 and (not product or d["product"] in (None, product))]
    return sorted(rows, key=lambda r: r["score"], reverse=True)[:limit]


def vector(question, docs, vectors, limit=3, product=None, qvec=None):
    qvec = qvec or embed([query_input(question)])[0]
    rows = [{"doc": d, "score": cosine(qvec, vectors[d["id"]])} for d in docs if not product or d["product"] in (None, product)]
    return sorted(rows, key=lambda r: r["score"], reverse=True)[:limit]


def hybrid(question, docs, bm25, vectors, limit=3, product=None, qvec=None, rerank=True):
    """Reciprocal Rank Fusion: 1/(60+순위)를 두 검색 결과에서 더한다. 점수의 단위가 달라도 순위만으로 합칠 수 있다.
    product가 있으면 그 상품 문서와 공통 규칙 문서만 남긴다(Metadata Filtering)."""
    k = 60
    kw = keyword(question, docs, bm25, limit=len(docs), product=product)
    vc = vector(question, docs, vectors, limit=len(docs), product=product, qvec=qvec)
    fused = {}
    for ranked, weight in ((kw, 1.0), (vc, 1.0)):
        for rank, row in enumerate(ranked):
            fused.setdefault(row["doc"]["id"], {"doc": row["doc"], "score": 0.0, "keyword": 0.0, "vector": 0.0})
            fused[row["doc"]["id"]]["score"] += weight / (k + rank + 1)
    for row in kw:
        fused[row["doc"]["id"]]["keyword"] = row["score"]
    for row in vc:
        fused[row["doc"]["id"]]["vector"] = row["score"]
    rows = list(fused.values())
    if rerank:
        # 간단한 재순위: 제목 조각이 질문과 겹칠수록, 키워드 점수가 0이면서 벡터만 높은 문서는 낮게.
        q = set(terms(question))
        for row in rows:
            title = set(terms(row["doc"]["title"]))
            row["score"] += 0.004 * len(q & title) - (0.006 if row["keyword"] == 0 else 0)
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows[:limit]
