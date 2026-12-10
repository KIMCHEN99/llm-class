"""평가 실행.

  python eval/run_eval.py retrieval                 검색 방식 4개 비교 (LLM 없음, 12개 RAG 질문)
  python eval/run_eval.py pipeline --model qwen3:1.7b   개선 파이프라인 50문항
  python eval/run_eval.py rag-only --model qwen3:1.7b   비교군: 구조화 조회 없이 모든 질문을 검색+LLM으로

결과는 eval/results/<이름>.json 에 질문별로 저장된다.
"""

import argparse
import json
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from rag import retrieval  # noqa: E402
from rag.embeddings import embed, query_input  # noqa: E402
from rag.llm import stream_chat  # noqa: E402
from rag.pipeline import Session, verify  # noqa: E402

QUESTIONS = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
RESULTS = ROOT / "eval" / "results"


def compact(text):
    return re.sub(r"[\s,]", "", text)


def score(item, result, rag_only=False):
    text = result["text"]
    kind = item["type"]
    if kind in ("collection", "follow_up"):
        if rag_only:
            return f"{item['count']}종" in compact(text)
        return result.get("route") == "structured" and result.get("count") == item["count"]
    if kind == "card":
        ok_numbers = all(n.upper() in text.upper() for n in item["numbers"])
        if rag_only:
            return ok_numbers and (item["count"] > 0 or "찾지 못" in text)
        return result.get("count") == item["count"] and ok_numbers
    if kind == "release":
        return all(compact(c) in compact(text) for c in item["contains"])
    if kind == "rag":
        return all(compact(t) in compact(text) for t in item["required"])
    if kind == "none":
        return result.get("route") in ("refused", "rag-insufficient") or "근거가 부족" in text
    return False


def ollama_memory():
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=5) as response:
            return {m["name"]: round(m.get("size", 0) / 2**30, 2) for m in json.load(response)["models"]}
    except OSError:
        return {}


def run_pipeline(model, rag_only=False):
    sessions, rows = {}, []
    for item in QUESTIONS:
        session = sessions.setdefault(item.get("chain") or item["id"], Session(model=model))
        started = time.perf_counter()
        if rag_only:
            hits = session.search(item["q"])[:2]
            evidence = [{"title": h["doc"]["title"], "text": h["doc"]["text"]} for h in hits]
            text = re.sub(r"<think>.*?</think>", "", "".join(stream_chat(item["q"], evidence, model=model)), flags=re.S).strip()
            result = {"route": "rag-only", "text": text, "retrieved": [h["doc"]["id"] for h in hits]}
        else:
            result = session.ask(item["q"])
        result["seconds"] = round(time.perf_counter() - started, 3)
        ok = score(item, result, rag_only)
        rows.append({"id": item["id"], "type": item["type"], "question": item["q"], "correct": ok, "route": result.get("route"),
                     "intent": result.get("intent"), "filters": result.get("filters"), "count": result.get("count"), "gold_count": item.get("count"),
                     "retrieved": result.get("retrieved"), "gold_doc": item.get("doc"), "text": result["text"],
                     "model_text": result.get("model_text"), "seconds": result["seconds"],
                     "retrieval_seconds": result.get("retrieval_seconds"), "generation_seconds": result.get("generation_seconds")})
        print(f"{item['id']} {'O' if ok else 'X'} {result.get('route')} {result['seconds']}s  {item['q']}")
    return rows


def summarize(rows):
    by_type = {}
    for row in rows:
        by_type.setdefault(row["type"], []).append(row["correct"])
    rag = [r for r in rows if r["type"] == "rag"]
    gen = [r["generation_seconds"] for r in rows if r.get("generation_seconds")]
    return {
        "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 3),
        "correct": sum(r["correct"] for r in rows), "total": len(rows),
        "by_type": {k: f"{sum(v)}/{len(v)}" for k, v in by_type.items()},
        "rag_generated_and_verified": sum(r["route"] == "rag" for r in rag),
        "rag_fallback_to_source": sum(r["route"] == "rag-fallback" for r in rag),
        "median_seconds": round(statistics.median(r["seconds"] for r in rows), 3),
        "mean_seconds": round(statistics.mean(r["seconds"] for r in rows), 3),
        "median_generation_seconds": round(statistics.median(gen), 3) if gen else None,
    }


def run_retrieval():
    session = Session()
    items = [i for i in QUESTIONS if i["type"] == "rag"]
    out = {}
    for mode in ("baseline", "keyword", "vector", "hybrid"):
        ranks, times = [], []
        for item in items:
            started = time.perf_counter()
            if mode == "baseline":
                hits = retrieval.baseline(item["q"], session.docs, limit=len(session.docs))
            elif mode == "keyword":
                hits = retrieval.keyword(item["q"], session.docs, session.bm25, limit=len(session.docs))
            else:
                qvec = embed([query_input(item["q"])])[0]
                fn = retrieval.vector if mode == "vector" else retrieval.hybrid
                kwargs = {"qvec": qvec, "limit": len(session.docs)}
                hits = fn(item["q"], session.docs, session.ensure_vectors(), **kwargs) if mode == "vector" else \
                    fn(item["q"], session.docs, session.bm25, session.ensure_vectors(), **kwargs)
            times.append(time.perf_counter() - started)
            ids = [h["doc"]["id"] for h in hits]
            ranks.append(ids.index(item["doc"]) + 1 if item["doc"] in ids else None)
        n = len(items)
        out[mode] = {
            "recall@1": round(sum(r == 1 for r in ranks) / n, 3), "recall@3": round(sum(r is not None and r <= 3 for r in ranks) / n, 3),
            "mrr": round(sum(1 / r for r in ranks if r) / n, 3), "not_found": sum(r is None for r in ranks),
            "median_ms": round(statistics.median(times) * 1000, 1), "ranks": dict(zip([i["id"] for i in items], ranks)),
        }
        print(mode, {k: v for k, v in out[mode].items() if k != "ranks"})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["retrieval", "pipeline", "rag-only"])
    parser.add_argument("--model", default="qwen3:1.7b")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.experiment == "retrieval":
        payload = {"experiment": "retrieval", "questions": 12, "results": run_retrieval()}
        name = "retrieval"
    else:
        rows = run_pipeline(args.model, rag_only=args.experiment == "rag-only")
        payload = {"experiment": args.experiment, "model": args.model, "summary": summarize(rows), "ollama_memory_gib": ollama_memory(), "rows": rows}
        print(json.dumps(payload["summary"], ensure_ascii=False))
        name = f"{args.experiment}-{args.model.replace(':', '-')}"
    payload["ran_at"] = time.strftime("%Y-%m-%d %H:%M")
    (RESULTS / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
