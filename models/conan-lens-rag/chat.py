"""터미널 챗봇. 수업 mini-rag/rag_chat.py와 같은 사용법을 유지했다.

  python chat.py                         대화 모드 (종료: '종료')
  python chat.py --question "질문"       질문 하나
  python chat.py --search-only           모델 호출 없이 경로와 검색 결과만
  python chat.py --model qwen3:4b        생성 모델 바꾸기
  python chat.py --retriever baseline    수업 mini-rag 검색 방식으로 비교
"""

import argparse
import sys
import urllib.error

from rag.pipeline import Session

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def show(result):
    route = {"structured": "구조화 조회(LLM 없음)", "rag": "RAG 생성 답변", "rag-fallback": "근거 원문(모델 답변이 검증 실패)",
             "rag-insufficient": "근거 없음", "refused": "범위 밖 질문"}.get(result["route"], result["route"])
    print(f"[{route} · 의도 {result['intent']} · 조건 {result.get('filters') or '-'}{' · 이전 조건 이어받음' if result.get('follow_up') else ''}]")
    if result["route"] != "rag":
        print(result["text"])
    for source in result.get("sources", []):
        print(f"  출처: {source['title']}" + (f" ({source['url']})" if source.get("url") else ""))
    ids = result.get("card_ids") or []
    if ids:
        print(f"  카드 {len(ids)}종: " + ", ".join(i.split("-")[-1] for i in ids[:12]) + (" …" if len(ids) > 12 else ""))
    print(f"  {result['seconds']}초")


def main():
    parser = argparse.ArgumentParser(description="Conan Lens RAG (수업 과제용 독립 실행판)")
    parser.add_argument("--question")
    parser.add_argument("--model")
    parser.add_argument("--retriever", default="hybrid", choices=["baseline", "keyword", "vector", "hybrid"])
    parser.add_argument("--search-only", action="store_true")
    args = parser.parse_args()
    session = Session(model=args.model, retriever=args.retriever)

    def handle(question):
        streamed = []

        def on_token(token):
            streamed.append(token)
            print(token, end="", flush=True)

        try:
            result = session.ask(question, on_token=on_token, generate=not args.search_only)
        except urllib.error.URLError:
            print("Ollama에 연결하지 못했어요. 'ollama serve'가 켜져 있는지, 모델을 받았는지 확인하세요 (README의 문제 해결).")
            return False
        if streamed:
            print()
            if result["route"] != "rag":
                print("  ↑ 모델 답변은 검증을 통과하지 못해 아래 내용으로 대체합니다.")
        show(result)
        return True

    if args.question:
        return 0 if handle(args.question) else 1
    print("Conan Lens RAG · 종료하려면 '종료'")
    while True:
        try:
            question = input("\n질문: ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if question in {"종료", "exit", "quit"}:
            return 0
        if question:
            handle(question)


if __name__ == "__main__":
    raise SystemExit(main())
