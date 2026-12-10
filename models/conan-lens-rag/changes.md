[프로젝트 홈](../../README.md) / [Conan Lens RAG](README.md) / **수정 전후 코드**

# 무엇을 바꿨나

기존 흐름은 `질문 → 키워드 검색 → LLM` 한 줄이었다. 개선판은 **질문을 먼저 읽고 어디로 보낼지 정한다.**

```text
                     ┌─ 카드 번호 (B01006P)          → structured.card_answer      ┐
질문 → analyze() ────┼─ 캐릭터·상품·레어도·보유 조건 → structured.collection_answer ├─ LLM 없이 데이터에서 계산
  (조건 추출 +        ├─ 발매일·가격                  → structured.release_answer   ┘
   이전 대화 조건)    ├─ 범위 밖 / 프롬프트 공격       → 거절
                     └─ 규칙·상품 설명               → hybrid 검색 → LLM → verify() ─┬ 통과: 생성 답변
                                                                                     └ 실패: 근거 원문
```

## 1. 질문 분석과 의도 분류 (`rag/intent.py`) — 새로 추가

```python
query.character = find_character(text, characters)        # '하이바라', '灰原哀', 'haibara' → haibara
code = re.search(r"(?<![a-z0-9])ct-(?:exp|p|d)\d+(?![0-9])", text)   # CT-P11에서 → CT-P11 (한글 조사가 붙어도)
for rarity in RARITIES:                                     # SEC, MRP, SRP ... 긴 이름부터
    if re.search(r"(^|[^a-z])" + rarity.lower() + r"($|[^a-z])", text): ...
if re.search(r"못 ?모은|미보유|없는 카드|모으지 못", text): query.ownership = "missing"
```

**왜**: 기존에는 질문 전체를 키워드와 비교만 했다. 카드 수집 질문은 대부분 "누구의, 어느 상품의, 어떤 레어도의, 보유했는지"라는 **조건 조합**이다. 조건을 먼저 뽑아야 정확히 거를 수 있다.

**고친 실수 하나**: 처음에는 `\bct-p11\b`를 썼는데, Python에서 한글도 단어 문자라서 `CT-P11에서`의 `1`과 `에` 사이에 경계가 없다. 그래서 상품 코드를 못 읽고, 이전 질문의 캐릭터를 이어받는 버그가 났다. 영숫자만 경계로 보는 `(?<![a-z0-9])`로 바꿨다.

## 2. 대화 문맥 유지 — 새로 추가

```python
# 기존: retrieve(question)  ← 질문 하나만 본다
# 개선:
if previous and (query.follow_up or not (query.character or query.product or query.numbers)):
    if query.rarity or query.parallel is not None or query.ownership or query.follow_up:
        for key in ("character", "product", "rarity", "parallel", "ownership"):
            if getattr(query, key) is None:
                setattr(query, key, getattr(previous, key))   # 빠진 조건은 직전 질문에서
```

"그중 SRP만"에는 캐릭터가 없다. 직전 조건 `{haibara, missing}`에 `SRP`만 더해 `{haibara, SRP, missing}`이 된다. 새 캐릭터를 말하면 이어받지 않는다(주제 전환).

## 3. 구조화 조회 (`rag/structured.py`) — 새로 추가

```python
def filter_cards(knowledge, query):
    for card in knowledge.cards:
        if query.character and query.character not in card["characters"]: continue
        if query.rarity and card["rarity"].upper() != query.rarity:       continue
        quantity = knowledge.owned.get(card["id"], 0)
        if query.ownership == "missing" and quantity > 0:                 continue
        ...
```

**왜**: LLM은 "55종 중 27종"을 *계산*하지 않고 *그럴듯하게 생성*한다. 숫자가 답인 질문은 필터와 `len()`이 정확하다. LLM을 아예 부르지 않으므로 응답도 1ms 수준이다. 발매 질문은 오늘 날짜와 비교해 `출시 예정 / 발매됨`을 코드가 나눈다(기존에는 모델이 이미 나온 상품까지 '다음 상품'으로 말한 적이 있다).

## 4. 검색: 키워드 포함 → BM25 + 벡터 하이브리드 (`rag/retrieval.py`)

| | 기존 `retrieve()` | 개선 |
| --- | --- | --- |
| 단어 단위 | 사람이 적은 키워드 문자열 | 문서 전체를 단어 + 2글자 조각으로 나눔, 조사 제거(`규칙에서`→`규칙`) |
| 점수 | 일치 키워드 개수 | BM25 (드문 단어일수록 가중치 ↑, 문서 길이 보정) |
| 의미 검색 | 없음 | EmbeddingGemma 768차원 벡터의 코사인 유사도 |
| 합치기 | — | Reciprocal Rank Fusion: `1/(60+순위)`를 두 결과에서 더함 |
| 거르기 | — | 상품 코드가 있으면 그 상품 문서와 공통 규칙만(Metadata Filtering), 의미 유사도 0.30 미만 제거 |

```python
def hybrid(question, docs, bm25, vectors, ...):
    for ranked in (keyword(...), vector(...)):
        for rank, row in enumerate(ranked):
            fused[row["doc"]["id"]]["score"] += 1 / (60 + rank + 1)
```

**왜 RRF**: BM25 점수(0~15)와 코사인(0~1)은 단위가 달라 그냥 더할 수 없다. 순위만 쓰면 단위 문제가 사라진다.

**0.30 문턱을 둔 이유**: 2글자 조각은 `케이크`와 `케이스`처럼 우연히 겹친다. "딸기 케이크" 질문이 슬리브 상품 문서를 키워드 5점으로 찾았지만 의미 유사도는 0.07이었다.

## 5. 답변 검증 (`rag/pipeline.py`의 `verify`) — 새로 추가

```python
def verify(answer, doc):
    compact = re.sub(r"\s+", "", answer)
    missing = [t for t in doc["required_terms"] if re.sub(r"\s+", "", t) not in compact]
    return not missing, missing
```

승리 조건 문서의 필수 단어는 `증거`, `사건 해결`, `패배`다. 실제로 qwen3:1.7b가 "사건 해결을 완료하고 **리무브 영역에 카드가 없는 경우** 승리한다"처럼 패배 조건을 승리 조건에 섞었는데, `증거`가 빠져 검증에서 걸렸다. 걸리면 모델 답 대신 **근거 원문**을 보여 주고, 화면에 그 사실을 표시한다. 틀린 답을 그럴듯하게 보여 주는 것보다 정확한 원문이 낫다고 판단했다.

**한계**: 필수 단어 포함 여부만 본다. 단어는 다 있는데 관계가 틀린 문장("증거가 없으면 승리")은 통과할 수 있다.

## 6. 그대로 둔 것

- system 메시지로 역할을 주고, 근거를 JSON으로 함께 보내는 방식(기존 `generate_answer`와 같다).
- 로컬 Ollama + Qwen3. 유료 API 키가 필요 없다.
- `--search-only`, `--question` 같은 CLI 사용법.
