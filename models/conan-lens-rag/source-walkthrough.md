[프로젝트 홈](../../README.md) / [Conan Lens RAG](README.md) / **기존 RAG 실습 코드 읽기**

# 기존 RAG 실습 코드는 어떻게 움직였나

비교 대상은 수업 RAG 실습에서 만든 **`mini-rag`** (`rag-api-setup/mini-rag`, 4개 파일)이다. 수업 자료 `OSI 7계층 학습과 RAG 실습.pdf`의 네트워크 점검 내용을 문서로 넣고, 질문하면 문서를 찾아 로컬 Qwen3에 함께 보내는 터미널 챗봇이다.

```text
질문 ─→ retrieve() : 문서 키워드가 질문에 들어 있나? ─→ 일치 수가 많은 문서 2개
                                                     ↓
                     generate_answer() : {질문, 문서 본문}을 JSON으로 만들어 LLM에 전달 ─→ 답변
```

## 1. `knowledge.py` — 역할과 문서

```python
ROLE = {"name": "내 네트워크 점검 노트",
        "instructions": ("... 제공된 점검 자료를 근거로 쉬운 한국어로 답해. ..."
                         "자료에 없는 명령, 설정값, 점검 결과를 만들어내지 마. ...")}

DOCUMENTS = [
    {"id": "dns-01",
     "title": "IP 접속은 되지만 도메인으로 접속이 안 될 때",
     "keywords": ["DNS", "도메인", "이름 해석", "주소로만 접속", "IP로는 접속", "사이트 이름"],
     "content": "IP 접속은 되는데 도메인만 실패한다면 ..."},
    ...  # nginx-03, ec2-02, tls-04
]
```

- 문서 하나 = `id`, `title`, **사람이 직접 적은 `keywords`**, `content`.
- `instructions`는 system 메시지로 간다. "자료에 없는 내용을 만들지 마"라는 규칙은 **모델에게 부탁하는 것**일 뿐, 지켰는지 확인하는 코드는 없다.

## 2. `retriever.py` — 검색

```python
def normalize(text):
    # NFKC로 전각/반각을 맞추고, casefold로 대소문자를 없애고, 글자·숫자 이외를 모두 지운다.
    return re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", text).casefold())

def retrieve(question, limit=2):
    normalized_question = normalize(question)
    matches = []
    for document in DOCUMENTS:
        matched_keywords = [keyword for keyword in document["keywords"]
                            if normalize(keyword) and normalize(keyword) in normalized_question]   # ← 부분 문자열 포함 여부
        if matched_keywords:
            matches.append({"document": document, "matched_keywords": matched_keywords,
                            "score": len(matched_keywords)})                                    # ← 점수 = 일치 키워드 개수
    matches.sort(key=lambda match: match["score"], reverse=True)
    return matches[:limit]
```

| 단계 | 하는 일 | 예: "Nginx에서 502가 떠요" |
| --- | --- | --- |
| `normalize` | 띄어쓰기·기호 제거, 소문자 | `nginx에서502가떠요` |
| 키워드 포함 검사 | `"502" in ...`, `"nginx" in ...` | `502`, `nginx` 일치 |
| 점수 | 일치한 키워드 수 | nginx-03 = 2점 |
| 정렬 | 점수 높은 순 2개 | `[nginx-03]` |

**좋은 점**: 빠르고(문서 4개 기준 1ms 미만), 결과를 사람이 설명할 수 있다. 키워드가 없으면 모델을 부르지 않아 엉뚱한 답을 줄인다.

## 3. `rag_chat.py` — 답변 생성

```python
data = json.dumps({"question": question, "documents": documents}, ensure_ascii=False)
response = client.chat.completions.create(
    model=model, temperature=0.1, max_tokens=512,
    messages=[{"role": "system", "content": ROLE["instructions"]},
              {"role": "user", "content": data}])
return (response.choices[0].message.content or "").strip()
```

- 검색된 문서 본문을 질문과 함께 JSON으로 보낸다. **이것이 RAG의 "증강(Augmented)"** 부분이다. 모델은 학습 때 본 적 없는 내 자료를 입력(컨텍스트)으로 받는다.
- `model_api.py`는 OpenAI 호환 SDK로 로컬 Ollama(`http://127.0.0.1:11434/v1`, `qwen3:latest`) 또는 Groq를 부른다.

## 4. 카드 수집 질문에 그대로 쓰면 생기는 문제

같은 방식을 Conan Lens 데이터에 옮겨 확인했다(`rag/retrieval.py`의 `baseline()`이 위 `retrieve()`와 같은 계산이다).

| 질문 | 기존 방식에서 일어나는 일 | 이유 |
| --- | --- | --- |
| 내가 아직 모으지 못한 하이바라 카드는 몇 종류야? | 답할 문서가 없다 | 2,462장 카드와 보유 수량은 '문서'가 아니라 **표(데이터)**다. 개수는 검색이 아니라 계산해야 한다 |
| 그중 SRP만 보여줘 | 앞 질문의 '하이바라'가 사라진다 | 질문 하나씩 독립적으로 처리한다(대화 문맥 없음) |
| CT-P11에서 출시된 SEC 카드 | 상품 문서나 발매 문서를 찾는다 | '출시'라는 단어가 키워드에 걸린다. 질문의 **조건**(상품, 레어도)을 읽지 않는다 |
| 승리 조건을 알려줘 | 문서는 맞게 찾지만, 작은 모델이 승리와 패배 조건을 섞어 답하기도 한다 | 생성 결과를 근거와 대조하는 단계가 없다 |
| 승리조건 / 어떻게 이겨? | 키워드 목록에 그 표현이 없으면 못 찾는다 | 의미가 같아도 글자가 다르면 0점 (키워드를 계속 추가해야 함) |

이 표의 1~3행을 해결하는 것이 개선의 핵심이고, 4~5행이 검색·검증 개선이다. 실제 측정은 [실험 기록](experiments.md)에 있다.
