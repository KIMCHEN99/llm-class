[← 수업 노트 홈](../README.md) · [LSTM 복습](lstm.md)

# BERT · 질문 전체를 읽고 알맞은 창구를 고른다

## 비유로 먼저

학교 안내 데스크를 떠올리자. 학생이 질문하면 직원은 **도서관 · 장학금 · 수강신청** 중 어느 창구로 보낼지 정한다.

RNN·LSTM은 단어를 왼쪽부터 하나씩 읽었다. BERT는 **문장 전체를 한 번에 펼쳐 놓고**, 단어끼리 서로 쳐다보게 한다. ‘장학금은 언제 받을 수 있나요?’에서 ‘언제’, ‘받을’만 보면 창구를 모른다. ‘장학금’을 같이 봐야 정할 수 있다. 이렇게 **중요한 단어를 더 많이 쳐다보는 계산**이 Attention이다.

![원본 BERT의 토큰 입력, 인코더 블록, 분류층 크기](../assets/bert-flow.svg)

## 1단계 · 질문을 번호로 바꾸는 설정

```python
inputs = tokenizer(
    texts,               # 연습용 질문 12개 (창구별 4개씩)
    padding=True,        # 짧은 질문 뒤를 빈칸으로 채워 길이를 맞춤
    truncation=True,     # 너무 길면 자름
    max_length=64,       # 최대 64조각까지
    return_tensors="pt"  # PyTorch가 계산할 수 있는 모양으로
)
```

결과는 두 가지다.

- `input_ids`: 조각마다 붙은 번호
- `attention_mask`: 진짜 글자면 1, 길이 맞추려고 채운 빈칸이면 0 ("빈칸은 쳐다보지 마")

원본을 실행했을 때 가장 긴 질문이 19조각이라 12개 질문 전체는 `(12, 19)` 모양이 됐다. BERT는 조각마다 768개의 특징 숫자를 만든다.

## 2단계 · Attention = 누구를 얼마나 쳐다볼까

```math
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
```

기호가 많아 보이지만 도서관에서 책 찾는 일과 같다.

| 기호 | 비유 |
| --- | --- |
| $Q$ (질문) | 내가 찾는 것: "장학금 관련된 거" |
| $K$ (책 제목) | 각 단어가 "나는 이런 단어야" 하고 붙인 이름표 |
| $QK^\top/\sqrt{d_k}$ | 내 질문과 이름표가 얼마나 맞는지 점수 |
| $M$ | 빈칸(패딩)은 점수를 아주 낮게 해서 안 보이게 함 |
| softmax | 점수를 합이 1인 비율로 바꿈 |
| $V$ (책 내용) | 비율만큼 각 단어의 내용을 가져와 섞음 |

작은 예시: 두 단어를 `0.75`, `0.25` 비율로 쳐다보고, 두 단어 내용이 `8`, `4`라면 → `0.75×8 + 0.25×4 = 7`. 진짜 BERT에서는 숫자 하나가 아니라 숫자 묶음으로 같은 계산을 한다. 이 계산은 모두 `model(**inputs)` 한 줄 안에서 일어난다. ([인코더 구현과 수식 대응](../models/bert/README.md#3-bert-안에서는-어떤-계산을-할까))

## 3단계 · 학습: 틀린 만큼 고치기

```python
outputs = model(**inputs, labels=labels)   # 창구 점수 계산 + 정답과 비교해 벌점
loss = outputs.loss                         # 벌점 (평균)
loss.backward()                             # 어느 숫자 때문에 틀렸는지 거꾸로 계산
optimizer.step()                            # 그 숫자들을 조금 고침
```

`labels`는 정답 창구 번호다. 도서관 질문 4개는 0, 장학금 4개는 1, 수강신청 4개는 2.

> [!NOTE]
> BERT는 원래 `나는 [MASK] 먹었다`처럼 **가린 단어 맞히기**로 미리 공부했다(사전학습). 이 실습은 그 위에 **문장 전체 → 창구 하나** 고르기를 조금 더 가르친 것이다.

## 4단계 · 새 질문 분류하기

```python
outputs = model(**test_input)                       # 창구 3개 점수
pred = torch.argmax(outputs.logits, dim=1).item()   # 제일 큰 점수의 자리 번호
classes = ["도서관", "장학금", "수강신청"]
```

점수가 `[-0.2, 1.3, 0.1]`이면 제일 큰 1.3이 **1번 자리** → `classes[1]` = **장학금**. (읽는 법을 보여 주려고 만든 예시 점수다. 실제 결과는 [실행 결과](../models/bert/experiments.md)에 있다.)

<details>
<summary><strong>스스로 확인 · 질문 하나를 넣으면 logits 모양은?</strong></summary>

`(1, 3)`이다. 질문 1개, 창구 3개.

</details>

[원본 코드 전체](../models/bert/source-walkthrough.md) · [다음 · GPT 끝말잇기 →](gpt.md)
