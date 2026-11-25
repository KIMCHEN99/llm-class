[← 수업 노트 홈](../README.md) · [LSTM 복습](lstm.md)

# BERT · 질문 전체를 읽고 주제 번호를 고른다

수업에서 Attention을 **지금 필요한 정보에 더 높은 가중치를 주는 계산**으로 질문했다. 예를 들어 ‘장학금은 언제 받을 수 있나요?’에서는 ‘언제’와 ‘받을’만으로 주제를 정하기 어렵다. ‘장학금’과 다른 단어의 관계를 함께 읽어 주제를 판단한다.

![원본 BERT의 토큰 입력, 인코더 블록, 분류층 크기](../assets/bert-flow.svg)

## 1. 입력 설정의 각 줄이 하는 일

```python
inputs = tokenizer(
    texts,
    padding=True,
    truncation=True,
    max_length=64,
    return_tensors="pt"
)
```

| 코드 | 쉬운 뜻 |
| --- | --- |
| `texts` | 원본의 학습 질문 12개를 전달한다. |
| `padding=True` | 한 묶음에서 가장 긴 질문 길이에 맞춰 짧은 질문의 빈 칸을 채운다. |
| `truncation=True`, `max_length=64` | 64개 토큰을 넘으면 자른다. 원본을 실행했을 때 실제로 가장 긴 질문은 19개였다. |
| `return_tensors="pt"` | ID와 마스크를 PyTorch 텐서로 받는다. |

토큰화 결과인 `input_ids`에는 숫자 이름표, `attention_mask`에는 실제 토큰이면 1, 패딩이면 0이 들어간다. 학습 질문 12개는 **(12,19)**였다. BERT는 토큰·위치·문장 구분 임베딩을 더해 토큰마다 768개의 숫자를 만든다.

## 2. Attention은 다른 위치에서 가져올 양을 구한다

```math
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
```

| 수식 | 각 항을 읽는 방법 |
| --- | --- |
| $Q$ | 지금 위치에서 무엇을 찾는지 표현한다. |
| $K$ | 참고 후보가 어떤 특징을 가졌는지 표현한다. |
| $QK^\top/\sqrt{d_k}$ | 지금 위치와 각각의 참고 후보 사이 점수를 계산한다. |
| $M$ | 패딩을 참고 대상에서 제외한다. |
| $\operatorname{softmax}(\ldots)V$ | 점수를 합이 1인 비율로 바꿔 각 후보의 정보 V를 그 비율만큼 더한다. |

예로 비율이 `[0.75, 0.25]`이고 가져올 값이 `[8, 4]`이면 **`0.75×8 + 0.25×4 = 7`**이다. 실제 BERT의 V는 여러 숫자를 가진 벡터다. 이 내부 계산은 노트북의 `model(**inputs)` 호출에서 실행된다. [인코더 구현과 수식 대응](../models/bert/README.md#3-bert-안에서는-어떤-계산을-할까)

## 3. 분류 점수에서 정답을 고른다

```python
outputs = model(**inputs, labels=labels)     # 학습 중 주제 점수와 평균 손실 계산
loss = outputs.loss                           # 정답 라벨의 점수로 채점한 결과
loss.backward()                              # 각 가중치가 손실에 주는 영향 계산
optimizer.step()                             # 가중치 갱신
```

사전학습 때 배운 **MLM**에서는 `나는 [MASK] 먹었다`처럼 가린 **토큰**을 맞힌다. 이 실습의 추가 학습은 질문 전체에 정답 **주제** 하나를 붙인다. `labels`가 `[0, …, 1, …, 2]`인 이유다.

```python
outputs = model(**test_input)
pred = torch.argmax(outputs.logits, dim=1).item()
classes = ["도서관", "장학금", "수강신청"]
```

점수가 `[−0.2, 1.3, 0.1]`이라면 가장 큰 자리는 **1번**, 따라서 `classes[1]`은 **장학금**이다. 이것은 읽는 방법을 보여 주는 예시 점수다. [실제 분류 결과](../models/bert/experiments.md)

<details>
<summary><strong>혼자 확인하기 · 질문 하나를 넣으면 logits의 크기는?</strong></summary>

**(1,3)**이다. 앞의 1은 질문 한 개, 뒤의 3은 주제 세 개를 나타낸다.

</details>

[원본 코드 전체](../models/bert/source-walkthrough.md) · [다음 · GPT 생성과 Transformer 블록 →](gpt.md)
