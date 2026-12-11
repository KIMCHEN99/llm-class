[← 수업 노트 홈](../README.md) · [토큰과 벌점부터 다시 보기](start.md)

# GPT · 끝말잇기처럼 다음 말을 하나씩 이어 붙인다

## 비유로 먼저

GPT가 하는 일은 딱 하나다. **"지금까지 나온 말 다음에 올 말은 뭘까?"** 를 맞히는 것. 하나를 고르면 그걸 뒤에 붙이고, 또 다음 말을 고른다.

```text
[나는, 오늘]           → '학교에' 고름
[나는, 오늘, 학교에]     → '갔다' 고름
[나는, 오늘, 학교에, 갔다]
```

개념만 코드로 적으면 이렇다. (설명용 코드다. 실제 모델은 더 빠르게 계산하는 장치가 붙어 있다.)

```python
for _ in range(number_of_new_tokens):
    scores = model(ids).logits[:, -1, :]  # 맨 끝 자리에서 "다음 말" 후보 점수
    next_id = choose(scores)              # 점수를 보고 하나 고르기
    ids = concatenate(ids, next_id)       # 뒤에 붙이기 → 다음 바퀴의 입력
```

## 1. 공부할 때는 미래를 가린다

공부(학습)할 때는 문장 전체를 한 번에 넣고, 자리마다 "바로 다음 말"을 맞히게 한다. ([시작 노트](start.md)의 한 칸 밀기와 같다.)

그런데 ‘오늘’ 자리에서 정답 ‘학교에’를 미리 보면 커닝이다. 그래서 **각 자리는 자기 자리와 그 앞만 볼 수 있게 가린다.** 이걸 causal mask라고 한다. BERT의 마스크는 "빈칸 보지 마", GPT의 마스크는 "뒤쪽(미래) 보지 마"로 목적이 다르다.

```math
P(\text{문장 전체})=P(x_1)\times P(x_2\mid x_1)\times P(x_3\mid x_1,x_2)\times\cdots
```

문장이 나올 확률 = 첫 말 확률 × (첫 말 다음 둘째 말 확률) × … 처럼 **앞만 보고 하나씩** 곱해 나간다는 뜻이다.

## 2. GPT 안의 블록 한 칸: 4단계

![Attention과 FFN 뒤의 두 Add에서 각각 x와 z가 더해지는 흐름](../assets/gpt-block.svg)

```python
after_attention = attention(x)            # ① 다른 단어들을 쳐다보고 정보 가져오기
z = layer_norm1(x + after_attention)      # ② 원래 것 + 가져온 것, 그리고 정리
after_ffn = linear2(gelu(linear1(z)))     # ③ 단어 하나하나 혼자 깊게 생각하기
y = layer_norm2(z + after_ffn)            # ④ 다시 원래 것 + 생각한 것, 그리고 정리
```

(수업의 순서를 풀어 쓴 설명용 코드다. 실제 GPT 구현 중에는 정리(Norm)를 앞에 먼저 하는 방식도 많다.)

### ② ④ Add = 원래 것을 잃지 않게 더하기

원래 벡터가 `[2, 4]`, Attention이 가져온 것이 `[1, -1]`이면 → `[3, 3]`.
새로 배운 것만 남기면 원래 정보를 잃을 수 있어서, **원래 것에 더하는 방식**을 쓴다. 칸 수가 같아야 더할 수 있다.

### ② ④ LayerNorm = 숫자 크기 정리하기

시험 점수를 "평균에서 얼마나 위·아래인가"로 바꾸는 것과 비슷하다.

```math
\operatorname{LayerNorm}(x)=\gamma\odot\frac{x-\text{평균}}{\sqrt{\text{분산}+\epsilon}}+\beta
```

`[2, 4]`라면 평균 3, 분산 1 → 평균을 빼면 `[-1, 1]` → 1로 나누면 그대로 `[-1, 1]`. (`ε`는 0으로 나누지 않으려고 넣는 아주 작은 수, `γ`·`β`는 학습으로 조정되는 숫자다.)

### ③ FFN = 넓게 펼쳐 생각하고 다시 접기

```math
\operatorname{FFN}(z)=\operatorname{GELU}(zW_1+b_1)W_2+b_2
```

```python
expanded = linear1(z)            # 칸 수를 크게 늘려 넓게 펼치기
activated = gelu(expanded)       # 음수는 거의 0에 가깝게 줄이는 꺾인 함수
ffn_output = linear2(activated)  # 원래 칸 수로 다시 접기 (그래야 ④에서 더할 수 있음)
```

예: `[2, -1]`에 GELU를 쓰면 약 `[1.95, -0.16]`. 양수는 거의 그대로, 음수는 작게 줄어든다. 곱하기만 계속하면 단순한 계산밖에 못 하는데, 이렇게 **꺾인 함수**를 끼우면 더 복잡한 특징도 잡을 수 있다.

> [!NOTE]
> **Attention은 단어끼리 정보를 섞고, FFN은 단어마다 따로 생각한다.** 두 개를 번갈아 쌓은 것이 Transformer다.

<details>
<summary><strong>스스로 확인 · FFN 마지막 Linear가 원래 크기로 되돌리는 이유는?</strong></summary>

④에서 `z + after_ffn`처럼 FFN 앞의 벡터와 같은 칸끼리 더해야 하기 때문이다.

</details>

[BERT에서 실제 Add·LayerNorm 코드 보기](../models/bert/README.md#3-bert-안에서는-어떤-계산을-할까) · [다음 · RAG 오픈북 →](rag.md)
