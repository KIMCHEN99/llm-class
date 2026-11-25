[← 수업 노트 홈](../README.md) · [Cross-Entropy부터 다시 보기](start.md)

# GPT · 다음 토큰을 골라 문장에 이어 붙인다

수업 대화에서 다시 물었던 두 지점을 순서대로 놓았다. 먼저 **현재까지 읽은 토큰으로 다음 토큰을 맞히고**, 이어서 그 예측에 쓰이는 **Attention → Add & Norm → FFN → Add & Norm**을 본다.

## 1. 학습과 생성에서 다음 입력을 정하는 방법

```text
학습 예시: 나는 → 오늘 → 학교에 → 갔다
각 자리의 정답: 오늘 / 학교에 / 갔다

생성 예시: [나는, 오늘]
                 ↓ '학교에'를 고름
           [나는, 오늘, 학교에]
                 ↓ 그다음 토큰을 다시 예측
```

학습에서는 원문을 한 칸 옮겨 정답을 만든다. GPT는 **causal mask**를 적용해 각 위치에서 지금 위치까지 참고한다. 그래서 ‘오늘’ 위치의 정답 ‘학교에’가 입력 시퀀스 뒤쪽에 있더라도 그 자리의 예측에는 미래 정보가 들어가지 않는다. 이는 BERT 분류에서 패딩을 가린 마스크와 목적이 다르다.

```math
P(x_1,\ldots,x_n)=\prod_{t=1}^n P(x_t\mid x_1,\ldots,x_{t-1})
```

코드로 뜻만 적으면 아래와 같다. **개념용 의사코드**이며, 실제 모델은 일반적으로 토큰 ID와 KV 캐시 등으로 계산한다.

```python
for _ in range(number_of_new_tokens):
    scores = model(ids).logits[:, -1, :]  # 마지막 위치에서 다음 토큰 후보의 점수
    next_id = choose(scores)             # 점수에 따라 다음 번호 선택
    ids = concatenate(ids, next_id)      # 다음 계산에 쓸 시퀀스에 추가
```

![Attention과 FFN 뒤의 두 Add에서 각각 x와 z가 더해지는 흐름](../assets/gpt-block.svg)

## 2. Add는 원래 입력과 새 결과를 같은 칸끼리 더한다

```math
R = X + \operatorname{Attention}(X)
```

예를 들어 원래 벡터가 `[2,4]`, Attention이 더할 벡터가 `[1,-1]`이면 Add 결과는 **`[3,3]`**이다. Add가 성립하려면 두 벡터의 길이가 같아야 한다.

## 3. LayerNorm은 토큰 한 개의 벡터 안에서 평균과 분산을 구한다

```math
\operatorname{LayerNorm}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta
```

평균과 분산을 계산하기 쉬운 `[2,4]`로 예를 들면 평균은 `3`, 분산은 `1`이다. 평균을 빼면 `[-1,1]`이고, 표준편차가 1이라 거의 같은 값이 남는다. 실제로는 분모에 작은 `ε`를 더하고 학습 가능한 `γ`와 `β`를 적용한다.

## 4. FFN은 Linear 두 개 사이에 GELU를 둔다

```math
\operatorname{FFN}(Z)=\operatorname{GELU}(ZW_1+b_1)W_2+b_2
```

```python
expanded = linear1(z)        # 각 토큰의 벡터를 더 넓은 공간으로 바꿈
activated = gelu(expanded)   # 같은 위치별 숫자를 비선형으로 조절
ffn_output = linear2(activated)  # 처음 벡터 크기로 되돌림
```

두 Linear 사이에 **GELU**를 넣어 단순한 행렬 곱만으로 표현하기 어려운 특징도 계산한다. 토큰마다 같은 FFN을 사용한다. 앞뒤 토큰의 정보를 섞는 단계는 Attention이다.

예를 들어 `[2, -1]`이 첫 Linear의 결과 두 칸이라면 GELU를 적용한 값은 약 **`[1.95, -0.16]`**이다. 두 번째 Linear가 이 값들로 FFN의 출력을 만든다.

## 5. 두 덧셈을 코드에서 찾아보기

아래는 수업의 **Add & Norm 순서(Post-LN)**를 풀어 쓴 개념 코드다. 질문에서 짚은 FFN의 앞뒤를 표시했다.

```python
after_attention = attention(x)            # 다른 토큰에서 가져온 정보
z = layer_norm1(x + after_attention)     # 첫 Add & Norm의 입력은 x
after_ffn = linear2(gelu(linear1(z)))     # 각 토큰의 특징 계산
y = layer_norm2(z + after_ffn)            # 두 번째 Add & Norm의 입력은 z
```

많은 GPT 계열 구현에서는 Attention과 FFN **앞에서 정규화하는 방식(Pre-LN)**도 사용한다. 모델마다 실제 블록 코드가 다르므로, 이 순서는 개념을 연결하기 위한 기준으로 쓴다. [BERT 실습에서 실제 Add와 LayerNorm 식 확인](bert.md) · [실제 BERT 블록 코드](../models/bert/README.md#3-bert-안에서는-어떤-계산을-할까)

<details>
<summary><strong>혼자 확인하기 · FFN의 두 번째 Linear가 처음 크기로 돌려놓는 이유는?</strong></summary>

위 블록의 `z + after_ffn`처럼 FFN 직전의 벡터에 같은 위치끼리 더하기 위해서다.

</details>

[처음 · 토큰과 Cross-Entropy 복습 →](start.md)
