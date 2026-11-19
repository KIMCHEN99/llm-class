[← RNN 보고서](README.md) · [원본 전체](source-walkthrough.md) · [실험 기록](experiments.md)

# 원본에서 찾은 부분 → 수정 코드 → 확인한 차이

수정 모델도 수업에서 배운 식 $h_t=\tanh(Ux_t+Wh_{t-1})$를 사용한다. 구조를 LSTM이나 Transformer로 바꾸지 않고, 같은 RNN을 더 비교하기 쉽고 안정적으로 실행하도록 정리했다.

## 1. 원핫 곱을 한 열 찾기로 표현하기

**원본 · C05**

```python
xs[i] = np.zeros((vocab_size, 1))
xs[i][inputs[i]] = 1
hs[i] = np.tanh(np.dot(U, xs[i]) + np.dot(W, hs[i - 1]))
```

**수정 · `model.py`의 `step`**

```python
hidden = np.tanh(self.U[:, token_id] + self.W @ previous)
#                현재 단어의 열       이전 기억을 변환
return hidden, self.V @ hidden  # 새 기억과 다음 단어 점수
```

원핫의 1이 두 번째 칸에 있으면 `U @ x`에서 U의 두 번째 열만 남는다. 그래서 `U[:, token_id]`로 바로 꺼내도 **같은 값**이다. 새 임베딩 층을 추가한 것이 아니다.

| 이름 | 원본 | 수정 모델 |
| :--- | :--- | :--- |
| 현재 입력 | `(42, 1)` 원핫 | 정수 `token_id`로 해당 열 선택 |
| 은닉 상태 | `(100, 1)` 열벡터 | `(H,)` 1차원 배열 |
| 이전 상태 | `hs[i-1]` | `previous` |
| 현재 상태 | `hs[i]` | `hidden` |

원본의 `hs[-1]`은 수정 모델의 `states[0]`이고, 원본의 `hs[i]`는 `states[i+1]`다. 처음 상태를 저장할 한 칸이 앞에 추가된 것이다. 수식의 의미는 같다.

## 2. 점수가 아주 커져도 확률을 계산하기

**원본 · C05**

```python
ps[i] = np.exp(ys[i]) / np.sum(np.exp(ys[i]))
loss += -np.log(ps[i][targets[i], 0])
```

`exp(1000)`은 보통의 실수 배열로 표현하기에 너무 크다. 확률 계산이 `무한대 / 무한대`가 되어 `NaN`으로 깨질 수 있다. 반대로 아주 낮은 정답 확률이 0이 되면 `log(0)` 문제가 생긴다.

**수정 · `log_softmax`**

```python
shifted = scores - scores.max(axis=-1, keepdims=True) # 제일 큰 점수를 0으로
return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
# 각 후보의 로그 확률을 직접 반환한다.
```

```python
# 정답 위치의 로그 확률을 골라, 부호를 바꾸고 더한다.
return float(-result.log_probs[np.arange(len(ids)), ids].sum())
```

`[1000, 1001, 1002]`에서 1002를 빼면 `[-2, -1, 0]`이다. **후보 사이 점수 차이는 같아 확률도 같고**, 숫자 크기만 계산 가능한 범위가 된다.

**확인:** 원본 식은 `[NaN, NaN, NaN]`, 수정 식은 `[0.090031, 0.244728, 0.665241]`이었다. 정답 점수가 최댓값보다 1000 낮은 경우에도 로그 확률에서 구한 손실은 유한한 **1000.0**이었다. [실험 ②](experiments.md#2-큰-점수에서도-계산이-유지되는가)

## 3. 같은 과거를 여러 번 돌아보는 계산 줄이기

**원본 · C06의 중첩 반복**

```python
for i in range(seq_len)[::-1]:       # 출력 위치마다
    # ... 이 위치의 출력 오차와 dV를 계산한 다음 ...
    delta_recent = (V.T @ ps[i]) * (1 - hs[i] ** 2)
    for j in range(i + 1)[::-1]:     # 그 위치부터 처음까지 다시 돌아감
        dW_ij = delta_recent @ hs[j - 1].T
        dW = dW + dW_ij
        dU_ij = delta_recent @ xs[j].reshape(1, -1)
        dU = dU + dU_ij
        delta_recent = (W.T @ delta_recent) * (1 - hs[j - 1] ** 2)
```

길이가 3이면 ‘2→1→0’, ‘1→0’, ‘0’을 따로 돌아 **총 6번** 처리한다. 뒤에서 오는 영향을 모아 전달하면 **2→1→0, 3번**으로 줄일 수 있다.

**수정 · `backward`의 역순 반복**

```python
future = np.zeros(self.hidden_size)  # 뒤 위치에서 오는 영향. 시작은 0
for t in range(len(ids) - 1, -1, -1): # 마지막 단어부터 한 번씩
    hidden, previous = result.states[t + 1], result.states[t]
    dz = errors[t]                   # 현재 출력의 확률 - 정답 원핫
    dV += np.outer(dz, hidden)       # 출력 가중치에 대한 영향 누적
    delta = (self.V.T @ dz + future) * (1 - hidden**2)
    #        현재 출력의 영향  + 뒤에서 온 영향 → tanh 미분
    dW += np.outer(delta, previous)  # 순환 가중치에 대한 영향 누적
    dU[:, result.ids[t]] += delta    # 입력 단어가 선택한 U의 열에 누적
    future = self.W.T @ delta        # 앞 위치에 전달할 영향을 보관
```

**새로 필요한 변수는 `future`다.** 바로 뒤 위치가 보내 준 영향을 잠시 보관한다. `np.outer(a, b)`는 세로 a와 가로 b를 곱해 행렬을 만드는 연산으로, 원본의 열벡터 `a @ b.T`와 대응한다.

```math
\delta_t=(V^T(p_t-y_t)+W^T\delta_{t+1})\odot(1-h_t^2)
```

여기서 $y_t$는 정답 원핫이고, 원본 코드의 점수 변수 `ys`와는 다르다. $\odot$는 같은 위치끼리 곱한다는 뜻이다. 길이 $T$에 대해 반복 횟수는 $T(T+1)/2$에서 $T$로 줄어든다. 전체 기울기를 합하는 수학은 같아야 하므로, 속도 전에 기울기가 일치하는지 검산했다. [실험 ①·③](experiments.md)

## 4. 기울기는 모두 합친 다음 자르기

**원본 · C06**

```python
for i in range(seq_len)[::-1]:
    # ... 이 출력 위치의 기울기를 누적 ...
    for d in [dU, dW, dV]:
        np.clip(d, -1, 1, out=d)  # 아직 다음 i의 기여가 더해지기 전
```

**수정 · `train_sequence`**

```python
for weights, gradient in zip((self.U, self.W, self.V), self.backward(result, targets)):
    weights -= lr * np.clip(gradient, -clip, clip)
# backward가 모든 위치의 기울기를 합친 뒤, 갱신 직전에 한 번 제한한다.
```

클리핑은 기울기의 각 숫자가 너무 커지지 않도록 범위를 제한하는 일이다. `+2`와 `−1`을 더할 때 **매번 자르면** `1−1=0`이고, **합친 뒤 자르면** `clip(2−1)=1`이다. 합치는 도중 자르면 결과가 달라진다.

**확인:** 같은 입력에서 두 순서의 기울기는 최대 약 **0.04539** 달랐다. 그래서 ‘반복 계산을 줄여도 같은가’ 실험은 양쪽 모두 클리핑을 끄고, 클리핑 순서의 영향은 따로 확인했다. 성능 정확도가 오른다고 단정한 변경은 아니다.

## 5. 문장은 실제 단어 순서대로 읽기

**원본 · C12**

```python
hprev = np.zeros((h_size, 1))  # 전체 epoch 반복 바깥에 있다.
for epoch in range(epochs):
    for p in range(len(tokens)-seq_len):
        inputs = [word_to_ix[tok] for tok in tokens[p:p + seq_len]]
        targets = [word_to_ix[tok] for tok in tokens[p + 1:p + seq_len + 1]]
        loss, ps, hs, xs = feedforward(inputs, targets, hprev)
        dU, dW, dV, hprev = backward(ps, hs, xs)  # 다음 구간에 마지막 기억 전달
```

구간이 `A B C` 다음 `B C D`로 겹친다. 그런데 C까지 읽은 기억을 B부터 다시 읽는 구간에 넘긴다. **실제 읽는 순서가 A B C B C D가 된다.** epoch가 바뀔 때도 마지막 기억이 처음으로 넘어간다.

**수정 · `train_sequence`와 `forward`**

```python
result = self.forward(tokens[:-1])  # A B C를 한 번씩 읽음
targets = tokens[1:]               # 정답은 B C D
```

```python
states = np.zeros((len(tokens) + 1, self.hidden_size)) # 문장 첫 기억은 0
scores = np.empty((len(tokens), self.vocab_size))      # 각 위치의 후보 점수
for t, token_id in enumerate(tokens):
    states[t + 1], scores[t] = self.step(token_id, states[t])
```

작은 실습 데이터에서는 문장 전체를 읽고 **문장마다 기억을 초기화**했다. 긴 연속 문서에서 상태를 이어 학습하려면, 겹치지 않는 구간을 사용하고 역전파를 끊는 경계를 별도로 설계할 수 있다. 이 저장소는 짧은 문장 실습으로 범위를 정했다.

## 6. 다른 실행과 비교할 수 있도록 조건 고정하기

**원본 · C03 / C04 / C12**

```python
vocab = list(set(tokens))                                  # ID 순서 미고정
U = np.random.randn(h_size, vocab_size) * 0.01              # 난수 시드 미고정
print(f'epoch {epoch}, loss: {loss}')                       # 마지막 구간만
```

**수정 · `experiment.py`와 `model.py`**

```python
vocab = sorted({token for seq in train for token in seq}) # 학습 단어만 정렬
word_id = {word: i for i, word in enumerate(vocab)}        # 동일한 ID 매핑
model = VanillaRNN(len(vocab), 24, seed=13)                # 같은 초기값
```

```python
loss = self.loss(result, targets) / len(targets)  # 문장 내 위치당 평균 손실
```

모델 내부 초기값도 `np.random.default_rng(seed)`로 만든다. 실험에서는 원본의 은닉 크기 100·초기 배율 0.01 대신 **은닉 24·표준편차 0.1**을 썼다. 원본 정확도와 수정 정확도를 같은 조건에서 비교한 실험은 아니다. 속도 실험은 따로 은닉 32를 사용해 비교 조건을 맞췄다.

평균 손실은 표시용이고 `backward`가 구하는 것은 **합 손실의 기울기**다. 평균 손실의 기울기로 학습하려면 기울기도 길이로 나누고 학습률을 다시 정해야 한다. 현재 활용 예제는 모든 문장 길이가 4로 같다.

## 7. 이해한 구조를 다른 문장에 활용하기

훈민정음 대신 네트워크 점검을 주제로 한 **작은 합성 문장**을 만들었다. ‘프로토콜을 기억했다가 점검 대상 단어를 맞히는가’를 확인하는 용도다.

```python
actions = {"DNS": "이름해석", "TLS": "인증서", "HTTP": "응답코드"}
sentence = [site, protocol, "점검", action] # 예: 교실 DNS 점검 이름해석
```

```python
model.train_sequence(encoded[i], lr=0.05)       # 실제 문장으로 가중치 학습
model.generate([word_id[w] for w in prefix], 1) # 세 단어를 읽고 다음 단어 하나 생성
```

입력의 마지막은 전부 ‘점검’이다. 그 앞의 DNS·TLS·HTTP를 은닉 상태가 남겨 두어야 답을 바꿀 수 있다. 학습 9개와 평가 3개를 나눠 평가 문장의 **장소·프로토콜 조합**을 학습에서 뺐다. 단어들은 학습 사전 안에 있다.

**확인:** RNN은 3개를 맞혔고, 마지막 단어 하나만 보는 비교 방식은 1개를 맞혔다. 이는 작은 합성 예제의 결과다. 원본보다 실제 네트워크 문제를 더 잘 푼다는 결론이나 실무용 챗봇 정확도로 해석하지 않았다. [입력·예측·전체 실험 조건 →](experiments.md#4-이전-단어의-문맥을-활용하는가)

---

다음으로 [실험 기록](experiments.md)에서 각 변경이 무엇을 확인했는지 읽는다. 수정 코드 전체는 [model.py](model.py), 실험 실행 코드는 [experiment.py](experiment.py)에 있다.
