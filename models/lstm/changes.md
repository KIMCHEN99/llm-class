[← LSTM 보고서](README.md) · [원본 줄별 해설](source-walkthrough.md) · [실험 기록](experiments.md)

# 같은 LSTM 식을 유지하며 바꾼 부분

핵심인 **세 게이트·후보 기억·셀 상태 계산은 그대로** 유지했다. 큰 숫자, 기울기 검산, 평가와 생성의 구분부터 개선했다.

## 1. 큰 숫자에서도 sigmoid와 softmax 계산하기

**원본 · C04**

```python
return 1 / (1 + np.exp(-input))                   # sigmoid
return np.exp(input) / np.sum(np.exp(input))      # softmax
```

**수정 · `model.py`의 sigmoid와 공통 log_softmax**

```python
e = np.exp(-np.abs(x))                # exp에는 0 이하만 넣는다.
return np.where(x >= 0, 1/(1+e), e/(1+e))
```

```python
shifted = scores - scores.max(axis=-1, keepdims=True)
return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
```

sigmoid의 식을 부호에 따라 같은 값으로 다시 썼다. 원본의 입력 −1000에서는 `exp(1000)` 경고가 생기지만, 수정식은 그 큰 지수를 만들지 않는다. 원본 출력도 0·1일 수 있으므로 **sigmoid 출력이 NaN이었다고 기록하지 않았다.** softmax의 `[1000,1001,1002]`는 원본이 NaN, 수정식이 유한한 확률이었다.

## 2. 전역 변수와 이전 호출에 의존하지 않기

**원본 · C06 `forward`**

```python
x[t] = np.zeros((vocab_size, 1))  # 함수 밖 변수
self.X[t] = np.concatenate((self.HS[t - 1], x[t]))
```

원본은 `train`이 먼저 `reset`을 부른다. 새 객체에 곧바로 `forward`를 호출하면 HS 등이 준비되지 않았다. `forward` 안의 reset은 주석으로 막혀 있다.

**수정 · `forward`**

```python
h = np.zeros((len(ids)+1, self.hidden_size)) # 입력 직전 상태까지 저장
c = np.zeros_like(h)                       # 셀 상태도 0에서 준비
for t, token in enumerate(ids):
    h[t+1], c[t+1], joined[t], values, scores[t] = self.step(token, h[t], c[t])
```

문장마다 상태를 준비해 함수 호출 순서에 덜 의존하게 했다. 원본 `HS[-1]`, `CS[-1]`은 수정 모델 `h[0]`, `c[0]`과 대응한다. 원본 `HS[t]`, `CS[t]`는 수정 모델의 **t+1칸**이다. 수정 모델은 열벡터 `(H,1)` 대신 1차원 배열 `(H,)`를 쓴다.

## 3. 기울기를 먼저 확인하고, 그다음 가중치 수정하기

**원본 · `backward` 안에서 곧바로 갱신**

```python
self.Wf += dLdWf * self.learning_rate * (-1)
self.bf += dLdbf * self.learning_rate * (-1)
```

**수정 · 기울기 함수와 갱신을 분리**

```python
# backward의 끝: 원래 가중치를 건드리지 않고 기울기 사전 반환
return g
```

```python
gradients = self.backward(cache, ids[1:]) # 기울기를 먼저 얻음
for key in self.params:
    self.params[key] -= lr * np.clip(gradients[key], -1, 1) # 합친 뒤 한 번 제한
```

이렇게 하면 `Wf`의 숫자를 아주 조금 올리고 내렸을 때의 손실 변화와, backward가 구한 기울기를 비교할 수 있다. **112개 숫자 전체**를 수치 미분으로 확인했다. 또 같은 초기값과 입력에서 원본이 갱신한 가중치와 수정 모델이 갱신한 값도 비교했다. [검산 결과](experiments.md#1-수식과-수정-코드가-같은-계산인가)

**forget 경로의 대응**도 그대로 남겼다.

```python
# 원본
dc_next = self.F[t] * dLdCS
# 수정
dc_next = f * dc
```

현재 셀의 기울기를 forget 비율만큼 앞 셀로 보낸다는 같은 뜻이다.

## 4. 입력 문자열과 정답을 제대로 구분하기

**원본 · `test`**

```python
gt += inputs[q] + ' '       # 이름은 실제값이지만 입력을 붙임
output = '나라의 '          # 자료가 바뀌어도 같은 시작 단어
accuracy += 1              # 개수는 세지만 출력하거나 반환하지 않음
```

**수정 · 문장별 입력·정답·예측 기록**

```python
prediction = vocab[model.generate([word_id[w] for w in row[:-1]], 1)[0]]
examples.append({'input':row[:-1], 'expected':row[-1], 'prediction':prediction})
```

‘실제값’이라는 긴 문자열 대신 **무엇을 넣고 무엇을 맞혀야 했는지**를 한 행에서 비교한다. 맞힌 수는 `정답과 예측이 같은 행의 수 / 평가 행의 수`로 표시한다.

## 5. 예측한 단어를 다음 입력으로 넣는 생성 추가

원본 `test`는 다음번에도 실제 단어를 읽는다. 수정 코드에는 h와 셀 상태를 함께 넘기는 생성 반복을 추가했다.

```python
cache = self.forward(prefix) # 시작 단어들을 실제 순서대로 읽음
h, c, scores = cache.h[-1], cache.c[-1], cache.log_probs[-1]
for t in range(steps):
    token = int(np.argmax(scores)) # 다음 단어 하나 선택
    output.append(token)
    if t+1 < steps:
        h, c, _, _, scores = self.step(token, h, c) # 예측 단어를 다시 입력
```

RNN의 생성과 같은 반복이지만 **h뿐 아니라 c도 같이 이어 준다.** 이번 원본 학습 가중치를 복사해 시작 단어 하나에서 42개를 생성한 결과도 실험에 남겼다.

## 6. 다른 주제의 데이터에도 활용하기

```python
actions = {'DNS':'이름해석','TLS':'인증서','HTTP':'응답코드'}
row = [site, protocol, '점검', action]
```

RNN에서 사용한 것과 같은 문장 형식이다. 9문장으로 학습하고 3개의 미학습 장소·프로토콜 조합을 평가했다. **사전은 학습 단어로만 정렬해 만들고**, 난수 시드와 평가 입력을 고정했다.

```python
vocab = sorted({w for row in train for w in row})
model = LSTM(len(vocab), 16, seed=13)
```

원본은 은닉 25·1000 epoch, 활용 실험은 은닉 16·300 epoch다. 이 설정 차이가 있으므로 **원본보다 정확도가 높아졌다는 비교 실험으로 쓰지 않았다.** 수정 효과로 검증한 것은 수치 안정성, 재현 가능한 평가, 생성 기능과 코드의 검산 가능성이다.
