[← RNN 보고서](README.md) · [수정 전후](changes.md) · [실험 기록](experiments.md)

# 수업 원본 코드, 한 줄씩 읽기

원본의 **실행 코드는 그대로** 두고, 각 줄 앞에 읽는 방법을 주석으로 붙였다. C01~C13은 노트북의 코드 셀 순서다. 함수 정의(C03~C07)를 먼저 읽고 실제 실행(C08~C13)으로 넘어간다.

[원본 노트북 · 고정 버전 6e44ef8](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb) · [주석을 붙인 전체 Python 코드](original_annotated.py)

> **먼저 볼 네 줄**: C05의 `hs[i]` → `ys[i]` → `ps[i]` → `loss`. 각각 기억 만들기 → 후보 점수 → 확률 → 정답 채점이다.

## C01 · 계산 도구 가져오기

```python
# 배열·행렬 계산에 쓰는 NumPy를 np라는 이름으로 불러온다.
import numpy as np
# 문자열에서 필요한 문자만 남길 때 쓸 정규식 도구다.
import re
```

## C02 · 학습할 문장

```python
# 학습 자료: 훈민정음 서문의 현대어 문장이다. 모델을 학습시키는 실제 텍스트다.
data = """
나라의 말이 중국과 달라 문자와 서로 통하지 아니하기에 이런 까닭으로 어리석은 백성이 이르고자 할 바가 있어도 마침내 제 뜻을 능히 펴지 못할 사람이 많으니라 내가 이를 위해 가엾이 여겨 새로 스물여덟 글자를 만드노니 사람마다 하여 쉬이 익혀 날로 씀에 편안케 하고자 할 따름이니라
"""
```

## C03 · 문장 → 단어 → ID

```python
# 문장을 받아 토큰과 두 방향 사전을 돌려주는 함수다.
def data_preprocessing(data):
    # 한글 음절 이외의 문자는 공백으로 바꾼다. 영어·숫자도 지워진다.
    data = re.sub('[^가-힣]', ' ', data)
    # 공백을 기준으로 단어를 나눈다. 같은 단어도 등장한 횟수만큼 남는다.
    tokens = data.split()
    # 중복을 없애 고유 단어 목록을 만든다. set의 순서는 고정되어 있지 않다.
    vocab = list(set(tokens))
    # 고유 단어의 개수다. 이 자료에서는 42다.
    vocab_size = len(vocab)

    # 단어 → 정수 ID 사전이다. enumerate가 0부터 번호를 붙인다.
    word_to_ix = {word: i for i, word in enumerate(vocab)}
    # 정수 ID → 단어 사전이다. 생성한 번호를 다시 글자로 바꿀 때 쓴다.
    ix_to_word = {i: word for i, word in enumerate(vocab)}

    # 네 값을 한꺼번에 반환한다.
    return tokens, vocab_size, word_to_ix, ix_to_word
```

**43개 토큰**은 문장에 등장한 순서 전체이고, **42개 어휘**는 중복을 뺀 단어 종류다. ID는 이름표여서 큰 번호가 더 중요한 단어라는 뜻은 없다.

## C04 · U·W·V 만들기

```python
# 은닉 크기와 사전 크기를 받아 가중치 세 개를 만든다.
def init_weights(h_size, vocab_size):
    # 입력 가중치 U = 수식의 W_x. 크기는 (100, 42)다.
    U = np.random.randn(h_size, vocab_size) * 0.01
    # 순환 가중치 W = 수식의 W_h. 크기는 (100, 100)이다.
    W = np.random.randn(h_size, h_size) * 0.01
    # 출력 가중치 V. 은닉 상태를 후보 42개의 점수로 바꾼다.
    V = np.random.randn(vocab_size, h_size) * 0.01
    # 세 행렬을 반환한다. 곱한 0.01은 초기 숫자를 작게 만든다.
    return U,W,V
```

**원본 변수 `V`는 출력 가중치 행렬**이다. 사전 크기 `vocab_size`와 구분한다. U·W·V를 처음에는 작은 난수로 만들고, 학습 때 기울기를 이용해 바꾼다.

## C05 · 현재 입력 → 기억 → 다음 단어 확률

```python
# 입력 ID, 정답 ID, 이전 구간의 마지막 은닉 상태를 받는다.
def feedforward(inputs, targets, hprev):
    # 이번 구간의 손실 합계를 0에서 시작한다.
    loss = 0
    # 각 시점의 입력·은닉 상태·확률·점수를 저장할 빈 사전이다.
    xs, hs, ps, ys = {}, {}, {}, {}
    # 첫 입력 직전의 상태를 -1번 위치에 복사해 둔다.
    hs[-1] = np.copy(hprev)
    # 길이 3인 구간의 단어를 앞에서부터 하나씩 읽는다.
    for i in range(seq_len):
        # 사전 크기 42의 원핫 열벡터를 우선 0으로 만든다.
        xs[i] = np.zeros((vocab_size, 1))
        # 현재 단어의 ID 위치만 1로 만든다.
        xs[i][inputs[i]] = 1  # 각각의 word에 대한 one hot coding
        # h_t = tanh(W_x x_t + W_h h_(t-1)). 원본에는 편향이 없다.
        hs[i] = np.tanh(np.dot(U, xs[i]) + np.dot(W, hs[i - 1]))
        # 현재 은닉 상태로 다음 단어 후보 42개의 점수를 구한다.
        ys[i] = np.dot(V, hs[i])
        # 점수를 softmax 확률로 바꾼다. 확률의 합은 1이다.
        ps[i] = np.exp(ys[i]) / np.sum(np.exp(ys[i]))  # softmax계산
        # 정답 ID의 확률만 꺼내 -ln을 취하고 손실에 더한다.
        loss += -np.log(ps[i][targets[i], 0])
    # 손실과 역전파에 필요한 중간 계산을 반환한다.
    return loss, ps, hs, xs
```

**여기 한 함수 안에 수업의 RNN이 들어 있다.** 원핫 입력 → 은닉 상태 → 출력 점수 → 확률 → 정답 채점 순서다. `hs[-1]`은 첫 단어 직전의 상태이고 `hs[0]`은 첫 단어를 읽은 뒤의 상태다. $t$와 `i`는 모두 현재 위치를 뜻한다.

## C06 · 오차를 과거로 보내기 · BPTT

```python
# 저장해 둔 확률·은닉 상태·입력에서 가중치의 기울기를 계산한다.
def backward(ps, hs, xs):

    # 출력 가중치 V의 기울기를 담을 0 배열이다. V 자체를 0으로 만들지 않는다.
    dV = np.zeros(V.shape)
    # 순환 가중치 W의 기울기를 담을 0 배열이다.
    dW = np.zeros(W.shape)
    # 입력 가중치 U의 기울기를 담을 0 배열이다.
    dU = np.zeros(U.shape)

    # 출력 위치를 2 → 1 → 0 순서로 살펴본다.
    for i in range(seq_len)[::-1]:
        # 정답을 표시할 원핫 벡터를 0으로 준비한다.
        output = np.zeros((vocab_size, 1))
        # 정답 ID 자리에 1을 놓는다.
        output[targets[i]] = 1
        # 확률 - 정답 원핫 = 출력 점수의 기울기다. ps의 내용이 바뀐다.
        ps[i] = ps[i] - output.reshape(-1, 1)
        # 이번 출력 위치가 V에 주는 기울기를 구한다. @는 행렬 곱이다.
        dV_step_i = ps[i] @ (hs[i]).T  # (y_hat - y) @ hs.T - for each step

        # 출력 위치마다 계산한 V의 기울기를 더한다.
        dV = dV + dV_step_i  # dL/dVi를 다 더하기


        # 출력 오차를 은닉 쪽으로 보내고 tanh 미분 (1-h²)을 곱한다.
        delta_recent = (V.T @ ps[i]) * (1 - hs[i] ** 2)

        # 이 출력의 영향을 현재부터 첫 입력까지 거슬러 보낸다.
        for j in range(i + 1)[::-1]:
            # 이번 경로가 W에 주는 기울기를 구한다. .T는 전치다.
            dW_ij = delta_recent @ hs[j - 1].T

            # W의 기울기를 누적한다.
            dW = dW + dW_ij

            # 이번 경로가 U에 주는 기울기를 구한다.
            dU_ij = delta_recent @ xs[j].reshape(1, -1)
            # U의 기울기를 누적한다.
            dU = dU + dU_ij

            # W를 거슬러 이전 상태로 가고, 이전 위치의 tanh 미분을 곱한다.
            delta_recent = (W.T @ delta_recent) * (1 - hs[j - 1] ** 2)

        # 출력 위치 i 하나를 처리할 때마다 누적 기울기 세 개를 꺼낸다.
        for d in [dU, dW, dV]:
            # 기울기 각 성분을 [-1, 1]로 자른다. 현재 들여쓰기가 수정 대상이다.
            np.clip(d, -1, 1, out=d)
    # 기울기와 마지막 은닉 상태를 반환한다. inputs는 함수 밖 변수를 참조한다.
    return dU, dW, dV, hs[len(inputs) - 1]
```

원본 주석의 “가중치를 0으로 설정”은 **기울기 저장 공간을 0으로 준비**한다는 뜻이다. U·W·V는 그대로다. 마지막 내부 반복에서 구한 초기 상태 쪽 `delta_recent`는 이후 사용하지 않는다. `seq_len`, `targets`, `inputs`, U·W·V를 함수 밖에서 읽으므로 셀을 순서대로 실행해야 한다.

## C07 · 예측한 단어를 다시 입력하기

```python
# 시작 단어 하나를 받아 length개 단어를 이어 쓰는 함수다.
def predict(word, length):
    # 시작 단어를 넣을 원핫 벡터를 준비한다.
    x = np.zeros((vocab_size, 1))
    # 시작 단어 ID 자리를 1로 만든다. 사전에 없는 단어면 KeyError다.
    x[word_to_ix[word]] = 1
    # 선택한 단어 ID를 순서대로 모을 목록이다.
    ixes = []
    # 문장 생성은 기억을 0으로 놓고 시작한다.
    h = np.zeros((h_size,1))

    # 지정한 개수만큼 다음 단어 예측을 반복한다.
    for t in range(length):
        # 학습 때와 같은 은닉 상태 수식을 사용한다.
        h = np.tanh(np.dot(U, x) + np.dot(W, h))
        # 현재 은닉 상태를 후보별 점수로 바꾼다.
        y = np.dot(V, h)
        # 각 후보의 확률을 계산한다.
        p = np.exp(y) / np.sum(np.exp(y))    # 소프트맥스
        # 가장 확률이 큰 후보의 ID를 하나 고른다. 무작위 추출이 아니다.
        ix = np.argmax(p)                    # 가장 높은 확률의 index를 리턴
        # 다음 반복에서 읽을 새 원핫 벡터를 만든다.
        x = np.zeros((vocab_size, 1))        # 다음번 input x를 준비
        # 방금 고른 단어를 다음 입력으로 넣는다.
        x[ix] = 1
        # 고른 ID를 출력 목록에 추가한다.
        ixes.append(ix)
    # ID 목록을 단어로 바꾸고 공백으로 이어 붙인다.
    pred_words = ' '.join(ix_to_word[i] for i in ixes)
    # 시작 단어를 제외하고 새로 생성한 단어들을 반환한다.
    return pred_words
```

**생성 중에는 가중치를 바꾸지 않는다.** 매번 바뀌는 것은 입력 단어와 은닉 상태다. 훈련 데이터의 문장을 그대로 복사하는 명령도 아니다. 현재 가중치로 후보를 계산하고 `argmax`로 하나씩 고른다.

## C08 · 학습 설정

```python
# 전체 학습을 10번 반복한다.
epochs = 10
# 은닉 상태 한 개에 숫자 100개를 둔다.
h_size = 100
# 한 번에 이어 읽고 역전파하는 길이는 3이다.
seq_len = 3
# 가중치 수정 폭을 조절하는 학습률은 0.01이다.
learning_rate = 1e-2
```

## C09 · 전처리 실행

```python
# 문장을 나누고, 사전 크기·단어→ID·ID→단어 사전을 받는다.
tokens, vocab_size, word_to_ix, ix_to_word = data_preprocessing(data)
```

## C10 · 사전 확인

```python
# 노트북에서 ID→단어 사전을 확인하는 셀이다. .py에서는 print가 있어야 보인다.
ix_to_word
```

## C11 · 가중치 초기화 실행

```python
# 100×42, 100×100, 42×100 행렬을 만들고 U, W, V에 넣는다.
U, W, V = init_weights(h_size, vocab_size)
```

## C12 · 순전파 → 역전파 → 갱신

```python
# 구간의 시작 위치다. 바로 아래 for문에서 다시 정해져 이 초기 대입은 불필요하다.
p = 0
# 첫 구간 직전의 기억을 0으로 둔다. epoch 안에서 초기화하지 않는다.
hprev = np.zeros((h_size, 1))
# 전체 자료 학습을 10번 반복한다.
for epoch in range(epochs):

    # 구간 시작을 한 단어씩 옮긴다. 43-3=40개 구간이다.
    for p in range(len(tokens)-seq_len):
        # 현재 구간의 세 단어를 ID로 바꾼다. 처음에는 나라의·말이·중국과다.
        inputs = [word_to_ix[tok] for tok in tokens[p:p + seq_len]]
        # 한 칸 뒤의 세 단어가 정답이다. 처음에는 말이·중국과·달라다.
        targets = [word_to_ix[tok] for tok in tokens[p + 1:p + seq_len + 1]]

        # 다음 단어 확률과 구간 손실을 구한다.
        loss, ps, hs, xs = feedforward(inputs, targets, hprev)

        # 기울기를 계산하고, 마지막 기억을 다음 구간의 hprev로 넘긴다.
        dU, dW, dV, hprev = backward(ps, hs, xs)

        # W를 손실이 줄어드는 방향으로 조금 옮긴다.
        W -= learning_rate * dW
        # U도 같은 원리로 수정한다.
        U -= learning_rate * dU
        # V도 같은 원리로 수정한다. 원본에는 갱신할 편향 변수가 없다.
        V -= learning_rate * dV


    # 1로 나눈 나머지는 항상 0이어서 매 epoch 출력한다.
    if epoch % 1 == 0:
        # 전체 평균이 아니라 마지막 구간의 손실만 출력한다.
        print(f'epoch {epoch}, loss: {loss}')
```

**주의할 두 가지**: ① 구간은 `A B C → B C D`로 겹치는데 C까지 읽은 기억을 B에 넘긴다. ② `loss`는 마지막 구간 값이다. 원본 영어 주석에 biases가 있지만 실제 갱신은 U·W·V 세 개뿐이다. [수정 전후 코드](changes.md)에서 이 두 부분을 바꾼 이유와 방법을 연결해 읽을 수 있다.

## C13 · 사용자 입력 받기

```python
# 입력을 계속 받는 반복문이다. 대화 이력을 저장하는 챗봇 구조는 아니다.
while 1:
    # 아래 코드에서 난 예외를 잡는다.
    try:
        # 시작 단어 하나를 키보드로 입력받는다.
        user_input = input("input: ")
        # 종료 명령인지 확인한다.
        if user_input == 'break':
            # break를 입력했다면 반복문을 끝낸다.
            break
        # 시작 단어 다음에 이어질 단어 40개를 생성한다.
        response = predict(user_input,40)
        # 생성한 문자열을 화면에 보여 준다.
        print(response)
    # 종류를 가리지 않고 예외를 잡는다. 오류 원인을 구분하기 어렵다.
    except:
        # 사전에 없는 단어 등 문제가 생기면 같은 안내만 보여 준다.
        print('Uh oh try again!')
```

입력은 **사전에 있는 단어 하나**여야 한다. 자유로운 질문에 답하는 대화 모델은 아니다. `except:`는 입력 실수와 코드 오류를 함께 숨기므로, 실제 앱으로 확장한다면 오류 종류와 모르는 단어 처리를 먼저 나눠야 한다.

---
**다음:** [수식에 숫자를 직접 넣기](README.md#3-작은-숫자로-직접-계산하기) → [원본에서 찾은 문제와 수정 코드](changes.md) → [실험으로 확인한 결과](experiments.md)
