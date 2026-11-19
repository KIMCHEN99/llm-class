[← LSTM 보고서](README.md) · [수정 전후](changes.md) · [실험 기록](experiments.md)

# 원본 코드를 한 줄씩 읽기

[수업 원본 · 버전 9353e61](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/9353e614c4d5529812a1dfc6f7d8cc5f5d64b0b1/12%EC%A3%BC%EC%B0%A8_LSTM%EC%98%88%EC%A0%9C.ipynb) · [전체 주석 코드](original_annotated.py)

원본의 코드 셀 순서에 C번호를 붙였다. 실행 문장은 유지하고 기존 해설 주석을 쉬운 한국어 주석으로 정리했다.

## C01 · 계산 도구

```python
# 학습 진행률 막대를 보여 주는 도구다.
from tqdm import tqdm
# 벡터·행렬과 활성화 함수를 계산할 NumPy를 불러온다.
import numpy as np
# 문자열에서 한글 이외의 문자를 처리하는 정규식 도구다.
import re
```

## C02 · 학습 문장

```python
# RNN과 같은 훈민정음 서문의 현대어 문장을 학습 자료로 쓴다.
data = "나라의 말이 중국과 달라 문자와 서로 통하지 아니하기에 이런 까닭으로 어리석은 백성이 이르고자 할 바가 있어도 마침내 제 뜻을 능히 펴지 못할 사람이 많으니라 내가 이를 위해 가엾이 여겨 새로 스물여덟 글자를 만드노니 사람마다 하여 쉬이 익혀 날로 씀에 편안케 하고자 할 따름이니라"
```

## C03 · 단어와 ID

```python
# 문장에서 단어 목록과 단어↔ID 사전을 만든다.
def data_preprocessing(data):
    # 한글 음절 이외의 문자를 공백으로 바꾼다. 영어·숫자도 없어진다.
    data = re.sub('[^가-힣]', ' ', data)
    # 공백으로 나눈 단어를 원래 순서대로 저장한다. 토큰은 43개다.
    tokens = data.split()
    # 중복을 뺀 단어 종류 42개다. set의 나열 순서는 고정되지 않는다.
    vocab = list(set(tokens))
    # 고유 단어 종류의 개수다. 원핫 벡터의 길이가 된다.
    vocab_size = len(vocab)

    # 단어 → 정수 ID 사전이다. Word와 Word_to_ix는 대문자로 시작한다.
    Word_to_ix = {Word: i for i, Word in enumerate(vocab)}
    # 정수 ID → 단어 사전이다. 출력한 번호를 글자로 복원한다.
    ix_to_Word = {i: Word for i, Word in enumerate(vocab)}

    # 단어 목록·사전 크기·두 사전을 반환한다.
    return tokens, vocab_size, Word_to_ix, ix_to_Word
```

## C04 · 활성화 함수와 미분

```python
# 게이트 값을 0~1로 바꾸는 함수다. input은 이번 계산에 넣는 숫자다.
def sigmoid(input):
    # sigmoid 식이다. 값이 1에 가까울수록 많이 통과시킨다.
    return 1 / (1 + np.exp(-input))

# sigmoid를 이미 통과한 값을 받아 미분을 계산한다.
def sigmoid_derivative(input):
    # sigmoid 출력 s의 미분은 s(1-s)다.
    return input * (1 - input)

# 후보 기억 등을 -1~1로 바꾼다. derivative 인자는 실제 사용하지 않는다.
def tanh(input, derivative=False):
    # 배열의 숫자마다 tanh를 적용한다.
    return np.tanh(input)

# tanh를 이미 통과한 값을 받아 미분을 계산한다.
def tanh_derivative(input):
    # tanh 출력 h의 미분은 1-h²다.
    return 1 - input ** 2

# 후보 단어별 점수를 확률로 바꾸는 함수다.
def softmax(input):
    # 지수값의 합으로 나눈다. 큰 점수에서는 넘침이 생길 수 있어 수정했다.
    return np.exp(input) / np.sum(np.exp(input))
```

## C05 · 그림 표시 · 모델 계산 밖

```python
# 노트북에서 그림을 보여 주는 도구다. 모델 계산과는 별개다.
from IPython.display import Image, display

# Colab에 따로 올린 그림을 표시한다. 파일이 없으면 이 셀만 건너뛴다.
display(Image(filename="/content/lstm설명.png"))
```

`/content/lstm설명.png`는 저장소 코드만으로 생기지 않는다. 계산과 무관한 표시 셀이므로 Python 내보내기에서는 이 셀만 주석 처리했다.

## C06 · LSTM 클래스 전체

클래스의 순서는 **초기화 → reset → forward → backward → train → test**다. 게이트 계산 핵심은 [보고서](README.md)에서 먼저 읽을 수 있다.

<details>
<summary><strong>LSTM 클래스 전체 펼치기 · 줄별 주석</strong></summary>

```python
# 가중치·기억·학습·평가를 묶는 LSTM 클래스다.
class LSTM:
    # 모델을 만들 때 설정과 가중치를 준비한다. input_size는 h와 x를 합친 크기다.
    def __init__(self, input_size, hidden_size, output_size, num_epochs, learning_rate):

        # 가중치를 얼마나 움직일지 정하는 학습률을 보관한다.
        self.learning_rate = learning_rate
        # h와 셀 상태에 들어갈 숫자의 개수를 저장한다. 원본은 25다.
        self.hidden_size = hidden_size
        # 전체 문장을 반복 학습할 횟수를 저장한다. 원본은 1000이다.
        self.num_epochs = num_epochs

        # forget 게이트 가중치 25×67이다. 결합 벡터 X를 입력받는다. 작은 난수로 시작한다.
        self.Wf = np.random.randn(hidden_size, input_size)*0.1
        # forget 게이트 편향 25×1을 0으로 시작한다. 학습 때 바뀐다.
        self.bf = np.zeros((hidden_size, 1))

        # input 게이트 가중치 25×67이다. 결합 벡터 X를 입력받는다. 작은 난수로 시작한다.
        self.Wi = np.random.randn(hidden_size, input_size)*0.1
        # input 게이트 편향 25×1을 0으로 시작한다. 학습 때 바뀐다.
        self.bi = np.zeros((hidden_size, 1))

        # 후보 기억 가중치 25×67이다. 결합 벡터 X를 입력받는다. 작은 난수로 시작한다.
        self.Wc = np.random.randn(hidden_size, input_size)*0.1
        # 후보 기억 편향 25×1을 0으로 시작한다. 학습 때 바뀐다.
        self.bc = np.zeros((hidden_size, 1))

        # output 게이트 가중치 25×67이다. 결합 벡터 X를 입력받는다. 작은 난수로 시작한다.
        self.Wo = np.random.randn(hidden_size, input_size)*0.1
        # output 게이트 편향 25×1을 0으로 시작한다. 학습 때 바뀐다.
        self.bo = np.zeros((hidden_size, 1))

        # 출력 가중치 42×25다. h를 다음 단어 후보 점수 42개로 바꾼다.
        self.Wy = np.random.randn(output_size, hidden_size)
        # 출력 편향 42×1이다. 각 후보 점수에 더하는 학습 가능한 숫자다.
        self.by = np.zeros((output_size, 1))

    # 새 문장을 시작할 때 기억과 중간 계산 저장 공간을 준비한다.
    def reset(self):
        # 각 시점의 [이전 h; 현재 원핫 x]를 저장할 사전이다.
        self.X = {}

        # 첫 단어 직전의 은닉 상태 h를 25×1의 0으로 둔다.
        self.HS = {-1: np.zeros((self.hidden_size, 1))}
        # 첫 단어 직전의 셀 상태를 25×1의 0으로 둔다.
        self.CS = {-1: np.zeros((self.hidden_size, 1))}

        # 새로 넣을 후보 기억을 저장한다. 셀 상태 CS와 구분한다.
        self.C = {}
        # 각 시점의 output 게이트 값을 저장한다.
        self.O = {}
        # 각 시점의 forget 게이트 값을 저장한다.
        self.F = {}
        # 각 시점의 input 게이트 값을 저장한다.
        self.I = {}
        # 출력용 사전을 준비하지만 forward는 별도의 지역 목록 outputs를 쓴다.
        self.outputs = {}

    # 단어 ID 목록을 순서대로 읽으며 다음 단어 점수들을 구한다.
    def forward(self, inputs):

        # 현재 단어의 원핫 벡터를 보관한다.
        x = {}
        # 각 시점의 후보 점수 42×1을 순서대로 모은다.
        outputs = []
        # 단어를 앞에서부터 한 번씩 읽는다.
        for t in range(len(inputs)):
            # 사전 크기 42의 원핫 열벡터를 0으로 만든다. vocab_size는 함수 밖 변수다.
            x[t] = np.zeros((vocab_size , 1))
            # 현재 단어의 ID 자리에만 1을 놓는다.
            x[t][inputs[t]] = 1
            # 이전 h(25×1) 아래에 x(42×1)를 이어 67×1 벡터를 만든다.
            self.X[t] = np.concatenate((self.HS[t - 1], x[t]))

            # f_t = sigmoid(W_f [h이전;x] + b_f). 이전 셀 기억을 남길 비율이다.
            self.F[t] = sigmoid(np.dot(self.Wf, self.X[t]) + self.bf)
            # i_t = sigmoid(W_i [h이전;x] + b_i). 후보를 추가할 비율이다.
            self.I[t] = sigmoid(np.dot(self.Wi, self.X[t]) + self.bi)
            # 후보 기억 C틸다를 만든다. 아직 최종 셀 상태 CS는 아니다.
            self.C[t] = tanh(np.dot(self.Wc, self.X[t]) + self.bc)
            # o_t = sigmoid(W_o [h이전;x] + b_o). h로 드러낼 비율이다.
            self.O[t] = sigmoid(np.dot(self.Wo, self.X[t]) + self.bo)

            # 새 셀 기억 = 남긴 이전 기억 + 추가한 후보 기억. *는 같은 자리끼리 곱한다.
            self.CS[t] = self.F[t] * self.CS[t - 1] + self.I[t] * self.C[t]
            # h_t = o_t * tanh(셀 상태). 출력과 다음 시점 게이트 계산에 쓸 상태다.
            self.HS[t] = self.O[t] * tanh(self.CS[t])

            # h를 후보 단어 점수로 바꿔 목록에 추가한다. 여기서는 아직 softmax를 안 한다.
            outputs += [np.dot(self.Wy, self.HS[t]) + self.by]

        # 길이 42인 목록을 반환한다. 각 원소는 다음 단어 점수 42×1이다.
        return outputs

    # 출력 오차로 가중치를 수정한다. 여기 inputs는 원핫이 아니라 결합 벡터 self.X다.
    def backward(self, errors, inputs):
        # 해당 가중치와 편향의 기울기 합계를 0에서 시작한다. 원래 가중치는 그대로다.
        dLdWf, dLdbf = 0, 0
        # 해당 가중치와 편향의 기울기 합계를 0에서 시작한다. 원래 가중치는 그대로다.
        dLdWi, dLdbi = 0, 0
        # 해당 가중치와 편향의 기울기 합계를 0에서 시작한다. 원래 가중치는 그대로다.
        dLdWc, dLdbc = 0, 0
        # 해당 가중치와 편향의 기울기 합계를 0에서 시작한다. 원래 가중치는 그대로다.
        dLdWo, dLdbo = 0, 0
        # 해당 가중치와 편향의 기울기 합계를 0에서 시작한다. 원래 가중치는 그대로다.
        dLdWy, dLdby = 0, 0

        # 뒤 시점에서 오는 h·셀 경로의 기울기를 각각 0으로 시작한다.
        dh_next, dc_next = np.zeros_like(self.HS[0]), np.zeros_like(self.CS[0])
        # 마지막 단어부터 첫 단어까지 거슬러 간다.
        for t in reversed(range(len(inputs))):
            # 이번 위치의 확률 - 정답 원핫이다. 출력 점수에 대한 손실 기울기다.
            error = errors[t]

            # 출력 가중치 Wy의 기울기를 누적한다.
            dLdWy += np.dot(error, self.HS[t].T)
            # 출력 편향 by의 기울기는 출력 오차다.
            dLdby += error

            # 이번 출력에서 온 영향과 뒤 시점 h에서 온 영향을 합친다.
            dLdHS = np.dot(self.Wy.T, error) + dh_next

            # h 식을 거슬러 output 게이트 입력의 기울기를 구한다.
            dLdo = tanh(self.CS[t]) * dLdHS * sigmoid_derivative(self.O[t])
            # output 게이트 가중치 기울기를 누적한다. inputs[t]는 67×1 결합 벡터다.
            dLdWo += np.dot(dLdo, inputs[t].T)
            # output 게이트 편향 기울기를 누적한다.
            dLdbo += dLdo

            # h를 통한 영향과 뒤 시점 셀 경로의 영향을 더해 셀 기울기를 구한다.
            dLdCS = tanh_derivative(tanh(self.CS[t])) * self.O[t] * dLdHS + dc_next

            # 이전 셀 값과 sigmoid 미분을 곱해 forget 게이트의 기울기를 구한다.
            dLdf = dLdCS * self.CS[t - 1] * sigmoid_derivative(self.F[t])
            # forget 게이트 가중치 기울기를 누적한다. inputs[t]는 67×1 결합 벡터다.
            dLdWf += np.dot(dLdf, inputs[t].T)
            # forget 게이트 편향 기울기를 누적한다.
            dLdbf += dLdf

            # 후보 기억과 sigmoid 미분을 곱해 input 게이트의 기울기를 구한다.
            dLdi = dLdCS * self.C[t] * sigmoid_derivative(self.I[t])
            # input 게이트 가중치 기울기를 누적한다. inputs[t]는 67×1 결합 벡터다.
            dLdWi += np.dot(dLdi, inputs[t].T)
            # input 게이트 편향 기울기를 누적한다.
            dLdbi += dLdi

            # input 비율과 tanh 미분을 곱해 후보 기억 입력의 기울기를 구한다.
            dLdc = dLdCS * self.I[t] * tanh_derivative(self.C[t])
            # 후보 기억 가중치 기울기를 누적한다. inputs[t]는 67×1 결합 벡터다.
            dLdWc += np.dot(dLdc, inputs[t].T)
            # 후보 기억 편향 기울기를 누적한다.
            dLdbc += dLdc

            # 네 갈래에서 온 기울기를 모두 더해 결합 벡터 X 쪽으로 돌려보낸다.
            d_z = np.dot(self.Wf.T, dLdf) + np.dot(self.Wi.T, dLdi) + np.dot(self.Wc.T, dLdc) + np.dot(self.Wo.T, dLdo)

            # 결합 벡터의 앞 25칸은 이전 h였으므로 그 부분의 기울기를 앞 시점에 보낸다.
            dh_next = d_z[:self.hidden_size, :]
            # 셀 상태를 따라 앞 시점으로 보낼 기울기다. 수업의 forget 경로와 대응한다.
            dc_next = self.F[t] * dLdCS

        # 모든 시점의 합산이 끝난 기울기 10개를 하나씩 꺼낸다.
        for d_ in (dLdWf, dLdbf, dLdWi, dLdbi, dLdWc, dLdbc, dLdWo, dLdbo, dLdWy, dLdby):
            # 각 기울기 숫자를 [-1,1] 범위로 제한한다. LSTM 원본은 합친 뒤 제한한다.
            np.clip(d_, -1, 1, out=d_)

        # 현재 가중치 또는 편향에서 학습률×기울기를 뺀다. (-1)이 빼기 역할이다.
        self.Wf += dLdWf * self.learning_rate * (-1)
        # 현재 가중치 또는 편향에서 학습률×기울기를 뺀다. (-1)이 빼기 역할이다.
        self.bf += dLdbf * self.learning_rate * (-1)

        # 현재 가중치 또는 편향에서 학습률×기울기를 뺀다. (-1)이 빼기 역할이다.
        self.Wi += dLdWi * self.learning_rate * (-1)
        # 현재 가중치 또는 편향에서 학습률×기울기를 뺀다. (-1)이 빼기 역할이다.
        self.bi += dLdbi * self.learning_rate * (-1)

        # 현재 가중치 또는 편향에서 학습률×기울기를 뺀다. (-1)이 빼기 역할이다.
        self.Wc += dLdWc * self.learning_rate * (-1)
        # 현재 가중치 또는 편향에서 학습률×기울기를 뺀다. (-1)이 빼기 역할이다.
        self.bc += dLdbc * self.learning_rate * (-1)

        # 현재 가중치 또는 편향에서 학습률×기울기를 뺀다. (-1)이 빼기 역할이다.
        self.Wo += dLdWo * self.learning_rate * (-1)
        # 현재 가중치 또는 편향에서 학습률×기울기를 뺀다. (-1)이 빼기 역할이다.
        self.bo += dLdbo * self.learning_rate * (-1)

        # 현재 가중치 또는 편향에서 학습률×기울기를 뺀다. (-1)이 빼기 역할이다.
        self.Wy += dLdWy * self.learning_rate * (-1)
        # 현재 가중치 또는 편향에서 학습률×기울기를 뺀다. (-1)이 빼기 역할이다.
        self.by += dLdby * self.learning_rate * (-1)

    # 실제 단어 순서와 한 칸 뒤의 정답 단어로 학습한다.
    def train(self, inputs, labels):
        # 전체 학습을 1000번 반복하며 진행률을 표시한다.
        for _ in tqdm(range(self.num_epochs)):
            # 매 epoch 시작에 h와 셀 상태를 0으로 초기화한다.
            self.reset()
            # 입력 단어들을 원본의 대문자 사전 Word_to_ix로 ID 변환한다.
            input_idx = [Word_to_ix[input] for input in inputs]
            # 전체 입력을 읽고 위치별 다음 단어 점수를 받는다.
            predictions = self.forward(input_idx)

            # 출력 위치별 오차를 모을 목록이다.
            errors = []
            # 각 위치의 점수와 정답을 비교한다.
            for t in range(len(predictions)):
                # 점수를 확률로 바꿔 오차 목록에 넣는다.
                errors += [softmax(predictions[t])]
                # 정답 위치에서 1을 빼 p-정답 원핫을 만든다.
                errors[-1][Word_to_ix[labels[t]]] -= 1

            # 출력 오차와 결합 벡터를 넘겨 역전파와 가중치 갱신을 한다.
            self.backward(errors, self.X)

    # 실제 입력 단어들을 읽게 한 뒤 위치별 다음 단어를 예측한다.
    def test(self, inputs, labels):
        # 맞힌 개수를 셀 변수다. 원본은 비율 계산·출력을 하지 않는다.
        accuracy = 0
        # 이름은 probabilities지만 forward 반환값은 확률이 아니라 점수다.
        probabilities = self.forward([Word_to_ix[input] for input in inputs])

        # 표시할 원문 문자열을 준비한다.
        gt = ''
        # 원본은 출력 맨 앞을 나라의로 고정한다. 다른 자료에는 맞지 않는다.
        output = '나라의 '
        # 정답 단어 위치별로 예측을 확인한다.
        for q in range(len(labels)):
            # 점수를 확률로 바꿔 최대 후보 ID를 고르고 단어로 복원한다.
            prediction = ix_to_Word[np.argmax(softmax(probabilities[q].reshape(-1)))]
            # 실제값 문자열에 정답 labels가 아닌 입력 inputs를 붙인다. 표시에 주의한다.
            gt += inputs[q] + ' '
            # 예측 단어를 표시 문자열에 붙인다.
            output += prediction + ' '

            # 예측과 실제 다음 단어가 같은지 확인한다.
            if prediction == labels[q]:
                # 맞힌 개수를 하나 늘린다. 원본 함수는 이 값을 출력·반환하지 않는다.
                accuracy += 1

        # 입력 단어 문자열을 실제값이라는 이름으로 출력한다.
        print('실제값: ', gt)
        # 고정된 나라의와 위치별 예측을 출력한다. 자기회귀 생성 결과는 아니다.
        print('예측값: ', output)
```

</details>

**C와 CS 구분:** `self.C[t]`는 새 후보, `self.CS[t]`는 누적한 셀 상태다. `backward(errors, self.X)`에서 `inputs[t]`는 문자열이나 원핫이 아니라 **[h;x] 결합 벡터**다.

**평가 주의:** `test`의 변수 `probabilities`에는 실제로 점수가 들어 있다. 학습한 정답 단어를 입력하는 평가여서, 방금 예측한 단어를 다시 넣는 생성과 다르다.

## C07 · 모델 만들기·학습·같은 문장 평가

```python
# h와 셀 상태에 숫자 25개씩 둔다.
hidden_size = 25

# 학습 문장의 토큰·사전 크기·사전 두 개를 만든다.
tokens, vocab_size, Word_to_ix, ix_to_Word = data_preprocessing(data)
# 입력 42개와 한 칸 뒤의 정답 42개를 만든다.
train_X, train_y = tokens[:-1], tokens[1:]

# 결합 입력 67, h 25, 후보 42인 모델을 만든다. 전체 문장을 1000번 학습한다.
lstm = LSTM(input_size=vocab_size + hidden_size, hidden_size=hidden_size, output_size=vocab_size, num_epochs=1000,
            # 학습률 0.05 설정을 마치고 모델 생성을 끝낸다.
            learning_rate=0.05)

# 방금 만든 문장과 정답으로 가중치를 학습한다.
lstm.train(train_X, train_y)

# 학습에 쓴 바로 그 문장으로 확인한다. 새 문장 평가가 아니다.
lstm.test(train_X, train_y)
```
