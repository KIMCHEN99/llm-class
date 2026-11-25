[← 수업 노트 홈](../README.md) · [RNN 복습](rnn.md)

# LSTM · 기억을 남기고, 넣고, 보여 준다

수업을 복습할 때 **RNN은 이전 은닉 상태를 전달하고, LSTM은 셀 상태와 게이트를 추가해 오래된 정보를 조절한다**고 이해했다. 셀 상태는 시간 순서대로 전달되고, 은닉 상태는 이번 출력과 다음 게이트 계산에 쓰인다.

![세 게이트와 셀 상태를 실제 코드 기호로 보여 주는 그림](../assets/lstm-flow.svg)

## 1. 현재 단어와 이전 은닉 상태를 이어 붙인다

```python
self.X[t] = np.concatenate((self.HS[t - 1], x[t]))
#                           이전 상태 25칸     원핫 42칸
```

식에서 이 결합 벡터를 $u_t=[h_{t-1};x_t]$라고 두면 코드에서는 `self.X[t]`에 담긴다. 원본은 67×1의 숫자 묶음을 각 게이트와 후보 계산에 보낸다.

## 2. 게이트 수식을 원본 한 줄에서 찾는다

```math
f_t=\sigma(W_fu_t+b_f),\qquad i_t=\sigma(W_iu_t+b_i)
```

```python
self.F[t] = sigmoid(np.dot(self.Wf, self.X[t]) + self.bf)
self.I[t] = sigmoid(np.dot(self.Wi, self.X[t]) + self.bi)
self.C[t] = tanh(np.dot(self.Wc, self.X[t]) + self.bc)
self.O[t] = sigmoid(np.dot(self.Wo, self.X[t]) + self.bo)
```

| 실제 코드의 결과 | 수식 | 뜻 |
| --- | --- | --- |
| `self.F[t]` | $f_t$ | 이전 셀 기억을 남길 비율을 구한다. `Wf`를 곱하고 `bf`를 더한 뒤 sigmoid를 적용한다. |
| `self.I[t]` | $i_t$ | 이번 후보를 추가할 비율이다. |
| `self.C[t]` | $\widetilde C_t$ | 이번에 추가할 후보 값이다. tanh를 써서 음수도 가능하다. |
| `self.O[t]` | $o_t$ | 셀 상태를 은닉 상태로 얼마나 드러낼지 정한다. |

## 3. 셀 상태를 만들고, 밖으로 보일 부분을 정한다

```math
C_t=f_t\odot C_{t-1}+i_t\odot\widetilde C_t,\qquad h_t=o_t\odot\tanh(C_t)
```

```python
self.CS[t] = self.F[t] * self.CS[t - 1] + self.I[t] * self.C[t]
#               이전 기억 × 남길 비율        후보 × 넣을 비율
self.HS[t] = self.O[t] * tanh(self.CS[t])
#             보여 줄 비율     업데이트된 셀 상태
outputs += [np.dot(self.Wy, self.HS[t]) + self.by]
#                 새 은닉 상태에서 다음 단어의 점수 계산
```

`*`는 같은 칸끼리 곱한다. **후보 기억**은 `C`에, **실제 셀 상태** $C_t$는 `CS`에 담긴다.

셀 상태 한 칸을 `0.8`, 남길 비율을 `0.5`로 놓으면 `0.4`가 남는다. 새 후보 `0.4` 중 `0.25`만 넣으면 `0.1`을 더한다. **새 셀 상태**는 `0.5`다. 보여 줄 비율이 `0.6`이면 **새 은닉 상태**는 `0.6 × tanh(0.5) ≈ 0.277`이다.

## 4. 학습에서 바뀌는 것은 게이트의 가중치다

예측 확률에서 정답 원핫을 빼고 뒤에서 앞으로 오차의 영향을 계산한다. 셀 상태 경로에서 앞 시간으로 전달되는 기울기는 원본의 `dc_next = self.F[t] * dLdCS`에서 볼 수 있다. 업데이트에서는 `self.Wf += dLdWf * self.learning_rate * (-1)`처럼 기울기만큼 가중치를 조정한다.

<details>
<summary><strong>혼자 확인하기 · F가 0에 가까우면 어떤 부분이 줄어들까?</strong></summary>

`self.F[t] * self.CS[t - 1]`이 작아진다. 전체 새 셀 상태는 새 후보를 더한 결과이므로, 새 후보에 따라 다른 값이 될 수 있다.

</details>

[원본 클래스 전체](../models/lstm/source-walkthrough.md) · [실행 결과](../models/lstm/experiments.md) · [다음 · BERT 문장 분류 →](bert.md)
