[← 수업 노트 홈](../README.md) · [RNN 복습](rnn.md)

# LSTM · 공책 한 권과 문지기 세 명

## 비유로 먼저

RNN은 쪽지를 매번 새로 쓰다 보니 오래된 내용을 잊는다. LSTM은 **공책(셀 상태, `CS`)** 을 하나 더 들고 다닌다. 그리고 문지기 세 명이 공책을 관리한다.

| 문지기 | 코드 | 하는 말 |
| --- | --- | --- |
| 지우개 문지기 (forget) | `F` | "옛날 공책 내용을 **얼마나 남길까?**" |
| 연필 문지기 (input) | `I` | "새 내용을 **얼마나 적을까?**" |
| 창문 문지기 (output) | `O` | "공책 중 **얼마나 밖에 보여 줄까?**" |

문지기의 대답은 모두 **0~1 사이 비율**이다. 0이면 "하나도 안 돼", 1이면 "전부 돼". (이 0~1을 만드는 함수가 sigmoid다.)

![세 게이트와 셀 상태를 실제 코드 기호로 보여 주는 그림](../assets/lstm-flow.svg)

## 1단계 · 앞 쪽지와 지금 단어를 이어 붙인다

```python
self.X[t] = np.concatenate((self.HS[t - 1], x[t]))
#                           앞 쪽지 25칸      지금 단어 42칸  → 합쳐서 67칸
```

문지기들은 모두 이 67칸짜리 묶음을 보고 판단한다.

## 2단계 · 문지기 셋과 새 내용 후보

```python
self.F[t] = sigmoid(np.dot(self.Wf, self.X[t]) + self.bf)   # 남길 비율
self.I[t] = sigmoid(np.dot(self.Wi, self.X[t]) + self.bi)   # 적을 비율
self.C[t] = tanh(np.dot(self.Wc, self.X[t]) + self.bc)      # 새로 적을 내용 후보
self.O[t] = sigmoid(np.dot(self.Wo, self.X[t]) + self.bo)   # 보여 줄 비율
```

네 줄이 모두 같은 모양이다: **가중치를 곱하고(`np.dot`) + 편향을 더하고 → 함수에 넣기.** 다른 점은 함수뿐이다.

- `sigmoid` → 0~1 (비율이니까)
- `tanh` → -1~1 (새 내용은 빼는 방향도 가능하니까)

## 3단계 · 공책을 고쳐 쓰고, 쪽지를 만든다

```python
self.CS[t] = self.F[t] * self.CS[t - 1] + self.I[t] * self.C[t]
#  새 공책     남길 비율 × 옛 공책           적을 비율 × 새 내용
self.HS[t] = self.O[t] * tanh(self.CS[t])
#  새 쪽지     보여 줄 비율 × 공책
outputs += [np.dot(self.Wy, self.HS[t]) + self.by]
#           쪽지로 다음 단어 점수 계산
```

여기서 `*`는 **같은 칸끼리 곱하기**다. 헷갈리기 쉬운 이름: `C`는 "새 내용 후보", `CS`는 "진짜 공책"이다.

## 작은 숫자로 직접 계산

공책 한 칸만 보자.

| 단계 | 계산 | 결과 |
| --- | --- | --- |
| 옛 공책 | | 0.8 |
| 지우개: 절반 남겨 | 0.5 × 0.8 | 0.4 |
| 연필: 새 내용 0.4 중 1/4만 적어 | 0.25 × 0.4 | 0.1 |
| **새 공책** | 0.4 + 0.1 | **0.5** |
| 창문: 60%만 보여 줘 | 0.6 × tanh(0.5) | **약 0.277** ← 새 쪽지 |

## 4단계 · 학습은 문지기의 판단 기준을 고치는 일

예측 확률에서 정답 원핫을 빼면 "얼마나 틀렸는지"가 나온다. 이걸 **뒤에서 앞으로** 거꾸로 따라가며 각 가중치가 얼마나 책임이 있는지 계산한다. 공책 경로로 앞 시간에 전달되는 부분은 원본의 `dc_next = self.F[t] * dLdCS`다. 그다음 `self.Wf += dLdWf * self.learning_rate * (-1)`처럼 틀린 반대 방향으로 조금 고친다.

<details>
<summary><strong>스스로 확인 · F가 0에 가까우면?</strong></summary>

`self.F[t] * self.CS[t - 1]`이 거의 0이 된다. 옛 공책을 거의 지운다는 뜻이다. 그래도 새 내용(`I * C`)이 더해지므로 새 공책이 꼭 0이 되지는 않는다.

</details>

[원본 클래스 전체](../models/lstm/source-walkthrough.md) · [실행 결과](../models/lstm/experiments.md) · [다음 · BERT 창구 고르기 →](bert.md)
