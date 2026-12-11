# LLM 수업 복습 노트

![토큰을 읽고 다음 단어, 문장 주제, 생성 결과로 이어지는 흐름](assets/study-map.svg)

수업 코드를 한 줄씩 다시 읽으면서 **"이 줄은 무슨 일을 하지?"** 를 내 말로 적은 노트다. 어려운 말은 쓰지 않고, 처음 보는 사람도 따라올 수 있게 작은 숫자 예시로 풀었다.

> [!TIP]
> 읽는 순서: **① 그림 같은 비유로 감을 잡고 → ② 작은 숫자로 직접 계산해 보고 → ③ 진짜 코드 한 줄을 찾는다.**
> 처음이라면 [컴퓨터는 글자를 어떻게 읽을까?](study/start.md)부터 보면 된다.

## 앱으로 직접 써 보기 · Conan Lens

> [!IMPORTANT]
> **[Conan Lens 열기 →](https://selection-sustainable-pulling-duration.trycloudflare.com)**
>
> - 시연용 임시 주소다. 내 PC에서 직접 돌리고 있어서 PC가 켜져 있을 때만 열리고, 서버를 다시 켜면 주소가 바뀐다 (바뀌면 이 링크를 고친다).
> - **로그인하면** AI 화면(홈의 AI 버튼, 또는 주소 뒤에 `/ai`)에서 이 저장소의 [RAG 프로젝트](models/conan-lens-rag/README.md)가 실제로 답한다. 카드 규칙·상품 질문은 자료를 찾아 답하고, "내가 못 모은 카드 몇 종?" 같은 숫자 질문은 내 컬렉션 표에서 직접 센다.
> - 로그인 없이 **체험 모드**로 둘러볼 수도 있다. 체험 모드에서는 AI 답변이 열리지 않는다.
> - 유료 판매·결제는 서버에서 막아 두었다. 카드 등록, 컬렉션, 교환 글·채팅만 쓸 수 있다.

## 한 장으로 보는 전체 흐름

```text
글자 → 조각으로 자르기(토큰) → 번호 붙이기 → 숫자 계산 → 정답 맞히기 → 틀린 만큼 고치기
```

| 모델 | 한 줄 비유 | 기억할 코드 한 줄 |
| --- | --- | --- |
| RNN | 앞 내용을 쪽지에 적어 다음 사람에게 넘기는 **이어 달리기** | `hs[i] = np.tanh(np.dot(U, xs[i]) + np.dot(W, hs[i - 1]))` |
| LSTM | 쪽지 대신 **공책**을 쓰고, 지울지·적을지·보여 줄지 정하는 **문지기 3명** | `self.CS[t] = self.F[t] * self.CS[t - 1] + self.I[t] * self.C[t]` |
| BERT | 문장 **전체를 한 번에** 읽고 "이건 무슨 주제야?" 고르기 | `pred = torch.argmax(outputs.logits, dim=1).item()` |
| GPT | **끝말잇기**처럼 다음 말을 하나씩 골라 이어 붙이기 | `ids = concatenate(ids, next_id)` (개념 코드) |
| RAG | 시험 볼 때 **오픈북**처럼 자료를 찾아 보고 답하기 | 질문 → 자료 찾기 → 자료 + 질문을 같이 넣고 답하기 |

## 모델별 노트

### RNN · 바로 앞에 읽은 내용은 어디에 있지?

‘나는 사과를’에서 **사과를**을 읽을 때, 앞에서 ‘나는’을 읽고 적어 둔 **쪽지(은닉 상태)** 를 같이 본다.

```python
hs[i] = np.tanh(np.dot(U, xs[i]) + np.dot(W, hs[i - 1]))
#                      지금 단어      앞에서 넘겨받은 쪽지
```

[쉬운 노트 →](study/rnn.md) · [원본 코드 13개 셀](models/rnn/source-walkthrough.md) · [고친 코드](models/rnn/changes.md) · [실행 결과](models/rnn/experiments.md)

### LSTM · 오래된 기억을 얼마나 남길까?

공책에 `0.8`만큼 적혀 있고 "절반만 남겨"라고 하면 **`0.4`가 남는다.** 여기에 새로 적을 내용을 조금 더한다.

```python
self.CS[t] = self.F[t] * self.CS[t - 1] + self.I[t] * self.C[t]
# 새 공책        남길 비율 × 옛 공책         적을 비율 × 새 내용
```

[쉬운 노트 →](study/lstm.md) · [원본 코드 7개 셀](models/lstm/source-walkthrough.md) · [고친 코드](models/lstm/changes.md) · [실행 결과](models/lstm/experiments.md)

### BERT · 질문을 읽고 어느 창구로 보낼까?

‘장학금은 언제 받을 수 있나요?’를 읽고 **도서관 · 장학금 · 수강신청** 세 창구 중 하나를 고른다.

```python
outputs = model(**test_input)                       # 창구 3개에 점수 매기기
pred = torch.argmax(outputs.logits, dim=1).item()   # 점수가 제일 큰 창구 번호
```

[쉬운 노트 →](study/bert.md) · [원본 코드 6개 셀](models/bert/source-walkthrough.md) · [고친 코드](models/bert/changes.md) · [실행 결과](models/bert/experiments.md)

### GPT · 다음 말을 어떻게 계속 이어 붙일까?

‘나는 오늘’ 뒤에 ‘학교에’를 골랐다면, 다음에는 ‘나는 오늘 학교에’ 전체를 보고 또 다음 말을 고른다.

[쉬운 노트 →](study/gpt.md)

### RAG · 모델이 모르는 내 카드 정보는 어떻게 알려 줄까?

```text
질문 → (몇 장? 같은 숫자 질문이면) 표에서 직접 세기
     → (설명 질문이면) 자료 찾기 → 자료를 같이 넣고 답 만들기 → 답이 자료와 맞는지 확인
```

[쉬운 노트 →](study/rag.md) · [RAG 실습 코드](models/conan-lens-rag/source-walkthrough.md) · [고친 코드](models/conan-lens-rag/changes.md) · [실행 결과](models/conan-lens-rag/experiments.md)

## 과제 코드와 실험

개념이 떠오르면 원본 코드, 고친 코드, 쓴 자료, 실행 명령을 볼 수 있다.
[RNN 실험 보고서](models/rnn/README.md) · [LSTM 실험 보고서](models/lstm/README.md) · [BERT 실험 보고서](models/bert/README.md) · [Conan Lens RAG 프로젝트](models/conan-lens-rag/README.md)

[수업 원본 노트북](https://github.com/jiyeonlee-2930/HandsOn-LLM)
