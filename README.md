# LLM 수업 복습 노트

![토큰을 읽고 다음 단어, 문장 주제, 생성 결과로 이어지는 흐름](assets/study-map.svg)

예전에 이해한 내용을 잊었을 때 다시 읽는 노트다. **예시로 동작을 떠올리고 → 수식의 이름을 코드에서 찾고 → 한 줄씩 따라 읽는다.**

> [!TIP]
> 처음이라면 [문장이 숫자로 바뀌는 과정과 Cross-Entropy](study/start.md)부터 읽으면 된다. 아래에서 궁금한 모델부터 골라도 된다.

## 기억이 안 나는 부분부터 열기

### RNN · 바로 앞에 읽은 내용은 어디에 있지?

‘나는 사과를’에서 **사과를** 읽을 때, 앞에서 ‘나는’을 읽어 만든 은닉 상태도 같이 사용한다.

```python
hs[i] = np.tanh(np.dot(U, xs[i]) + np.dot(W, hs[i - 1]))
#                      지금 단어       이전 은닉 상태
```

**`U`는 현재 단어의 가중치, `W`는 이전 상태의 가중치, `hs[i]`는 새 상태**다.

[쉬운 복습 노트 →](study/rnn.md) · [원본 13개 셀](models/rnn/source-walkthrough.md) · [수정 코드](models/rnn/changes.md) · [실행 결과](models/rnn/experiments.md)

### LSTM · 이전 기억을 얼마나 남길까?

이전 셀 상태가 `0.8`이고 남길 비율이 `0.5`라면 **`0.4`를 남긴다.** 새 후보를 조금 더해 이번 셀 상태를 만든다.

```python
self.CS[t] = self.F[t] * self.CS[t - 1] + self.I[t] * self.C[t]
# 새 셀 상태      남긴 이전 기억                새로 넣은 기억
```

[쉬운 복습 노트 →](study/lstm.md) · [원본 7개 셀](models/lstm/source-walkthrough.md) · [수정 코드](models/lstm/changes.md) · [실행 결과](models/lstm/experiments.md)

### BERT · 질문을 읽으면 무엇이 나올까?

‘장학금은 언제 받을 수 있나요?’를 읽고 **도서관·장학금·수강신청 중 하나**를 고른다.

```python
outputs = model(**test_input)                     # 질문을 읽고 주제 점수 3개 계산
pred = torch.argmax(outputs.logits, dim=1).item()   # 가장 큰 점수의 주제 번호
```

[쉬운 복습 노트 →](study/bert.md) · [원본 6개 셀](models/bert/source-walkthrough.md) · [수정 코드](models/bert/changes.md) · [실행 결과](models/bert/experiments.md)

### GPT · 다음 토큰을 어떻게 계속 이어 붙일까?

‘나는 오늘’ 뒤에 ‘학교에’를 골랐다면, 다음 계산에는 ‘나는 오늘 학교에’가 들어간다. 수업 대화에서 질문했던 **다음 토큰, Cross-Entropy, Add & LayerNorm, Linear 두 개와 GELU**를 작은 숫자로 다시 풀었다.

[GPT와 Transformer 복습 →](study/gpt.md)

### RAG · 모델이 모르는 내 카드 자료를 답에 넣으려면?

```text
질문 → (숫자·목록이면) 데이터에서 계산
     → (문장 자료면) 키워드 + 벡터 검색 → 근거를 프롬프트에 넣어 생성 → 근거와 대조 검증
```

[쉬운 복습 노트 →](study/rag.md) · [기존 RAG 실습 코드](models/conan-lens-rag/source-walkthrough.md) · [수정 코드](models/conan-lens-rag/changes.md) · [실행 결과](models/conan-lens-rag/experiments.md)

## 과제 코드와 실험으로 들어가기

개념이 떠오르면 원본과 수정 구현, 사용한 자료, 실행 명령을 확인할 수 있다. [RNN 실험 보고서](models/rnn/README.md) · [LSTM 실험 보고서](models/lstm/README.md) · [BERT 실험 보고서](models/bert/README.md) · [Conan Lens RAG 프로젝트](models/conan-lens-rag/README.md)

[수업 원본 노트북](https://github.com/jiyeonlee-2930/HandsOn-LLM)
