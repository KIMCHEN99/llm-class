<p align="center"><img src="assets/llm-class.svg" alt="LLM CLASS · 수업 수식에서 실행과 실험까지" width="100%"></p>

# 수식에서 코드로, 코드에서 실험으로

수업 원본의 **실제 코드**를 읽고, 작은 숫자로 계산한 뒤 수정한 내용을 실행으로 확인했다. RNN·LSTM·BERT 모두 **개념 → 줄별 주석 → 수정 전후 → 실험 기록** 순서로 읽을 수 있다.

| 모델 | 먼저 읽기 | 코드 전체 | 바꾼 이유와 코드 | 실행 결과 |
| :--- | :--- | :--- | :--- | :--- |
| **01 · RNN** | [수식과 코드](models/rnn/README.md) | [13개 셀 주석](models/rnn/source-walkthrough.md) | [수정 전후](models/rnn/changes.md) | [검산·실험](models/rnn/experiments.md) |
| **02 · LSTM** | [게이트와 셀 상태](models/lstm/README.md) | [7개 셀 주석](models/lstm/source-walkthrough.md) | [수정 전후](models/lstm/changes.md) | [검산·실험](models/lstm/experiments.md) |
| **03 · BERT** | [토큰에서 문장 분류까지](models/bert/README.md) | [6개 셀 주석](models/bert/source-walkthrough.md) | [수정 전후](models/bert/changes.md) | [실제 모델 실험](models/bert/experiments.md) |

### 같은 ‘언어 모델 코드’여도 이번 과제의 출력은 다르다

| 수업 예제 | 입력을 처리하는 방법 | 이번 코드가 내는 출력 |
| :--- | :--- | :--- |
| RNN | 이전 은닉 상태와 현재 단어를 합친다. | 다음 단어의 점수·확률 |
| LSTM | h와 셀 상태를 게이트로 조절하며 읽는다. | 다음 단어의 점수·확률 |
| BERT | 질문 안 토큰의 앞뒤 관계를 Attention으로 계산한다. | 도서관·장학금·수강신청 점수 3개 |

각 보고서에는 학습에 쓴 자료, 평가 자료, 실행 조건과 실제 결과를 적었다. 그래프는 결과 JSON에서 만들었다. 설명용 작은 배열, 이론적 계산, 실제 측정값을 구분했다.

개인 챗봇은 코드 분석 다음 단계로 남겨 두었다.

출처: [수업 원본 저장소](https://github.com/jiyeonlee-2930/HandsOn-LLM). 보고서별로 분석한 버전과 재현 명령을 기록했다.
