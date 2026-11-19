<p align="center"><img src="assets/llm-class.svg" alt="LLM CLASS · 수업 수식에서 실행과 실험까지" width="100%"></p>

# 수식에서 코드로, 코드에서 실험으로

RNN·LSTM·BERT 수업 예제를 직접 읽고, 수정한 이유와 실행 결과를 정리하는 학습 저장소다. **현재는 Vanilla RNN 분석과 실험부터 정리했다.**

| 학습 단계 | 자료 | 상태 |
| :--- | :--- | :--- |
| **01 · Vanilla RNN** | [수식과 실제 코드로 시작하기 →](models/rnn/README.md) | 분석·수정·실험 기록 |
| 02 · LSTM | RNN의 기억과 셀 상태·게이트 비교 | 다음 분석 |
| 03 · BERT | 양방향 문맥과 수업 코드 분석 | 다음 분석 |
| 04 · 개인 챗봇 | 코드 분석 이후 진행 | 보류 |

### RNN은 이 순서로 읽으면 된다

**[수업 수식 ↔ 원본 코드](models/rnn/README.md)** → **[원본 13개 셀의 줄별 주석](models/rnn/source-walkthrough.md)** → **[수정 전후 비교](models/rnn/changes.md)** → **[실험 결과](models/rnn/experiments.md)**

각 단계에 실제 코드를 싣고, 그래프는 저장된 실행 결과에서 만들었다. 작은 배열로 설명한 예시와 실제 측정값을 구분했다. 실행하지 않은 성능 개선은 결과로 적지 않았다.

출처: [수업 원본 저장소](https://github.com/jiyeonlee-2930/HandsOn-LLM). 분석한 버전과 실행 방법은 [RNN 보고서](models/rnn/README.md)에 기록했다.
