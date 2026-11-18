# VanillaRNN 원본 코드 줄별 해설

[← RNN 보고서](README.md) · [수업 노트북](<https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb>)

코드 셀만 위에서부터 C01~C13으로 셉니다. **줄 번호는 셀 내부 기준**이며, 번호를 누르면 GitHub 원본의 해당 줄이 열립니다. 실행에 쓰이는 줄을 설명했습니다. C02의 여러 줄 문자열은 한 항목으로 묶었습니다.

> [!NOTE]
> 수업 수식에서 $W_x$는 `U`, $W_h$는 `W`입니다. 원본 `feedforward`는 은닉 편향 $b_h$를 생략합니다. [숫자를 넣어 확인한 결과](README.md#4-실제로-출력해-본-숫자)

<details>
<summary><strong>C01 · 라이브러리</strong></summary>

| 줄 | 코드에서 찾을 표현 | 하는 일 |
| --- | --- | --- |
| [L01](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L40) | `numpy as np` | 원핫, 행렬 곱, 활성화 함수를 계산합니다. |
| [L02](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L41) | `re` | 문자열에서 한글 밖의 문자를 골라냅니다. |

</details>

<details>
<summary><strong>C02 · 학습 문장</strong></summary>

| 줄 | 코드에서 찾을 표현 | 하는 일 |
| --- | --- | --- |
| [L01](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L47) | `data` | 훈민정음 서문의 현대어 문장을 저장합니다. 셀 2~3행은 이 문자열의 본문과 닫는 따옴표입니다. |

</details>

<details>
<summary><strong>C03 · 토큰과 사전 만들기</strong></summary>

| 줄 | 코드에서 찾을 표현 | 하는 일 |
| --- | --- | --- |
| [L01](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L60) | `data_preprocessing(data)` | 원문을 모델용 자료로 바꾸는 함수입니다. |
| [L02](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L61) | `re.sub` | 한글 음절 이외의 문자를 공백으로 바꿉니다. |
| [L03](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L62) | `split()` | 공백을 기준으로 토큰을 나눕니다. |
| [L04](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L63) | `list(set(tokens))` | 중복 없는 단어 목록을 만듭니다. 고정된 ID 순서가 필요하면 정렬합니다. |
| [L05](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L64) | `len(vocab)` | 이 노트북의 고유 단어 수는 42개입니다. |
| [L07](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L66) | `word_to_ix` | 단어별 정수 ID를 만듭니다. |
| [L08](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L67) | `ix_to_word` | 정수 ID에서 단어를 찾게 합니다. |
| [L10](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L69) | `return` | 순서 있는 토큰, 사전 크기, 두 방향의 사전을 돌려줍니다. |

</details>

<details>
<summary><strong>C04 · 행렬 세 개 만들기</strong></summary>

| 줄 | 코드에서 찾을 표현 | 하는 일 |
| --- | --- | --- |
| [L01](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L80) | `init_weights` | 은닉 크기와 사전 크기에 맞춰 행렬을 만듭니다. |
| [L02](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L81) | `U` | 수식의 $W_x$입니다. 현재 단어를 은닉 차원으로 변환하며 100×42입니다. |
| [L03](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L82) | `W` | 수식의 $W_h$입니다. 이전 은닉 상태를 변환하며 100×100입니다. |
| [L04](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L83) | `V` | 현재 상태를 후보 점수로 바꿉니다. 모양은 42×100입니다. |
| [L05](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L84) | `return U,W,V` | 초기 행렬 세 개를 반환합니다. 각 행렬은 무작위 값에 0.01을 곱해 시작합니다. |

</details>

<details open>
<summary><strong>C05 · 순전파와 손실</strong></summary>

| 줄 | 코드에서 찾을 표현 | 하는 일 |
| --- | --- | --- |
| [L01](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L95) | `feedforward` | 하나의 입력 구간을 읽고 정답 토큰별 손실을 구합니다. |
| [L02](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L96) | `loss = 0` | 이번 구간의 손실 합을 0에서 시작합니다. |
| [L03](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L97) | `xs, hs, ps, ys` | 입력, 은닉 상태, 확률, 점수를 위치별로 저장합니다. |
| [L04](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L98) | `hs[-1]` | 구간 직전 상태를 복사합니다. 여기서 −1은 딕셔너리 키입니다. |
| [L05](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L99) | `range(seq_len)` | 원본 설정에 따라 세 토큰을 읽습니다. |
| [L06](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L100) | `np.zeros` | 후보 수 42개의 원핫 칸을 모두 0으로 만듭니다. |
| [L07](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L101) | `inputs[i]` | 현재 단어의 ID에 해당하는 칸을 1로 바꿉니다. |
| [L08](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L102) | `hs[i]` | `U @ xs[i]`와 `W @ hs[i - 1]`을 더하고 tanh를 적용합니다. 수식에서 은닉 편향을 0으로 둔 계산입니다. |
| [L09](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L103) | `ys[i]` | 현재 은닉 상태에서 후보별 점수 42개를 만듭니다. |
| [L10](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L104) | `ps[i]` | 각 후보의 exp를 전체 exp 합으로 나눕니다. |
| [L11](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L105) | `targets[i]` | 정답 후보 확률에 −log를 적용해 손실에 더합니다. |
| [L12](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L106) | `return` | 손실과 역전파에 쓸 확률·상태·입력을 반환합니다. |

</details>

<details>
<summary><strong>C06 · 역전파</strong></summary>

| 줄 | 코드에서 찾을 표현 | 하는 일 |
| --- | --- | --- |
| [L01](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L117) | `backward(ps, hs, xs)` | 위치별 출력 오차에서 기울기를 구합니다. 정답은 함수 밖의 `targets`를 읽습니다. |
| [L05](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L121) | `dV` | 출력 행렬의 기울기 합을 준비합니다. |
| [L06](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L122) | `dW` | 은닉 전이 행렬의 기울기 합을 준비합니다. |
| [L07](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L123) | `dU` | 입력 행렬의 기울기 합을 준비합니다. |
| [L09](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L125) | `i` 역순 | 마지막 출력부터 각 출력의 기여를 계산합니다. |
| [L10](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L126) | `output` | 정답 원핫에 쓸 0 벡터입니다. |
| [L11](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L127) | `output[targets[i]]` | 정답 위치만 1로 바꿉니다. |
| [L12](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L128) | `ps[i] - output` | 확률에서 정답 원핫을 빼고 `ps[i]`에 기울기를 덮어씁니다. |
| [L14](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L130) | `dV_step_i` | 지금 출력이 `V`에 준 변화량을 구합니다. |
| [L16](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L132) | `dV` 누적 | 이번 위치에서 얻은 `V` 기울기를 합칩니다. |
| [L25](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L141) | `delta_recent` | 현재 출력의 오차를 h 쪽으로 되돌리고 tanh 미분을 적용합니다. |
| [L28](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L144) | `j` 역순 | 출력 i의 영향을 그보다 앞선 모든 위치까지 따로 추적합니다. |
| [L29](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L145) | `dW_ij` | 이전 상태를 이용해 현재 경로의 W 기울기를 구합니다. |
| [L31](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L147) | `dW` 누적 | 이번 W 기울기를 더합니다. |
| [L33](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L149) | `dU_ij` | 현재 원핫으로 입력 행렬의 기울기를 구합니다. |
| [L34](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L150) | `dU` 누적 | 이번 U 기울기를 더합니다. |
| [L37](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L153) | `W.T` | 경로의 기울기를 이전 h로 넘기고 그 위치의 tanh도 미분합니다. |
| [L39](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L155) | `for d in …` | 세 기울기 배열을 차례대로 고릅니다. |
| [L40](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L156) | `np.clip` | 출력 하나의 처리 직후 이미 누적된 값을 −1~1 범위로 자릅니다. |
| [L41](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L157) | `return` | 세 기울기와 구간의 마지막 은닉 상태를 돌려줍니다. 길이 계산은 함수 밖의 `inputs`를 참조합니다. |

</details>

<details>
<summary><strong>C07 · 다음 단어 생성</strong></summary>

| 줄 | 코드에서 찾을 표현 | 하는 일 |
| --- | --- | --- |
| [L01](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L168) | `predict(word, length)` | 주어진 시작 단어 뒤에 정해진 개수만큼 생성합니다. |
| [L02](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L169) | `x` | 첫 단어용 원핫 벡터를 준비합니다. |
| [L03](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L170) | `word_to_ix[word]` | 시작 단어 칸을 1로 만듭니다. 사전에 없는 단어는 KeyError가 납니다. |
| [L04](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L171) | `ixes` | 생성한 ID를 담습니다. |
| [L05](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L172) | `h` | 새 생성 요청의 은닉 상태를 0으로 시작합니다. |
| [L07](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L174) | `range(length)` | 요청한 개수만큼 반복합니다. |
| [L08](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L175) | `h` 갱신 | 현재 원핫과 이전 상태로 새 상태를 계산합니다. |
| [L09](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L176) | `y` | 후보 점수를 계산합니다. |
| [L10](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L177) | `p` | 점수를 후보 확률로 바꿉니다. |
| [L11](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L178) | `argmax` | 가장 높은 확률의 단어 하나를 고릅니다. |
| [L12](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L179) | 새 `x` | 이전 원핫을 비웁니다. |
| [L13](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L180) | `x[ix] = 1` | 방금 고른 단어를 다음 위치의 입력으로 만듭니다. |
| [L14](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L181) | `ixes.append` | 선택한 ID를 기록합니다. |
| [L15](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L182) | `join` | ID를 단어로 바꿔 공백으로 연결합니다. |
| [L16](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L183) | `return` | 생성한 부분을 문자열로 돌려줍니다. |

</details>

<details>
<summary><strong>C08 · 학습 설정</strong></summary>

| 줄 | 코드에서 찾을 표현 | 하는 일 |
| --- | --- | --- |
| [L02](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L195) | `epochs` | 원문을 10번 순회합니다. |
| [L03](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L196) | `h_size` | 각 위치의 상태를 숫자 100개로 표현합니다. |
| [L04](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L197) | `seq_len` | 한 구간에서 세 토큰의 오차를 계산합니다. |
| [L05](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L198) | `learning_rate` | 기울기에 곱할 갱신 비율은 0.01입니다. |

</details>

<details>
<summary><strong>C09 · 데이터 준비</strong></summary>

| 줄 | 코드에서 찾을 표현 | 하는 일 |
| --- | --- | --- |
| [L01](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L209) | `data_preprocessing(data)` | 전처리 함수가 반환한 토큰, 크기, 사전 두 개를 받습니다. |

</details>

<details>
<summary><strong>C10 · ID 사전 확인</strong></summary>

| 줄 | 코드에서 찾을 표현 | 하는 일 |
| --- | --- | --- |
| [L01](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L220) | `ix_to_word` | 노트북의 마지막 표현식으로 ID→단어 대응을 표시합니다. |

</details>

<details>
<summary><strong>C11 · 가중치 초기화</strong></summary>

| 줄 | 코드에서 찾을 표현 | 하는 일 |
| --- | --- | --- |
| [L01](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L231) | `init_weights` | 현재 사전 및 은닉 크기로 U·W·V를 생성합니다. |

</details>

<details>
<summary><strong>C12 · 실제 학습 실행</strong></summary>

| 줄 | 코드에서 찾을 표현 | 하는 일 |
| --- | --- | --- |
| [L01](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L242) | `p = 0` | 초기 위치를 둡니다. 안쪽 반복문에서 `p`가 다시 설정됩니다. |
| [L02](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L243) | `hprev` | 첫 학습 구간의 상태를 0으로 초기화합니다. |
| [L03](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L244) | `epoch` | 원문 순회를 총 10번 반복합니다. |
| [L05](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L246) | `range(len(tokens)-seq_len)` | 정답 위치가 있는 구간을 시작점 하나씩 밀며 조회합니다. |
| [L06](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L247) | `inputs` | 현재 위치부터 세 토큰을 정수 ID로 바꿉니다. |
| [L07](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L248) | `targets` | 한 칸 뒤에서 같은 길이의 정답 ID를 모읍니다. |
| [L09](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L250) | `feedforward` | 구간에 대해 점수와 손실을 구합니다. |
| [L11](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L252) | `backward` | 기울기와 마지막 상태를 받고, 그 상태를 바로 다음 겹친 구간으로 넘깁니다. |
| [L14](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L255) | `W -= …` | 은닉 전이 행렬을 갱신합니다. |
| [L15](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L256) | `U -= …` | 입력 변환 행렬을 갱신합니다. |
| [L16](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L257) | `V -= …` | 출력 변환 행렬을 갱신합니다. |
| [L20](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L261) | `epoch % 1` | 항상 나머지가 0이므로 매 epoch에 출력합니다. |
| [L21](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L262) | `print` | 마지막 구간에서 얻은 손실을 출력합니다. |

</details>

<details>
<summary><strong>C13 · 입력 반복</strong></summary>

| 줄 | 코드에서 찾을 표현 | 하는 일 |
| --- | --- | --- |
| [L03](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L275) | `while 1` | 사용자 입력을 계속 받습니다. |
| [L04](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L276) | `try` | 아래 입력과 생성의 실패를 처리하기 위한 구역입니다. |
| [L05](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L277) | `input` | 시작 단어를 받습니다. |
| [L06](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L278) | `== 'break'` | 종료 명령인지 비교합니다. |
| [L07](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L279) | `break` | 반복문을 끝냅니다. |
| [L08](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L280) | `predict` | 입력 단어부터 새 토큰 40개를 생성합니다. |
| [L09](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L281) | `print` | 생성 문자열을 표시합니다. |
| [L10](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L282) | `except:` | 여러 종류의 오류를 같은 방법으로 처리합니다. 오류의 구체적인 원인을 구분하기 어렵습니다. |
| [L11](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/6e44ef82f81cef42758add0756568f380d8627a6/VanillaRNN.ipynb#L283) | `print` | 실패하면 다시 시도하라는 문구를 표시합니다. |

</details>
