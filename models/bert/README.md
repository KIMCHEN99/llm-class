[프로젝트 홈](../../README.md) / **03 · BERT** / [앞의 LSTM](../lstm/README.md)

# 질문을 읽고, 세 가지 주제로 나누는 BERT

**질문 → 토큰 ID → 양방향 문맥 계산 → 문장 대표 벡터 → 주제 점수 3개.**

수업에서는 BERT가 앞뒤 문맥으로 가린 단어를 맞히며 사전학습한다고 배웠다. 이번 원본 코드는 그 BERT를 가져와 **도서관·장학금·수강신청** 질문 분류에 맞게 추가 학습한다. 빈칸 맞히기나 답변 문장 생성 실습과 구분해서 읽었다.

| 읽는 순서 | 내용 |
| :--- | :--- |
| **① 이 보고서** | 배운 BERT와 이번 과제 비교 → 실제 코드 → 텐서 크기 → 학습·출력 |
| **② [원본 6개 셀](source-walkthrough.md)** | 실제 원본 코드와 한국어 줄별 주석 |
| **③ [수정 전후](changes.md)** | 평가 분리·라벨 저장·인코더 고정·특징 캐시 |
| **④ [실험 기록](experiments.md)** | 원본 미세튜닝과 수정 코드의 실제 결과 |

[수업 원본 · 고정 버전 9353e61](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/9353e614c4d5529812a1dfc6f7d8cc5f5d64b0b1/BERT_Practice.ipynb). C번호는 원본의 코드 셀 순서다. C05는 원본에서도 전부 주석 처리돼 있다.

## 1. 수업의 BERT와 원본 코드가 하는 일

| 알고 있던 개념 | 이번 코드에 적용하면 |
| :--- | :--- |
| BERT는 앞뒤 문맥을 본다. | 같은 질문의 토큰끼리 양방향 Attention을 계산한다. |
| 가린 단어를 맞히는 MLM으로 사전학습했다. | 이미 학습된 BERT 가중치를 `from_pretrained`로 가져온다. |
| 마지막 문맥 벡터를 다른 과제에 쓸 수 있다. | 문장 대표 위치 `[CLS]`를 바탕으로 **주제 3개**를 분류한다. |
| 역전파로 가중치를 학습한다. | 원본은 분류층을 포함해 **모델 전체**를 미세튜닝한다. |

```python
model_name = "google-bert/bert-base-multilingual-cased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=3
)
```

**`num_labels=3`은 단어 3개를 생성한다는 뜻이 아니다.** 질문 하나마다 도서관·장학금·수강신청 점수 3개를 만든다는 뜻이다. 분류층과 체크포인트에 없는 pooler는 새로 초기화될 수 있어 이 과제의 학습이 필요하다.

![토큰화부터 양방향 인코더와 문장 분류 출력까지](../../assets/bert-flow.svg)

## 2. 질문 문자열이 실제 텐서가 되는 과정 · C03

```python
labels = [0]*4 + [1]*4 + [2]*4 # 질문 12개의 정답
inputs = tokenizer(
    texts,
    padding=True,      # 이번 묶음의 가장 긴 질문에 맞춤
    truncation=True,   # 최대 길이를 넘으면 자름
    max_length=64,     # 특수 토큰 포함 상한
    return_tensors="pt"
)
labels = torch.tensor(labels)
```

수업 RNN·LSTM은 공백으로 단어를 나눴다. BERT는 **이 모델이 사전학습할 때 쓴 WordPiece 규칙과 사전**을 사용한다. 한글 단어 하나도 여러 토큰으로 나뉠 수 있어, 문장의 공백 개수로 토큰 길이를 셀 수 없다.

| 입력 이름 | 담긴 내용 | 예를 들어 읽으면 |
| :--- | :--- | :--- |
| `input_ids` | 토큰의 정수 이름표 | `[CLS]`, 질문 조각들, `[SEP]`, 필요하면 `[PAD]` |
| `attention_mask` | 실제 토큰=1, 패딩=0 | 패딩 칸을 문맥 참고 대상에서 제외 |
| `token_type_ids` | 문장 A/B 구분 번호 | 이번 단일 질문 입력에서는 모두 0 |
| `labels` | 문장 전체의 정답 | 도서관=0, 장학금=1, 수강신청=2 |

**`max_length=64`와 `padding=True`를 같이 줘도 항상 64칸이 되지는 않는다.** 이번 12문장 중 가장 긴 토큰 길이 L에 맞춘다. 실제 실행 결과는 **`input_ids=(12, 19)`**, 정답은 **`(12,)`**였다.

<details>
<summary><strong>‘도서관은 몇 시에 열어요?’를 실제 토큰으로 보기</strong></summary>

```text
[CLS] / 도 / ##서 / ##관은 / 몇 / 시 / ##에 / 열 / ##어 / ##요 / ? / [SEP]
```

토큰 ID: `[101, 9087, 12424, 101958, 9282, 9485, 10530, 9569, 12965, 48549, 136, 102]`

`##`가 붙은 조각은 WordPiece의 이어지는 부분을 나타낸다. 입력 ID는 의미 점수나 단어의 중요도가 아니다.

</details>

## 3. BERT 안에서는 어떤 계산을 할까?

원본 노트북에는 인코더 내부가 한 줄 `model(**inputs)`로 감춰져 있다. 사용한 Transformers의 BERT 구현을 함께 읽고, 다음 코드가 그 안에서 어떤 역할을 하는지 연결했다. 이 절의 내부 코드는 **수업 노트북의 추가 줄이 아니라 라이브러리 구현의 핵심 발췌**다.

### ① 토큰·위치·문장 종류를 더한다

```math
X=E_{\text{token}}+E_{\text{position}}+E_{\text{segment}}
```

```python
embeddings = inputs_embeds + token_type_embeddings
embeddings = embeddings + position_embeddings
embeddings = self.LayerNorm(embeddings)
embeddings = self.dropout(embeddings)
```

토큰의 정보, 문장 안 위치, A/B 종류를 같은 자리끼리 더한다. 원본 체크포인트의 은닉 크기는 **768**이다. 질문 한 개의 토큰 길이가 T라면 이 단계는 **`(1,T,768)`**이 된다. 이번 설정은 절대 위치 임베딩을 사용하는 BERT다.

### ② Attention · 어떤 토큰을 얼마나 참고할까?

```math
Q=XW_Q+b_Q,\quad K=XW_K+b_K,\quad V=XW_V+b_V,\qquad
A=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{64}}+M\right)V
```

```python
input_shape = hidden_states.shape[:-1]
hidden_shape = (*input_shape, -1, self.attention_head_size)
query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
```

`self.query`, `self.key`, `self.value`는 각각 Linear다. PyTorch는 weight를 `(출력,입력)`으로 저장해 실제로 `X @ weight.T + bias`를 계산한다. 위 수식의 W는 오른쪽에서 곱하는 표기다.

768개 성분을 **head 12개 × 각 64개**로 나눠 관계를 계산한다. Attention 점수의 크기는 `(묶음,12,T,T)`다. 마지막 두 축은 ‘질문하는 토큰’과 ‘참고할 토큰’이다. **각 head가 반드시 주어·시간 같은 고정 역할을 맡는다는 뜻은 아니다.**

mask M은 패딩 위치가 참고되지 않도록 만든다. 이번 BERT 분류는 GPT처럼 미래 단어를 가리는 causal mask를 쓰지 않아, 질문의 앞뒤 토큰을 함께 참고한다. 여기의 V는 Attention의 value이고, RNN 원본의 출력 가중치 이름 V와 구분한다.

### ③ Add & LayerNorm · 원래 정보와 새 정보를 합친다

```math
Z=\operatorname{LayerNorm}(X+\operatorname{AttentionOutput}(X))
```

```python
hidden_states = self.dense(hidden_states)
hidden_states = self.dropout(hidden_states)
hidden_states = self.LayerNorm(hidden_states + input_tensor)
```

`+ input_tensor`가 **Residual connection / Add**다. 원래 입력을 새 결과에 더해 정보와 기울기가 지나는 길을 만든다. LayerNorm은 토큰 한 개의 768개 숫자를 기준으로 정규화하고 학습 가능한 크기·이동 값을 적용한다.

```math
\operatorname{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta
```

숫자 `[2,4]`에서 평균 3을 빼면 `[-1,1]`이다. 실제 LayerNorm은 여기에 분산·ε·학습 변수까지 사용한다. 확률로 만드는 softmax와는 다른 연산이다.

### ④ FFN · 각 토큰의 특징을 더 계산한다

```math
\operatorname{FFN}(Z)=\operatorname{GELU}(ZW_1+b_1)W_2+b_2
```

```python
hidden_states = self.dense(hidden_states)          # 768 → 3072
hidden_states = self.intermediate_act_fn(hidden_states) # GELU
# BertOutput의 self.dense가 3072 → 768로 줄인다.
```

**Linear 두 개 사이에 GELU**가 있다. 뒤에서 다시 Add & LayerNorm을 거쳐 `(묶음,T,768)`로 돌아온다. GELU는 음수를 모두 0으로 자르는 규칙과 달리 매끄럽게 값을 조절하는 비선형 함수다. 이 인코더 블록이 **12개** 이어진다.

## 4. 토큰 벡터에서 주제 점수 3개까지

```python
# BertPooler: 첫 위치 [CLS]의 마지막 문맥 벡터 사용
first_token_tensor = hidden_states[:, 0]
pooled_output = self.dense(first_token_tensor)
pooled_output = self.activation(pooled_output) # tanh

# BertForSequenceClassification
pooled_output = self.dropout(pooled_output)
logits = self.classifier(pooled_output)       # 768 → 3
```

`[CLS]`는 문장 대표로 사용하는 첫 특수 토큰이다. 마지막 인코더를 거치며 질문 전체를 참고한 벡터가 된다. 원본 분류 모델은 이를 **pooler의 Linear+tanh → dropout → 분류 Linear**에 통과시킨다. 모든 토큰을 단순 평균하는 코드가 아니다.

| 단계 | 실제 모델 기준 크기 |
| :--- | :--- |
| 질문 묶음의 ID·mask·type | `(12,L)` |
| 임베딩과 각 인코더 출력 | `(12,L,768)` |
| 각 head의 Q·K·V | `(12,12,L,64)` |
| Attention 점수 | `(12,12,L,L)` |
| FFN 중간 | `(12,L,3072)` |
| pooler 출력 | `(12,768)` |
| **분류 logits** | **`(12,3)`** |
| 정답 labels | `(12,)` |

여기서 앞의 12는 **문장 수**, 두 번째 12는 **head 수**다. 서로 우연히 같은 숫자다. 첫 질문 하나로 직접 확인한 토큰 길이와 각 텐서 크기는 [실험 기록](experiments.md)에 실었다.

## 5. 정답을 주면 어떻게 학습할까? · C04

```python
optimizer = AdamW(model.parameters(), lr=2e-5) # 전체 가중치 학습 대상
model.train()                                # dropout도 학습 모드
for epoch in range(10):
    optimizer.zero_grad()                    # 이전 기울기 제거
    outputs = model(**inputs, labels=labels)  # 예측 + 정답 채점
    loss = outputs.loss                      # 평균 Cross-Entropy
    loss.backward()                          # 기울기 계산
    optimizer.step()                         # 가중치 갱신
```

```math
L=-\frac1B\sum_{n=1}^{B}\ln\frac{\exp(z_{n,y_n})}{\sum_{k=0}^{2}\exp(z_{n,k})}
```

질문 하나의 주제 확률이 `[0.1,0.7,0.2]`이고 정답이 장학금=1이라면 손실은 `−ln(0.7)≈0.357`이다. 원본은 12개의 손실을 평균한다. 모델 내부 손실 함수가 logits에서 안정적으로 계산하므로 **직접 softmax를 한 번 더 씌워 loss에 넣지 않는다.**

RNN·LSTM은 기울기 식을 NumPy로 직접 적었다. 여기서는 **PyTorch 자동 미분**이 그 일을 한다. `zero_grad`는 기울기를 지우고, `step`은 가중치를 바꾼다. 원본은 한 묶음에 12문장 모두를 넣으므로 **10 epoch = 총 10회 갱신**이다.

## 6. 새 질문을 넣을 때는 무엇이 바뀔까? · C06

```python
model.eval()                         # 평가 모드: dropout 끄기
with torch.no_grad():                # 기울기 기록 만들지 않기
    outputs = model(**test_input)
    pred = torch.argmax(outputs.logits, dim=1).item()
classes = ["도서관", "장학금", "수강신청"]
print("예측:", classes[pred])
```

**eval과 no_grad는 서로 다른 역할**이어서 함께 사용한다. logits는 확률이 아니지만, 가장 큰 점수와 가장 큰 softmax 확률의 위치가 같아 argmax만 할 때는 softmax가 없어도 된다.

원본의 출력은 `장학금` 같은 **주제 이름**이다. ‘장학금은 언제 받을 수 있나요?’에 날짜를 답하는 챗봇은 아니다.

## 7. 무엇을 수정하고 실험했나?

원본은 학습 손실과 새 질문 하나만 보여 준다. 다른 질문에도 잘 분류하는지와 CPU에서 실행하기 쉬운지를 확인하도록 바꿨다.

| 수정한 부분 | 확인할 것 |
| :--- | :--- |
| 검증 6개·평가 9개 질문 추가 | 학습에 쓰지 않은 문장에서 맞힌 수 표시 |
| 체크포인트 버전·시드·라벨 이름 저장 | 같은 출발점과 같은 출력 이름 유지 |
| 인코더 고정, pooler와 분류층 학습 | 업데이트할 숫자와 메모리 부담 줄이기 |
| 고정 인코더의 `[CLS]` 특징 캐시 | 같은 질문을 매 업데이트마다 인코딩하지 않기 |
| 문장별 예측표·확률·검증 손실 기록 | 손실 감소와 새 질문 성능을 구분 |

**인코더를 고정한 실험은 원본의 전체 미세튜닝과 학습 방법이 다르다.** 정확도와 소요 시간을 조건과 함께 비교했고, 캐시 자체의 효과는 양쪽 모두 인코더를 고정한 별도 실험으로 확인했다. [원본·수정 코드 함께 보기 →](changes.md)

![BERT 실제 학습 손실과 동일한 고정 인코더에서의 캐시 시간 비교](../../assets/bert-results.svg)

원본의 별도 평가 질문은 **7/9**, 수정 실험은 **8/9**였다. 두 모델의 학습 방식은 다르므로 캐시만의 정확도 개선으로 해석하지 않았다. [조건·질문별 예측·측정값 전체 →](experiments.md)

## 8. 직접 실행하기

```bash
python -m pip install -r models/bert/requirements.txt
python -m models.bert.experiment --out models/bert/results.json
```

첫 실행에는 공개 다국어 BERT 가중치 다운로드가 필요하다. GPU가 없어도 동작하지만, 원본은 전체 모델을 학습하므로 시간과 메모리가 든다. 기록한 실험은 **CPU·PyTorch 2.12.0·Transformers 5.10.2**로 실행했고 모델 버전을 고정했다. [실행 코드](experiment.py) · [수정 학습 함수](pipeline.py) · [결과 JSON](results.json)

참고한 내부 구현: [Transformers BERT 문서](https://huggingface.co/docs/transformers/model_doc/bert) · [모델 설정](https://huggingface.co/google-bert/bert-base-multilingual-cased/blob/3f076fdb1ab68d5b2880cb87a0886f315b8146f8/config.json) · [Transformers 5.10.2 BERT 구현](https://github.com/huggingface/transformers/blob/v5.10.2/src/transformers/models/bert/modeling_bert.py). 이 보고서의 라이브러리 발췌는 해당 버전 기준이다.
