[← BERT 보고서](README.md) · [수정 전후](changes.md) · [실험 기록](experiments.md)

# 원본 코드를 한 줄씩 읽기

[수업 원본 · 버전 9353e61](https://github.com/jiyeonlee-2930/HandsOn-LLM/blob/9353e614c4d5529812a1dfc6f7d8cc5f5d64b0b1/BERT_Practice.ipynb) · [전체 주석 코드](original_annotated.py)

원본의 코드 셀 순서에 C번호를 붙였다. 실행 문장은 유지하고 기존 해설 주석을 쉬운 한국어 주석으로 정리했다.

## C01 · 라이브러리 설치 · Colab 전용

```python
# Colab에서 라이브러리를 설치하는 명령이다. 일반 .py 문법은 아니다.
!pip -q install transformers torch
```

일반 Python 파일에서는 `!pip` 대신 `python -m pip install -r models/bert/requirements.txt`를 실행한다. 주석 Python 파일은 이 설치 셀만 실행 명령에서 제외했다.

## C02 · 토크나이저와 분류 모델

```python
# 텐서 계산·자동 미분·가중치 학습에 사용할 PyTorch다.
import torch
# Hugging Face에서 토크나이저와 문장 분류 모델 도구를 가져온다.
from transformers import (
    # 모델에 맞는 토크나이저 종류를 설정에서 찾아 쓰는 도구다.
    AutoTokenizer,
    # BERT 인코더 위에 문장 전체 분류용 출력층을 붙이는 도구다.
    AutoModelForSequenceClassification
# 여러 줄에 나누어 쓴 호출 또는 가져오기 구문을 닫는다.
)

# 한국어도 포함한 다국어 BERT 체크포인트 이름이다.
model_name = "google-bert/bert-base-multilingual-cased"

# 해당 모델의 토큰 분할 규칙과 사전을 불러온다.
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 사전학습된 BERT를 불러오고 분류 모델로 준비한다.
model = AutoModelForSequenceClassification.from_pretrained(
    # 위에서 지정한 다국어 BERT를 사용한다.
    model_name,
    # 출력 점수 3개를 만든다. 새 분류층은 이 과제의 데이터로 학습해야 한다.
    num_labels=3
# 여러 줄에 나누어 쓴 호출 또는 가져오기 구문을 닫는다.
)

# 이 모델의 인코더 블록 수 12를 확인한다.
print("Encoder 층 수:", model.config.num_hidden_layers)
# 각 블록의 attention head 수 12를 확인한다.
print("Attention Head 수:", model.config.num_attention_heads)
# 토큰 하나의 문맥 벡터 길이 768을 확인한다.
print("은닉 차원:", model.config.hidden_size)
```

## C03 · 질문 12개·정답·토큰화

```python
# 분류를 가르칠 실제 질문 12개를 준비한다.
texts = [
    # 도서관 주제 질문이다. 이 줄에 대응하는 정답은 0이다.
    "도서관은 몇 시에 열어요?",
    # 도서관 주제 질문이다. 이 줄에 대응하는 정답은 0이다.
    "도서관 운영 시간을 알려주세요",
    # 도서관 주제 질문이다. 이 줄에 대응하는 정답은 0이다.
    "도서관은 주말에도 이용할 수 있나요?",
    # 도서관 주제 질문이다. 이 줄에 대응하는 정답은 0이다.
    "도서관 열람실은 언제 닫나요?",

    # 장학금 주제 질문이다. 이 줄에 대응하는 정답은 1이다.
    "장학금 신청 기간은 언제인가요?",
    # 장학금 주제 질문이다. 이 줄에 대응하는 정답은 1이다.
    "장학금을 받으려면 어떻게 해야 하나요?",
    # 장학금 주제 질문이다. 이 줄에 대응하는 정답은 1이다.
    "장학금 지급일을 알려주세요",
    # 장학금 주제 질문이다. 이 줄에 대응하는 정답은 1이다.
    "성적 장학금 신청 방법이 궁금합니다",

    # 수강신청 주제 질문이다. 이 줄에 대응하는 정답은 2이다.
    "수강신청은 어떻게 하나요?",
    # 수강신청 주제 질문이다. 이 줄에 대응하는 정답은 2이다.
    "수강신청 변경 기간은 언제인가요?",
    # 수강신청 주제 질문이다. 이 줄에 대응하는 정답은 2이다.
    "이번 학기 수강신청 일정을 알려주세요",
    # 수강신청 주제 질문이다. 이 줄에 대응하는 정답은 2이다.
    "수강신청 취소 방법이 궁금합니다"
# 질문 목록을 닫는다.
]

# 앞 4개 도서관=0, 다음 4개 장학금=1, 마지막 4개 수강신청=2다.
labels = [0]*4 + [1]*4 + [2]*4

# 질문 문자열들을 BERT의 입력 텐서 묶음으로 바꾼다.
inputs = tokenizer(
    # 질문 12개를 한꺼번에 넣는다.
    texts,
    # 이 묶음에서 가장 긴 질문 길이에 맞춰 짧은 질문에 PAD를 채운다.
    padding=True,
    # 설정한 최대 길이를 넘는 토큰은 잘라 낸다.
    truncation=True,
    # 특수 토큰을 포함한 최대 토큰 길이는 64다. 항상 64칸 패딩한다는 뜻은 아니다.
    max_length=64,
    # 목록 대신 PyTorch 텐서로 결과를 받는다.
    return_tensors="pt"
# 여러 줄에 나누어 쓴 호출 또는 가져오기 구문을 닫는다.
)

# 정답 12개를 정수 텐서로 바꾼다. 크기는 (12,)다.
labels = torch.tensor(labels)
# 문장 수와 이번 묶음의 패딩 길이 (12,L)를 확인한다.
print(inputs["input_ids"].shape)
```

## C04 · 전체 모델 미세튜닝

```python
# 기울기를 이용해 가중치를 갱신하는 AdamW 최적화 도구다.
from torch.optim import AdamW

# 계산을 CPU와 CUDA GPU 중 어느 장치에서 할지 정한다.
device = torch.device(
    # 사용 가능한 CUDA가 있으면 GPU, 없으면 CPU다.
    "cuda" if torch.cuda.is_available() else "cpu"
# 여러 줄에 나누어 쓴 호출 또는 가져오기 구문을 닫는다.
)

# 모델 가중치를 선택한 장치로 옮긴다.
model.to(device)
# input_ids·attention_mask·token_type_ids 텐서를 같은 장치로 옮긴다.
inputs = {k: v.to(device) for k, v in inputs.items()}
# 정답 텐서도 모델과 같은 장치로 옮긴다.
labels = labels.to(device)

# 분류층을 포함한 모델 전체를 학습률 0.00002로 갱신할 준비다.
optimizer = AdamW(model.parameters(), lr=2e-5)

# 학습 모드로 바꾼다. dropout 등이 학습 방식으로 동작한다.
model.train()

# 질문 12개 전체 묶음으로 총 10번 업데이트한다.
for epoch in range(10):
    # 이전 반복의 기울기를 지운다. 가중치를 0으로 만드는 명령이 아니다.
    optimizer.zero_grad()

    # 질문을 BERT와 분류층에 통과시킨다.
    outputs = model(
        # 입력 묶음을 이름별 인자로 풀어 전달한다.
        **inputs,
        # 정답도 주면 모델 내부에서 분류 Cross-Entropy 손실을 계산한다.
        labels=labels
    # 여러 줄에 나누어 쓴 호출 또는 가져오기 구문을 닫는다.
    )

    # 정답을 기준으로 계산한 평균 분류 손실을 꺼낸다.
    loss = outputs.loss

    # PyTorch가 계산 과정을 거슬러 학습 가능한 가중치의 기울기를 구한다.
    loss.backward()
    # 계산한 기울기로 AdamW가 가중치를 한 번 갱신한다.
    optimizer.step()

    # 학습 묶음 손실을 소수점 4자리까지 출력한다. 평가 정확도는 아니다.
    print(f"Epoch {epoch+1}: Loss = {loss.item():.4f}")
```

**한 epoch = 업데이트 한 번**이다. 원본은 12개 질문을 한 묶음으로 넣으므로 10 epoch 동안 optimizer.step은 총 10번 실행된다.

## C05 · 중복 역전파를 막아 둔 주석 셀

```python
# 이미 미세튜닝 루프(of2E5OvGKsB0 셀) 내에서 역전파가 실행되었으므로
# 이 셀을 중복 실행하면 그래프가 해제되어 에러가 발생합니다.
# loss = outputs.loss
# loss.backward()
# optimizer.step()
```

## C06 · 새 질문 한 개 분류

```python
# 평가 모드로 바꿔 dropout 등을 평가 방식으로 동작시킨다.
model.eval()

# 학습 문장과 표현이 다른 질문 한 개를 분류해 본다.
test_text = "장학금은 언제 받을 수 있나요?"

# 질문 한 개도 학습 때와 같은 토크나이저로 변환한다.
test_input = tokenizer(
    # 방금 만든 질문 문자열을 넣는다.
    test_text,
    # 입력 ID 등을 PyTorch 텐서로 받는다.
    return_tensors="pt",
    # 설정한 최대 길이를 넘는 토큰은 잘라 낸다.
    truncation=True,
    # 학습 때와 같은 최대 토큰 길이를 사용한다.
    max_length=64
# 여러 줄에 나누어 쓴 호출 또는 가져오기 구문을 닫는다.
)

# 토크나이저 입력 묶음의 텐서들을 장치로 옮길 사전 내포다.
test_input = {
    # 입력의 이름은 유지하고 텐서만 모델의 장치로 옮긴다.
    k: v.to(device)
    # 입력 묶음의 이름과 텐서를 하나씩 꺼낸다.
    for k, v in test_input.items()
# 입력 사전 만들기를 끝낸다.
}

# 예측에서는 기울기 계산 기록을 만들지 않아 메모리를 아낀다.
with torch.no_grad():
    # 정답 없이 예측 점수 logits만 받는다.
    outputs = model(**test_input)
    # 세 점수 중 가장 큰 위치 0·1·2를 고른다. dim=1은 클래스 방향이다.
    pred = torch.argmax(outputs.logits, dim=1).item()

# 학습 때의 숫자 라벨과 같은 순서로 주제 이름을 둔다.
classes = ["도서관", "장학금", "수강신청"]

# 입력 질문을 보여 준다.
print("질문:", test_text)
# 예측한 숫자를 주제 이름으로 바꿔 출력한다.
print("예측:", classes[pred])
```

출력은 도서관·장학금·수강신청 중 **주제 이름 하나**다. 질문에 대한 자연어 답변을 생성하지 않는다.
