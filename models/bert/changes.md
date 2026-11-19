[← BERT 보고서](README.md) · [원본 코드](source-walkthrough.md) · [실험 기록](experiments.md)

# 원본 분류 실습을 평가하고 반복 실행하기 쉽게 바꾸기

## 1. 질문 하나의 예측에서 평가 표로

**원본 · C06**

```python
test_text = "장학금은 언제 받을 수 있나요?"
pred = torch.argmax(outputs.logits, dim=1).item()
print("예측:", classes[pred])
```

질문 하나가 맞아도 세 주제를 두루 구분하는지 알기 어렵다. **수정 코드**는 학습 12개를 유지하고, 직접 작성한 검증 6개·평가 9개를 따로 둔다. 같은 문자열은 어느 집합에도 겹치지 않게 확인했다.

```python
predictions.extend(out.logits.argmax(dim=1).cpu().tolist())
correct = sum(a == b for a, b in zip(predictions, labels))
return {'count': len(labels), 'correct': correct, 'accuracy': correct/len(labels)}
```

검증 질문은 저장할 epoch를 고르는 데 쓰고, 평가 질문은 선택이 끝난 모델을 채점하는 데 쓴다. 작은 직접 작성 질문들이므로 실제 학교 문의 전체를 대표하지는 않는다. 라벨과 예측을 [실험 표](experiments.md)에서 함께 보여 준다.

## 2. 새로 초기화된 부분과 라벨을 명확히 하기

**원본 · C02**

```python
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
```

**수정 · `load_model`**

```python
model, loading = AutoModelForSequenceClassification.from_pretrained(
    checkpoint, revision=revision, num_labels=3,
    id2label=dict(enumerate(CLASSES)),
    label2id={v:k for k,v in enumerate(CLASSES)},
    output_loading_info=True, use_safetensors=True,
)
```

0·1·2의 의미를 모델 설정에 같이 둔다. 초기화되지 않은 키 목록도 기록해, 사전학습된 부분과 이 과제에서 새로 학습할 부분을 구분한다. 실제 체크포인트에서 빠진 pooler가 있다면 이를 고정한 채 두지 않도록 아래 학습 대상을 정했다. 모델 가중치 버전과 난수 시드도 고정했다.

## 3. 전체 모델 대신 인코더를 고정하는 CPU 실험

**원본 · C04**

```python
optimizer = AdamW(model.parameters(), lr=2e-5) # 모델 전체
```

**수정 · `freeze_encoder`**

```python
for parameter in model.bert.parameters():
    parameter.requires_grad = False  # BERT 인코더를 학습 대상에서 제외
for parameter in model.bert.pooler.parameters():
    parameter.requires_grad = True   # pooler는 학습한다.
parameters = list(model.bert.pooler.parameters()) + list(model.classifier.parameters())
```

pooler는 `[CLS]`에 Linear+tanh를 적용하는 부분이고 classifier는 주제 3개의 점수를 만든다. **읽는 능력을 가진 인코더는 그대로 두고, 그 표현을 주제로 바꾸는 부분을 학습**한다.

학습 대상 숫자는 **177,855,747 → 592,899개**로 줄었다. 전체 가중치는 여전히 메모리에 필요하다. 인코더를 없앴거나 작은 BERT로 교체했다는 뜻은 아니다. 복잡한 새 과제에서는 인코더까지 미세튜닝하는 편이 나을 수 있으므로 항상 정확도가 좋아지는 변경으로 보지 않았다.

## 4. 고정한 인코더의 결과를 한 번 계산해 재사용

같은 질문의 인코더를 매번 다시 계산할 필요가 없어 `[CLS]` 특징을 저장했다. **인코더가 고정돼 있고 평가 모드여야** 재사용할 근거가 생긴다.

```python
model.eval() # 인코더 dropout 고정
with torch.no_grad():
    output = model.bert(**inputs)
    features = output.last_hidden_state[:, 0, :].detach() # (문장 수,768)
```

학습에서는 이 특징을 원본과 같은 pooler·분류 경로에 넣는다.

```python
pooled = model.bert.pooler(features.unsqueeze(1)) # CLS 축을 다시 붙임
logits = model.classifier(model.dropout(pooled))
loss = torch.nn.functional.cross_entropy(logits, y)
loss.backward()
optimizer.step()
```

**캐시하는 것은 pooler 이전의 특징**이다. 학습 중인 pooler 출력을 캐시하면 가중치가 바뀐 뒤 값이 낡기 때문이다. 인코더까지 미세튜닝할 때에도 이 캐시를 그대로 쓰면 안 된다.

캐시 속도 비교는 양쪽 모두 인코더 고정·dropout 꺼짐·같은 SGD head 갱신을 사용했다. 특징을 새로 계산하는지 여부만 바꿨다. 캐시를 처음 만드는 시간은 별도로 기록했다. [시간과 조건](experiments.md#3-같은-고정-인코더에서-캐시가-시간을-줄이는가)

## 5. 묶음별 패딩과 장치 이동

**원본**은 12개 질문을 한 묶음으로 가장 긴 길이까지 패딩한다.

```python
inputs = tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
```

**수정**은 특징을 만들 때 3개씩 묶어 그 묶음의 가장 긴 길이까지만 패딩한다.

```python
encoded = tokenizer(texts[start:start+batch_size], padding=True,
                    truncation=True, max_length=64, return_tensors='pt')
encoded = {k:v.to(device) for k,v in encoded.items()}
```

원본은 처음부터 64칸 고정 패딩이 아니었다. 따라서 ‘원본 64칸을 없앴다’고 설명하지 않았다. 실제 12문장 전체 패딩과 3개 묶음 패딩에서 처리한 토큰 칸 수를 비교했다.

## 6. 검증 손실로 모델 선택하기

**원본**은 10번째 epoch의 모델을 그대로 사용한다. 수정 코드는 검증 손실이 가장 낮았던 pooler·분류층을 복원한다.

```python
if valid_loss < best_loss:
    best_loss = valid_loss
    best = (copy.deepcopy(model.bert.pooler.state_dict()),
            copy.deepcopy(model.classifier.state_dict()), epoch+1)
```

학습 손실이 계속 내려가도 새 질문 성능이 함께 좋아진다는 보장은 없다. 실제 결과에서 선택한 epoch와 검증·평가 점수를 함께 표시했다.

학습 조건도 다르다. 원본은 **전체 모델·학습률 0.00002·10회 갱신**, 수정 실험은 **pooler+분류층·학습률 0.001·30 epoch·120회 갱신**이다. 정확도 차이를 오직 ‘캐시 덕분’이나 ‘미니배치 덕분’으로 설명하지 않았다.

## 7. 확률을 같이 표시하고 출력 이름 유지하기

```python
probability = model(**inputs).logits.softmax(-1)[0]
label = int(probability.argmax().item())
result = {'label':model.config.id2label[label],
          'probability':float(probability[label].item())}
```

원본의 주제 이름 출력에 해당 클래스의 확률을 더했다. 이 숫자는 모델 내부 확률이므로 실제 정답 확률로 보정됐다는 뜻은 아니다. 어느 주제에도 속하지 않는 질문도 세 개 중 하나로 고르게 되는 한계는 남아 있다. 챗봇과 연결하기 전에는 범위 밖 질문 처리와 더 넓은 평가 자료가 필요하다.
