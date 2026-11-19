"""BERT 문장 분류: 인코더를 고정하고 CLS 특징을 캐시해 작은 분류 부분만 학습한다."""

import copy
import random
import numpy as np
import torch
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from .data import CLASSES

MODEL_NAME = 'google-bert/bert-base-multilingual-cased'
REVISION = '3f076fdb1ab68d5b2880cb87a0886f315b8146f8'


def seed_everything(seed=13):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(checkpoint=MODEL_NAME, local_only=False):
    seed_everything()
    revision = REVISION if checkpoint == MODEL_NAME else None
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision, local_files_only=local_only)
    model, loading = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, revision=revision, num_labels=3, local_files_only=local_only,
        id2label=dict(enumerate(CLASSES)), label2id={v:k for k,v in enumerate(CLASSES)},
        output_loading_info=True, use_safetensors=True,
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return tokenizer, model.to(device), loading


def batches(tokenizer, texts, labels, device, batch_size=3):
    for start in range(0,len(texts),batch_size):
        # 매 묶음 안에서 가장 긴 문장까지만 패딩한다.
        encoded = tokenizer(texts[start:start+batch_size], padding=True,
                            truncation=True,max_length=64,return_tensors='pt')
        encoded = {k:v.to(device) for k,v in encoded.items()}
        y = torch.tensor(labels[start:start+batch_size],device=device)
        yield encoded,y


def evaluate(model,tokenizer,texts,labels):
    model.eval()
    predictions,probabilities,total_loss = [],[],0.
    device=next(model.parameters()).device
    with torch.inference_mode():
        for inputs,y in batches(tokenizer,texts,labels,device):
            out=model(**inputs,labels=y)
            total_loss += out.loss.item()*len(y)
            predictions.extend(out.logits.argmax(dim=1).cpu().tolist())
            probabilities.extend(out.logits.softmax(dim=1).cpu().tolist())
    correct=sum(a==b for a,b in zip(predictions,labels))
    return {'count':len(labels),'correct':correct,'accuracy':correct/len(labels),
            'mean_loss':total_loss/len(labels),'predictions':predictions,'probabilities':probabilities}


def freeze_encoder(model):
    for parameter in model.bert.parameters():
        parameter.requires_grad=False
    # 체크포인트에 pooler가 없는 경우도 학습할 수 있도록 pooler는 다시 활성화한다.
    for parameter in model.bert.pooler.parameters():
        parameter.requires_grad=True
    return list(model.bert.pooler.parameters())+list(model.classifier.parameters())


def cls_features(model,tokenizer,texts,labels):
    # 캐시할 특징은 고정 인코더의 마지막 CLS다. pooler를 통과하기 전이다.
    model.eval()
    values=[]
    device=next(model.parameters()).device
    with torch.no_grad():
        for inputs,_ in batches(tokenizer,texts,labels,device):
            output=model.bert(**inputs)
            values.append(output.last_hidden_state[:,0,:].detach())
    return torch.cat(values)


def head_logits(model,features):
    # 원본의 CLS → pooler(dense+tanh) → dropout → classifier 경로를 그대로 쓴다.
    pooled=model.bert.pooler(features.unsqueeze(1))
    return model.classifier(model.dropout(pooled))


def cached_train(model,train_features,train_labels,valid_features,valid_labels,epochs=30):
    parameters=freeze_encoder(model)
    optimizer=AdamW(parameters,lr=1e-3)
    device=train_features.device
    train_y=torch.tensor(train_labels,device=device)
    valid_y=torch.tensor(valid_labels,device=device)
    generator=torch.Generator().manual_seed(13)
    history=[]
    best_loss=float('inf')
    best=None
    for epoch in range(epochs):
        model.eval()       # 인코더는 고정한 평가 모드 유지
        model.dropout.train()  # 분류 부분 dropout만 학습 모드
        total=0.
        order=torch.randperm(len(train_labels),generator=generator).tolist()
        for start in range(0,len(order),3):
            chosen=order[start:start+3]
            optimizer.zero_grad(set_to_none=True)
            logits=head_logits(model,train_features[chosen])
            loss=torch.nn.functional.cross_entropy(logits,train_y[chosen])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.0)
            optimizer.step()
            total+=loss.item()*len(chosen)
        model.eval()
        with torch.no_grad():
            logits=head_logits(model,valid_features)
            valid_loss=torch.nn.functional.cross_entropy(logits,valid_y).item()
            valid_correct=int((logits.argmax(1)==valid_y).sum().item())
        history.append({'epoch':epoch+1,'train_loss':total/len(train_labels),
                        'validation_loss':valid_loss,'validation_correct':valid_correct})
        if valid_loss<best_loss:
            best_loss=valid_loss
            best=(copy.deepcopy(model.bert.pooler.state_dict()),copy.deepcopy(model.classifier.state_dict()),epoch+1)
    model.bert.pooler.load_state_dict(best[0])
    model.classifier.load_state_dict(best[1])
    model.eval()
    return history,best[2]


def predict(model,tokenizer,text):
    model.eval()
    device=next(model.parameters()).device
    inputs=tokenizer(text,return_tensors='pt',truncation=True,max_length=64)
    with torch.inference_mode():
        probability=model(**{k:v.to(device) for k,v in inputs.items()}).logits.softmax(-1)[0]
    label=int(probability.argmax().item())
    return {'label':model.config.id2label[label],'probability':float(probability[label].item())}
