"""실제 다국어 BERT로 원본 학습과 고정 인코더·캐시 학습을 확인한다."""

import argparse
import ast
import copy
from contextlib import redirect_stdout
import gc
from io import StringIO
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
import torch
import transformers

from .data import (TRAIN_TEXTS,TRAIN_LABELS,VALID_TEXTS,VALID_LABELS,
                   TEST_TEXTS,TEST_LABELS,CLASSES)
from .pipeline import (MODEL_NAME,REVISION,seed_everything,load_model,batches,
                       evaluate,freeze_encoder,cls_features,head_logits,cached_train,predict)


def original_cell(number):
    text=Path(__file__).with_name('original_annotated.py').read_text(encoding='utf-8')
    return text.split(f'# C{number:02}\n',1)[1].split('\n\n# C',1)[0]


def original_run(checkpoint):
    seed_everything()
    namespace={}
    tree=ast.parse(original_cell(2))
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='model_name' for t in node.targets):
            node.value=ast.Constant(checkpoint)  # 다운로드 위치만 고정 캐시로 대체한다.
    log=StringIO()
    with redirect_stdout(log):
        exec(compile(ast.fix_missing_locations(tree),'<original BERT C02>','exec'),namespace)
        exec(compile(original_cell(3),'<original BERT C03>','exec'),namespace)
    assert namespace['texts']==TRAIN_TEXTS
    assert namespace['labels'].tolist()==TRAIN_LABELS
    model,tokenizer=namespace['model'],namespace['tokenizer']
    before=evaluate(model,tokenizer,TRAIN_TEXTS,TRAIN_LABELS)
    start=perf_counter()
    with redirect_stdout(log):
        exec(compile(original_cell(4),'<original BERT C04>','exec'),namespace)
    seconds=perf_counter()-start
    # 평가 전에 학습용 optimizer 상태를 해제한다.
    del namespace['optimizer']
    after=evaluate(model,tokenizer,TRAIN_TEXTS,TRAIN_LABELS)
    valid=evaluate(model,tokenizer,VALID_TEXTS,VALID_LABELS)
    test=evaluate(model,tokenizer,TEST_TEXTS,TEST_LABELS)
    with redirect_stdout(log):
        exec(compile(original_cell(6),'<original BERT C06>','exec'),namespace)
    result={'epochs':10,'optimizer_steps':10,'learning_rate':2e-5,
            'train_before':before,'train_after':after,'validation':valid,'test':test,
            'training_seconds':seconds,'source_stdout':log.getvalue().strip().splitlines(),
            'input_shape':list(namespace['inputs']['input_ids'].shape),
            'parameters':sum(p.numel() for p in model.parameters())}
    del namespace,model,tokenizer
    gc.collect()
    return result


def padding_and_shapes(model,tokenizer):
    device=next(model.parameters()).device
    whole=tokenizer(TRAIN_TEXTS,padding=True,truncation=True,max_length=64,return_tensors='pt')
    dynamic=sum(int(x['input_ids'].numel()) for x,_ in batches(tokenizer,TRAIN_TEXTS,TRAIN_LABELS,device))
    encoded=tokenizer(TRAIN_TEXTS[0],return_tensors='pt')
    inputs={k:v.to(device) for k,v in encoded.items()}
    model.eval()
    with torch.no_grad():
        result=model.bert(**inputs,output_hidden_states=True)
        embedding=result.hidden_states[0]
        layer=model.bert.encoder.layer[0]
        q=layer.attention.self.query(embedding)
        b,l,h=q.shape
        q_heads=q.view(b,l,12,64).transpose(1,2)
        middle=layer.intermediate(result.hidden_states[1])
        logits=model(**inputs).logits
    # 같은 질문을 단독·패딩된 묶음에 넣어 mask의 효과를 확인한다.
    padded=tokenizer([TRAIN_TEXTS[0],TRAIN_TEXTS[5]],padding='max_length',max_length=64,truncation=True,return_tensors='pt')
    with torch.no_grad():
        padded_logits=model(**{k:v.to(device) for k,v in padded.items()}).logits[0]
    diff=float((padded_logits-logits[0]).abs().max().item())
    assert diff<1e-4
    return {'whole_batch_shape':list(whole['input_ids'].shape),'whole_batch_padded_slots':whole['input_ids'].numel(),
            'mini_batch_padded_slots':dynamic,'tokens':tokenizer.convert_ids_to_tokens(encoded['input_ids'][0].tolist()),
            'token_ids':encoded['input_ids'][0].tolist(),'attention_mask':encoded['attention_mask'][0].tolist(),
            'token_type_ids':encoded.get('token_type_ids',torch.zeros_like(encoded['input_ids']))[0].tolist(),
            'embedding_shape':list(embedding.shape),'query_head_shape':list(q_heads.shape),
            'attention_score_shape':[b,12,l,l],'ffn_middle_shape':list(middle.shape),
            'encoder_shape':list(result.last_hidden_state.shape),'pooler_shape':list(result.pooler_output.shape),
            'classification_logits_shape':list(logits.shape),'padding_prediction_max_abs':diff}


def cached_benchmark(model,tokenizer,features):
    parameters=freeze_encoder(model)
    ids=tokenizer(TRAIN_TEXTS,padding=True,truncation=True,max_length=64,return_tensors='pt')
    device=next(model.parameters()).device
    ids={k:v.to(device) for k,v in ids.items()}
    y=torch.tensor(TRAIN_LABELS,device=device)
    # 두 방식 모두 인코더를 고정하고 dropout을 끈 동일한 head 갱신을 측정한다.
    model.eval()
    with torch.no_grad():
        fresh=model.bert(**ids).last_hidden_state[:,0,:]
    feature_error=float((features-fresh).abs().max().item())
    assert feature_error<1e-4
    state=(copy.deepcopy(model.bert.pooler.state_dict()),copy.deepcopy(model.classifier.state_dict()))
    timings={'recompute':[],'cache':[]}
    for repeat in range(3):
        for mode in (('recompute','cache') if repeat%2==0 else ('cache','recompute')):
            model.bert.pooler.load_state_dict(state[0]); model.classifier.load_state_dict(state[1])
            optimizer=torch.optim.SGD(parameters,lr=.001)
            start=perf_counter()
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                if mode=='recompute':
                    with torch.no_grad():
                        batch_features=model.bert(**ids).last_hidden_state[:,0,:]
                else:batch_features=features
                loss=torch.nn.functional.cross_entropy(head_logits(model,batch_features),y)
                loss.backward(); optimizer.step()
            timings[mode].append((perf_counter()-start)*1000/3)
    model.bert.pooler.load_state_dict(state[0]); model.classifier.load_state_dict(state[1])
    return {'recompute_ms_per_update':median(timings['recompute']),'cache_ms_per_update':median(timings['cache']),
            'feature_max_abs':feature_error,'repetitions':3,'updates_per_repetition':3,
            'cache_build_excluded':True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',default=MODEL_NAME)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    assert set(TRAIN_TEXTS).isdisjoint(VALID_TEXTS)
    assert set(TRAIN_TEXTS).isdisjoint(TEST_TEXTS)
    assert set(VALID_TEXTS).isdisjoint(TEST_TEXTS)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    checkpoint=args.checkpoint
    if checkpoint==MODEL_NAME:
        from huggingface_hub import snapshot_download
        checkpoint=snapshot_download(MODEL_NAME,revision=REVISION,
            allow_patterns=['config.json','tokenizer.json','tokenizer_config.json',
                            'special_tokens_map.json','vocab.txt','model.safetensors'])
    print('원본 BERT 10회 업데이트 실행',flush=True)
    original=original_run(checkpoint)
    print('고정 인코더 모델 실행',flush=True)
    tokenizer,model,loading=load_model(checkpoint,local_only=True)
    shape=padding_and_shapes(model,tokenizer)
    parameters=freeze_encoder(model)
    start=perf_counter()
    train_features=cls_features(model,tokenizer,TRAIN_TEXTS,TRAIN_LABELS)
    valid_features=cls_features(model,tokenizer,VALID_TEXTS,VALID_LABELS)
    cache_seconds=perf_counter()-start
    benchmark=cached_benchmark(model,tokenizer,train_features)
    # 벤치마크가 상태를 복원하므로 같은 초기 head에서 학습을 시작한다.
    seed_everything()
    start=perf_counter()
    history,best_epoch=cached_train(model,train_features,TRAIN_LABELS,valid_features,VALID_LABELS)
    train_seconds=perf_counter()-start
    final_test=evaluate(model,tokenizer,TEST_TEXTS,TEST_LABELS)
    result={'environment':{'python':platform.python_version(),'torch':torch.__version__,
                          'transformers':transformers.__version__,'device':str(next(model.parameters()).device),'threads':4},
            'checkpoint':{'name':MODEL_NAME,'revision':REVISION,'newly_initialized_keys':sorted(loading['missing_keys'])},
            'original':original,'shapes':shape,
            'improved':{'trainable_parameters':sum(p.numel() for p in parameters),'cache_build_seconds':cache_seconds,
                        'head_training_seconds':train_seconds,'epochs':30,'optimizer_steps':120,'best_epoch':best_epoch,
                        'history':history,'train':evaluate(model,tokenizer,TRAIN_TEXTS,TRAIN_LABELS),
                        'validation':evaluate(model,tokenizer,VALID_TEXTS,VALID_LABELS),'test':final_test,
                        'benchmark':benchmark,
                        'examples':[{'text':t,'expected':CLASSES[y],'predicted':CLASSES[p]}
                                    for t,y,p in zip(TEST_TEXTS,TEST_LABELS,final_test['predictions'])],
                        'source_question':predict(model,tokenizer,'장학금은 언제 받을 수 있나요?')}}
    text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if args.out:args.out.write_text(text,encoding='utf-8')
    print(text,end='')


if __name__=='__main__':
    main()
