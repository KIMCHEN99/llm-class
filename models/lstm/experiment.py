"""원본 LSTM, 수정식, 수치 미분, 안정성, 문맥 활용을 실제 배열로 비교한다."""

import argparse
import ast
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import platform
import re
import warnings
import numpy as np

from .model import LSTM, sigmoid
from ..rnn.model import log_softmax


def original_namespace():
    source = Path(__file__).with_name('original_annotated.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    # 그림 표시와 마지막 학습 실행을 제외하고 함수·클래스 정의만 불러온다.
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    ns = {'np': np, 're': re, 'tqdm': lambda items: items}
    exec(compile(tree, '<original LSTM definitions>', 'exec'), ns)
    return ns


def trace():
    model = LSTM(3, 2)
    model.params.update({
        'Wf':np.array([[.2,-.1,.3,.4,-.2],[-.2,.3,.1,-.1,.2]]),
        'Wi':np.array([[-.1,.2,.1,.3,.2],[.2,-.1,.3,.2,.1]]),
        'Wc':np.array([[.3,.2,-.1,.4,.1],[.1,-.3,.2,-.2,.4]]),
        'Wo':np.array([[.1,-.2,.2,.1,.3],[-.1,.2,.4,.2,-.3]]),
        'Wy':np.array([[.3,.1],[-.2,.4],[.1,-.5]]),
    })
    ph, pc = np.array([.1,.2]), np.array([.5,-.4])
    h, c, joined, gates, scores = model.step(1, ph, pc)
    f, i, candidate, o = gates
    return {'previous_h':ph.tolist(),'previous_c':pc.tolist(),'joined':joined.tolist(),
            'forget':f.tolist(),'input':i.tolist(),'candidate':candidate.tolist(),'output':o.tolist(),
            'kept':(f*pc).tolist(),'added':(i*candidate).tolist(),'cell':c.tolist(),
            'hidden':h.tolist(),'probabilities':np.exp(log_softmax(scores)).tolist()}


def checks():
    ns = original_namespace()
    ns['vocab_size'] = 4
    np.random.seed(13)
    original = ns['LSTM'](7, 3, 4, 1, .05)
    original.reset()
    model = LSTM(4, 3)
    for key in model.params:
        model.params[key] = getattr(original, key).copy().reshape(model.params[key].shape)
    ids, targets = [0,2,2,1], [2,2,1,0]
    scores = original.forward(ids)
    cache = model.forward(ids)
    hidden_error = max(float(np.max(np.abs(original.HS[t].ravel()-cache.h[t+1]))) for t in range(4))
    cell_error = max(float(np.max(np.abs(original.CS[t].ravel()-cache.c[t+1]))) for t in range(4))
    gradients = model.backward(cache, targets)
    errors = [ns['softmax'](s) for s in scores]
    for e, target in zip(errors,targets):
        e[target] -= 1
    original.backward(errors, original.X)
    updated_error = max(float(np.max(np.abs(getattr(original,k).reshape(v.shape) - (v-.05*np.clip(gradients[k],-1,1))))) for k,v in model.params.items())
    epsilon, numeric_error, count = 1e-5, 0., 0
    for key, weights in model.params.items():
        for index in np.ndindex(weights.shape):
            value = weights[index]
            weights[index] = value+epsilon
            plus = model.loss(model.forward(ids),targets)
            weights[index] = value-epsilon
            minus = model.loss(model.forward(ids),targets)
            weights[index] = value
            numeric_error = max(numeric_error, abs((plus-minus)/(2*epsilon)-gradients[key][index]))
            count += 1
    assert hidden_error < 1e-12 and cell_error < 1e-12 and updated_error < 1e-12 and numeric_error < 1e-7
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        original_sigmoid = ns['sigmoid'](np.array([-1000.,1000.]))
    stable_sigmoid = sigmoid(np.array([-1000.,1000.]))
    with np.errstate(over='ignore',invalid='ignore'):
        original_softmax = ns['softmax'](np.array([1000.,1001.,1002.]))
    assert np.isnan(original_softmax).all()
    # 게이트를 고정했을 때 셀 직통 경로의 미분만 본다. 전체 미분은 아니다.
    lengths = [1,5,10,20,40]
    path = [{'steps':t,'forget_0_5':.5**t,'forget_sigmoid_1':float(sigmoid(np.array(1.)))**t} for t in lengths]
    return {'hidden_max_abs':hidden_error,'cell_max_abs':cell_error,'updated_weights_max_abs':updated_error,
            'finite_difference_max_abs':float(numeric_error),'checked_parameters':count,
            'original_sigmoid':original_sigmoid.tolist(),'original_sigmoid_warnings':len(caught),
            'stable_sigmoid':stable_sigmoid.tolist(),'original_softmax':[str(v) for v in original_softmax],
            'stable_softmax':np.exp(log_softmax(np.array([1000.,1001.,1002.]))).tolist(),
            'fixed_gate_cell_path':path}


def original_run():
    ns = original_namespace()
    # 수업 원본의 학습 문자열이다.
    data = '나라의 말이 중국과 달라 문자와 서로 통하지 아니하기에 이런 까닭으로 어리석은 백성이 이르고자 할 바가 있어도 마침내 제 뜻을 능히 펴지 못할 사람이 많으니라 내가 이를 위해 가엾이 여겨 새로 스물여덟 글자를 만드노니 사람마다 하여 쉬이 익혀 날로 씀에 편안케 하고자 할 따름이니라'
    tokens,vocab_size,word_id,id_word = ns['data_preprocessing'](data)
    ns.update(vocab_size=vocab_size,Word_to_ix=word_id,ix_to_Word=id_word)
    np.random.seed(13)
    source = ns['LSTM'](vocab_size+25,25,vocab_size,1000,.05)
    source.train(tokens[:-1],tokens[1:])
    log = StringIO()
    with redirect_stdout(log):
        source.test(tokens[:-1],tokens[1:])
    scores = source.forward([word_id[w] for w in tokens[:-1]])
    predictions = [id_word[int(np.argmax(s))] for s in scores]
    train_correct = sum(p==y for p,y in zip(predictions,tokens[1:]))
    # 같은 가중치로 자기회귀 생성도 실행해, 정답 입력 평가와 구분한다.
    improved = LSTM(vocab_size,25)
    for key in improved.params:
        improved.params[key] = getattr(source,key).copy().reshape(improved.params[key].shape)
    generated = [id_word[t] for t in improved.generate([word_id[tokens[0]]],len(tokens)-1)]
    return {'seed':13,'epochs':1000,'tokens':len(tokens),'vocab_size':vocab_size,'training_positions':42,
            'teacher_forced_correct':train_correct,'generated_prefix_correct':sum(a==b for a,b in zip(generated,tokens[1:])),
            'source_print':log.getvalue().strip().splitlines(),'generated':generated}


def application():
    actions = {'DNS':'이름해석','TLS':'인증서','HTTP':'응답코드'}
    held = {('교실','DNS'),('실습실','TLS'),('사무실','HTTP')}
    train,test=[],[]
    for site in ('교실','실습실','사무실','연구실'):
        for protocol,action in actions.items():
            row=[site,protocol,'점검',action]
            (test if (site,protocol) in held else train).append(row)
    vocab=sorted({w for row in train for w in row})
    word_id={w:i for i,w in enumerate(vocab)}
    model=LSTM(len(vocab),16,seed=13)
    rng=np.random.default_rng(13)
    losses=[]
    for epoch in range(300):
        values=[]
        for index in rng.permutation(len(train)):
            values.append(model.train_sequence([word_id[w] for w in train[index]],lr=.1))
        if epoch in (0,9,49,99,199,299):
            losses.append({'epoch':epoch+1,'train_mean_loss':float(np.mean(values))})
    examples=[]
    for row in test:
        prediction=vocab[model.generate([word_id[w] for w in row[:-1]],1)[0]]
        examples.append({'input':row[:-1],'expected':row[-1],'prediction':prediction})
    return {'training_sentences':9,'test_sentences':3,'hidden_size':16,'epochs':300,'learning_rate':.1,
            'seed':13,'correct':sum(e['expected']==e['prediction'] for e in examples),'examples':examples,'losses':losses}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    result={'environment':{'python':platform.python_version(),'numpy':np.__version__,'os':platform.system()},
            'trace':trace(),'checks':checks(),'original':original_run(),'application':application()}
    text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if args.out:args.out.write_text(text,encoding='utf-8')
    print(text,end='')


if __name__=='__main__':
    main()
