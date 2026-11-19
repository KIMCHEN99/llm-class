"""주석 원본의 학습 셀을 실행하고, 원본 식과 수정 모델의 계산을 비교한다."""

import ast
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path

import numpy as np

from .experiment import max_difference, nested_backward
from .model import VanillaRNN


def main():
    source = Path(__file__).with_name('original_annotated.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    # 사용자 입력을 기다리는 마지막 while만 제외하고 C01~C12를 실행한다.
    tree.body = [node for node in tree.body if not isinstance(node, ast.While)]
    np.random.seed(13)
    namespace = {}
    output = StringIO()
    with redirect_stdout(output):
        exec(compile(tree, '<original C01-C12>', 'exec'), namespace)
    assert len(namespace['tokens']) == 43 and namespace['vocab_size'] == 42

    # 동일한 가중치와 입력을 두 구현에 넣어 순전파·역전파를 비교한다.
    model = VanillaRNN(42, 100)
    model.U, model.W, model.V = (namespace[k].copy() for k in ('U', 'W', 'V'))
    ids = [namespace['word_to_ix'][w] for w in namespace['tokens'][:3]]
    targets = [namespace['word_to_ix'][w] for w in namespace['tokens'][1:4]]
    namespace['inputs'], namespace['targets'] = ids, targets
    loss, ps, hs, xs = namespace['feedforward'](ids, targets, np.zeros((100, 1)))
    cache = model.forward(ids)
    hidden_error = max(float(np.max(np.abs(hs[t].ravel() - cache.states[t+1]))) for t in range(3))
    prob_error = max(float(np.max(np.abs(ps[t].ravel() - np.exp(cache.log_probs[t])))) for t in range(3))
    source_grads = namespace['backward'](ps, hs, xs)[:3]
    comparison = nested_backward(model, cache, targets, clip_during_sum=True)
    grad_error = max_difference(source_grads, comparison)
    assert hidden_error < 1e-12 and prob_error < 1e-12 and grad_error < 1e-12
    result = {
        'source_commit': '6e44ef82f81cef42758add0756568f380d8627a6',
        'numpy_seed': 13,
        'python_hash_seed': os.environ.get('PYTHONHASHSEED', 'not fixed'),
        'tokens': 43, 'vocab_size': 42,
        'epochs': 10, 'hidden_size': 100, 'sequence_length': 3,
        'epoch_log': output.getvalue().strip().splitlines(),
        'generated_from_naraui_12_tokens': namespace['predict']('나라의', 12),
        'same_weights_hidden_max_abs': hidden_error,
        'same_weights_probability_max_abs': prob_error,
        'source_backward_vs_nested_clip_max_abs': grad_error,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
