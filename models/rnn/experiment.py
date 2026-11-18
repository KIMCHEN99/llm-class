"""RNN 실습의 순전파, 기울기, 실행 시간 및 새 문맥 예측을 검증한다."""

import argparse
import json
import platform
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from .model import ForwardPass, VanillaRNN, log_softmax


def nested_backward(model, cache: ForwardPass, targets, clip_during_sum=False):
    """원본의 중첩 순회를 재현한다. 비교에는 개선 버전과 같은 배열 연산을 쓴다."""
    errors = np.exp(cache.log_probs)
    errors[np.arange(len(targets)), targets] -= 1.0
    dU, dW, dV = (np.zeros_like(w) for w in (model.U, model.W, model.V))
    for i in range(len(targets) - 1, -1, -1):
        dz = errors[i]
        dV += np.outer(dz, cache.states[i + 1])
        delta = model.V.T @ dz
        for t in range(i, -1, -1):
            delta = delta * (1 - cache.states[t + 1] ** 2)
            dW += np.outer(delta, cache.states[t])
            dU[:, cache.ids[t]] += delta
            delta = model.W.T @ delta
        if clip_during_sum:
            for grad in (dU, dW, dV):
                np.clip(grad, -1.0, 1.0, out=grad)
    return dU, dW, dV


def max_difference(a, b) -> float:
    return float(max(np.max(np.abs(x - y)) for x, y in zip(a, b)))


def gradient_checks():
    model = VanillaRNN(4, 3, seed=13)
    ids, targets = [0, 2, 2, 1], [2, 2, 1, 0]
    cache = model.forward(ids)
    gradients = model.backward(cache, targets)
    nested = nested_backward(model, cache, targets)

    # 한 토큰을 원핫으로 곱한 값과 U에서 열을 꺼낸 값이 같다.
    np.testing.assert_allclose(model.U @ np.eye(4)[2], model.U[:, 2])
    np.testing.assert_allclose(gradients[0], nested[0], atol=1e-12)
    np.testing.assert_allclose(gradients[1], nested[1], atol=1e-12)
    np.testing.assert_allclose(gradients[2], nested[2], atol=1e-12)

    # 작은 모델의 모든 파라미터를 양쪽으로 움직여 미분을 독립적으로 검산한다.
    epsilon = 1e-5
    numeric = []
    for weights in (model.U, model.W, model.V):
        derivative = np.empty_like(weights)
        for index in np.ndindex(weights.shape):
            value = weights[index]
            weights[index] = value + epsilon
            plus = model.loss(model.forward(ids), targets)
            weights[index] = value - epsilon
            minus = model.loss(model.forward(ids), targets)
            weights[index] = value
            derivative[index] = (plus - minus) / (2 * epsilon)
        numeric.append(derivative)
    numeric_error = max_difference(gradients, numeric)
    assert numeric_error < 1e-7

    # 누적 중 클리핑과 전체 합 이후 클리핑을 동일한 실제 기울기로 비교한다.
    clip_model = VanillaRNN(4, 3, seed=13)
    long_ids = [0, 1, 3, 2] * 32
    long_targets = [1, 3, 2, 0] * 32
    long_cache = clip_model.forward(long_ids)
    early = nested_backward(clip_model, long_cache, long_targets, clip_during_sum=True)
    late = [np.clip(g, -1.0, 1.0) for g in clip_model.backward(long_cache, long_targets)]
    clip_difference = max_difference(early, late)
    assert clip_difference > 0
    return {
        "nested_vs_reverse_max_abs": max_difference(gradients, nested),
        "finite_difference_max_abs": numeric_error,
        "early_vs_late_clip_max_abs": clip_difference,
    }


def stability_check():
    scores = np.array([1000.0, 1001.0, 1002.0])
    with np.errstate(over="ignore", invalid="ignore"):
        original = np.exp(scores) / np.exp(scores).sum()
    stable = np.exp(log_softmax(scores))
    hard_loss = float(-log_softmax(np.array([0.0, -1000.0]))[1])
    assert np.isnan(original).all()
    assert np.isfinite(stable).all() and np.isclose(stable.sum(), 1.0)
    assert hard_loss == 1000.0
    return {
        "input": scores.tolist(),
        "original": [str(v) for v in original],
        "stable": stable.tolist(),
        "stable_sum": float(stable.sum()),
        "loss_when_target_logit_is_1000_below_max": hard_loss,
    }


def timing():
    model = VanillaRNN(42, 32, seed=13)
    rng = np.random.default_rng(13)
    results = []
    for length in (16, 32, 64, 128, 256):
        ids = rng.integers(model.vocab_size, size=length)
        targets = rng.integers(model.vocab_size, size=length)
        cache = model.forward(ids)
        a = lambda: nested_backward(model, cache, targets)
        b = lambda: model.backward(cache, targets)
        assert max_difference(a(), b()) < 1e-9
        nested_times, reverse_times = [], []
        for i in range(9):
            # 순서 효과를 줄이기 위해 두 구현의 실행 순서를 교대한다.
            pair = [(a, nested_times), (b, reverse_times)]
            for operation, samples in (pair if i % 2 == 0 else reversed(pair)):
                start = perf_counter()
                operation()
                samples.append((perf_counter() - start) * 1000)
        nested_ms, reverse_ms = median(nested_times), median(reverse_times)
        results.append({
            "sequence_length": length,
            "nested_ms": nested_ms,
            "reverse_ms": reverse_ms,
            "speedup": nested_ms / reverse_ms,
        })
    return results


def application():
    """장소와 프로토콜의 새 조합에서 이전 문맥이 답을 바꾸는지 본다."""
    sites = ("교실", "실습실", "사무실", "연구실")
    actions = {"DNS": "이름해석", "TLS": "인증서", "HTTP": "응답코드"}
    held_out = {("교실", "DNS"), ("실습실", "TLS"), ("사무실", "HTTP")}
    train, test = [], []
    for site in sites:
        for protocol, action in actions.items():
            sentence = [site, protocol, "점검", action]
            (test if (site, protocol) in held_out else train).append(sentence)

    vocab = sorted({token for seq in train for token in seq})
    word_id = {word: i for i, word in enumerate(vocab)}
    encoded = [[word_id[w] for w in seq] for seq in train]
    model = VanillaRNN(len(vocab), 24, seed=13)
    rng = np.random.default_rng(13)
    epochs = 180
    for _ in range(epochs):
        for i in rng.permutation(len(encoded)):
            model.train_sequence(encoded[i], lr=0.05)

    # 직전 단어 하나만 보는 비교 모델. '점검' 다음에 가장 자주 나온 단어.
    counts = Counter(s[-1] for s in train)
    majority = min(counts, key=lambda w: (-counts[w], w))
    examples = []
    for seq in test:
        prefix, expected = seq[:-1], seq[-1]
        predicted = vocab[model.generate([word_id[w] for w in prefix], 1)[0]]
        examples.append({"prefix": prefix, "expected": expected, "rnn": predicted, "bigram": majority})
    return {
        "training_sentences": len(train),
        "held_out_sentences": len(test),
        "epochs": epochs,
        "seed": 13,
        "rnn_correct": sum(row["rnn"] == row["expected"] for row in examples),
        "bigram_correct": sum(row["bigram"] == row["expected"] for row in examples),
        "examples": examples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="결과 JSON 저장 경로")
    args = parser.parse_args()
    results = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "os": platform.system(),
            "machine": platform.machine(),
        },
        "gradient_checks": gradient_checks(),
        "softmax": stability_check(),
        "timing": timing(),
        "application": application(),
    }
    content = json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(content, encoding="utf-8")
    print(content, end="")


if __name__ == "__main__":
    main()
