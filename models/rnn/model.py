"""다음 토큰을 예측하는 단층 RNN. 순전파와 BPTT를 NumPy로 구현한다."""

from dataclasses import dataclass

import numpy as np


def log_softmax(scores: np.ndarray) -> np.ndarray:
    """마지막 축의 점수를 수치적으로 안정적인 로그 확률로 바꾼다."""
    shifted = scores - scores.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


@dataclass
class ForwardPass:
    ids: np.ndarray
    states: np.ndarray
    log_probs: np.ndarray


class VanillaRNN:
    def __init__(self, vocab_size: int, hidden_size: int = 24, seed: int = 13):
        if vocab_size < 2 or hidden_size < 1:
            raise ValueError("사전 항목은 두 개 이상, 은닉 차원은 한 개 이상이어야 합니다.")
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.U = rng.normal(0, 0.1, (hidden_size, vocab_size))
        self.W = rng.normal(0, 0.1, (hidden_size, hidden_size))
        self.V = rng.normal(0, 0.1, (vocab_size, hidden_size))

    def step(self, token_id: int, previous: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # U @ one_hot(token_id)와 같은 열을 바로 찾는다.
        hidden = np.tanh(self.U[:, token_id] + self.W @ previous)
        # 은닉 상태를 다음 단어별 점수(logits)로 바꾼다.
        return hidden, self.V @ hidden

    def _token_ids(self, ids: list[int] | np.ndarray) -> np.ndarray:
        tokens = np.asarray(ids)
        if tokens.ndim != 1 or not tokens.size or tokens.dtype.kind not in "iu":
            raise ValueError("비어 있지 않은 1차원 정수 ID 목록이 필요합니다.")
        if np.any(tokens < 0) or np.any(tokens >= self.vocab_size):
            raise ValueError("사전 범위를 벗어난 ID가 있습니다.")
        return tokens

    def forward(self, ids: list[int] | np.ndarray) -> ForwardPass:
        tokens = self._token_ids(ids)
        states = np.zeros((len(tokens) + 1, self.hidden_size))
        scores = np.empty((len(tokens), self.vocab_size))
        for t, token_id in enumerate(tokens):
            states[t + 1], scores[t] = self.step(token_id, states[t])
        return ForwardPass(tokens, states, log_softmax(scores))

    def _targets(self, result: ForwardPass, targets: list[int] | np.ndarray) -> np.ndarray:
        ids = self._token_ids(targets)
        if len(ids) != len(result.ids):
            raise ValueError("입력과 정답의 길이가 같아야 합니다.")
        return ids

    def loss(self, result: ForwardPass, targets: list[int] | np.ndarray) -> float:
        ids = self._targets(result, targets)
        return float(-result.log_probs[np.arange(len(ids)), ids].sum())

    def backward(self, result: ForwardPass, targets: list[int] | np.ndarray) -> tuple[np.ndarray, ...]:
        ids = self._targets(result, targets)
        # dL/dz = p - 정답 원핫. 원래 log_probs는 보존한다.
        errors = np.exp(result.log_probs)
        errors[np.arange(len(ids)), ids] -= 1.0
        dU, dW, dV = (np.zeros_like(w) for w in (self.U, self.W, self.V))
        future = np.zeros(self.hidden_size)
        for t in range(len(ids) - 1, -1, -1):
            hidden, previous = result.states[t + 1], result.states[t]
            # 현재 출력의 영향과 뒤 시점에서 넘어온 영향을 합친다.
            dz = errors[t]
            dV += np.outer(dz, hidden)
            delta = (self.V.T @ dz + future) * (1 - hidden**2)
            dW += np.outer(delta, previous)
            dU[:, result.ids[t]] += delta
            future = self.W.T @ delta
        return dU, dW, dV

    def train_sequence(self, sequence: list[int], lr: float = 0.05, clip: float = 1.0) -> float:
        if not np.isfinite(lr) or lr <= 0 or not np.isfinite(clip) or clip <= 0:
            raise ValueError("학습률과 클리핑 범위는 유한한 양수여야 합니다.")
        tokens = self._token_ids(sequence)
        if len(tokens) < 2:
            raise ValueError("다음 토큰을 학습하려면 토큰 두 개 이상이 필요합니다.")
        # 문장마다 h=0에서 시작한다. 입력과 정답은 한 토큰씩 어긋난다.
        result = self.forward(tokens[:-1])
        targets = tokens[1:]
        loss = self.loss(result, targets) / len(targets)
        for weights, gradient in zip((self.U, self.W, self.V), self.backward(result, targets)):
            # 모든 시점의 기울기를 합한 뒤 업데이트 직전에 크기를 제한한다.
            weights -= lr * np.clip(gradient, -clip, clip)
        return loss

    def generate(self, prefix: list[int], steps: int) -> list[int]:
        """접두사를 읽고 선택한 토큰을 다음 입력으로 계속 사용한다."""
        if steps < 0:
            raise ValueError("생성 길이는 0 이상이어야 합니다.")
        # 마지막 접두사 위치의 점수가 첫 생성 토큰을 결정한다.
        result = self.forward(prefix)
        hidden = result.states[-1]
        scores = result.log_probs[-1]
        generated = []
        for t in range(steps):
            token_id = int(np.argmax(scores))
            generated.append(token_id)
            if t + 1 < steps:
                hidden, scores = self.step(token_id, hidden)
        return generated
