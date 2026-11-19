"""수업의 게이트 식을 유지하고 계산·기울기·갱신을 나눈 NumPy LSTM."""

from dataclasses import dataclass
import numpy as np
from ..rnn.model import log_softmax


def sigmoid(x):
    # exp에 양수가 크게 들어가지 않도록 부호를 나누어 계산한다.
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1 / (1 + e), e / (1 + e))


@dataclass
class Cache:
    ids: np.ndarray
    h: np.ndarray
    c: np.ndarray
    joined: np.ndarray
    gates: dict
    log_probs: np.ndarray


class LSTM:
    def __init__(self, vocab_size, hidden_size=25, seed=13):
        if vocab_size < 2 or hidden_size < 1:
            raise ValueError('사전 크기는 2 이상, 은닉 크기는 1 이상이어야 합니다.')
        self.vocab_size, self.hidden_size = vocab_size, hidden_size
        rng = np.random.default_rng(seed)
        self.params = {}
        for gate in ('f', 'i', 'c', 'o'):
            self.params['W'+gate] = rng.normal(0, .1, (hidden_size, hidden_size+vocab_size))
            self.params['b'+gate] = np.zeros(hidden_size)
        self.params['Wy'] = rng.normal(0, 1, (vocab_size, hidden_size))
        self.params['by'] = np.zeros(vocab_size)

    def ids(self, values):
        values = np.asarray(values)
        if values.ndim != 1 or not values.size or values.dtype.kind not in 'iu':
            raise ValueError('비어 있지 않은 1차원 정수 ID 목록이 필요합니다.')
        if np.any(values < 0) or np.any(values >= self.vocab_size):
            raise ValueError('사전 범위를 벗어난 ID입니다.')
        return values

    def step(self, token_id, previous_h, previous_c):
        x = np.zeros(self.vocab_size)
        x[token_id] = 1
        joined = np.concatenate((previous_h, x))
        p = self.params
        f = sigmoid(p['Wf'] @ joined + p['bf'])
        i = sigmoid(p['Wi'] @ joined + p['bi'])
        candidate = np.tanh(p['Wc'] @ joined + p['bc'])
        o = sigmoid(p['Wo'] @ joined + p['bo'])
        cell = f * previous_c + i * candidate  # 이전 기억 유지 + 새 기억 추가
        hidden = o * np.tanh(cell)            # 밖으로 드러낼 기억
        return hidden, cell, joined, (f, i, candidate, o), p['Wy'] @ hidden + p['by']

    def forward(self, values):
        ids = self.ids(values)
        h = np.zeros((len(ids)+1, self.hidden_size))
        c = np.zeros_like(h)  # 문장이 바뀔 때 h와 c 모두 0에서 시작한다.
        joined = np.empty((len(ids), self.hidden_size+self.vocab_size))
        gates = {k: np.empty((len(ids), self.hidden_size)) for k in ('f','i','c','o')}
        scores = np.empty((len(ids), self.vocab_size))
        for t, token in enumerate(ids):
            h[t+1], c[t+1], joined[t], values, scores[t] = self.step(token, h[t], c[t])
            for key, value in zip(gates, values):
                gates[key][t] = value
        return Cache(ids, h, c, joined, gates, log_softmax(scores))

    def targets(self, cache, values):
        ids = self.ids(values)
        if len(ids) != len(cache.ids):
            raise ValueError('입력과 정답 길이가 다릅니다.')
        return ids

    def loss(self, cache, values):
        targets = self.targets(cache, values)
        return float(-cache.log_probs[np.arange(len(targets)), targets].sum())

    def backward(self, cache, values):
        targets = self.targets(cache, values)
        p, g = self.params, {k: np.zeros_like(v) for k,v in self.params.items()}
        errors = np.exp(cache.log_probs)
        errors[np.arange(len(targets)), targets] -= 1
        dh_next, dc_next = np.zeros(self.hidden_size), np.zeros(self.hidden_size)
        for t in range(len(targets)-1, -1, -1):
            f, i, candidate, o = (cache.gates[k][t] for k in ('f','i','c','o'))
            dh = p['Wy'].T @ errors[t] + dh_next
            g['Wy'] += np.outer(errors[t], cache.h[t+1])
            g['by'] += errors[t]
            dc = dh * o * (1-np.tanh(cache.c[t+1])**2) + dc_next
            gate_errors = {
                'f': dc * cache.c[t] * f * (1-f),
                'i': dc * candidate * i * (1-i),
                'c': dc * i * (1-candidate**2),
                'o': dh * np.tanh(cache.c[t+1]) * o * (1-o),
            }
            djoined = np.zeros(self.hidden_size+self.vocab_size)
            for key, delta in gate_errors.items():
                g['W'+key] += np.outer(delta, cache.joined[t])
                g['b'+key] += delta
                djoined += p['W'+key].T @ delta
            dh_next = djoined[:self.hidden_size]  # 이전 hidden 경로로 보냄
            dc_next = f * dc                     # 이전 cell 경로로 보냄
        return g

    def train_sequence(self, sequence, lr=.05):
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError('학습률은 유한한 양수여야 합니다.')
        ids = self.ids(sequence)
        if len(ids) < 2:
            raise ValueError('토큰이 두 개 이상 필요합니다.')
        cache = self.forward(ids[:-1])
        gradients = self.backward(cache, ids[1:])
        for key in self.params:
            self.params[key] -= lr * np.clip(gradients[key], -1, 1)
        return self.loss(cache, ids[1:]) / (len(ids)-1)

    def generate(self, prefix, steps):
        if steps < 0:
            raise ValueError('생성 길이는 0 이상이어야 합니다.')
        cache = self.forward(prefix)
        h, c, scores = cache.h[-1], cache.c[-1], cache.log_probs[-1]
        output = []
        for t in range(steps):
            token = int(np.argmax(scores))
            output.append(token)
            if t+1 < steps:
                h, c, _, _, scores = self.step(token, h, c)
        return output
