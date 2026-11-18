"""은닉 상태의 수식과 수업 코드가 같은 값을 내는지 작은 배열로 확인한다."""

import numpy as np

from .model import log_softmax


def main() -> None:
    # 첫 번째 시점을 이미 처리했다고 가정한다. 사전 순서는 아래 세 단어다.
    words = ("나라의", "말이", "중국과")
    current = np.array([[0.0], [1.0], [0.0]])  # '말이'
    previous = np.array([[0.10], [0.20]])

    # 수식의 W_x, W_h는 수업 코드에서 각각 U, W에 해당한다.
    U = np.array([[0.20, 0.60, -0.40], [0.10, -0.20, 0.30]])
    W = np.array([[0.50, 0.10], [-0.30, 0.20]])
    V = np.array([[0.30, 0.10], [-0.20, 0.40], [0.10, -0.50]])
    bias = np.zeros((2, 1))  # 원본에 생략된 b_h를 0으로 놓고 비교한다.

    from_input = U @ current
    from_previous = W @ previous
    before_tanh = from_input + from_previous + bias
    hidden = np.tanh(before_tanh)

    # 수업 노트북 C05에서 사용한 형태로 한 번 더 계산한다.
    original_hidden = np.tanh(np.dot(U, current) + np.dot(W, previous))
    np.testing.assert_allclose(hidden, original_hidden, rtol=0, atol=1e-12)

    logits = (V @ hidden).ravel()
    log_probs = log_softmax(logits)
    probs = np.exp(log_probs)
    target_id = words.index("중국과")

    np.set_printoptions(precision=4, suppress=True)
    print("W_x @ x_t       ", from_input.ravel())
    print("W_h @ h_(t-1)   ", from_previous.ravel())
    print("tanh input      ", before_tanh.ravel())
    print("h_t             ", hidden.ravel())
    print("logits          ", logits)
    print("probabilities   ", probs)
    print("argmax          ", words[int(np.argmax(probs))])
    print("target          ", words[target_id])
    print(f"target loss      {-log_probs[target_id]:.6f}")


if __name__ == "__main__":
    main()
