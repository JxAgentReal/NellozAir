import numpy as np

from .encoder import CONTEXT_WIDTH, HISTORY_WIDTH, SIGNAL_WIDTH
from .model import fusion_forward, softmax


def fit_fusion(x, y, classes, width, regularization, seed):
    """Train two experts with an input-conditioned, learned fusion gate."""
    rng = np.random.default_rng(seed)
    base = CONTEXT_WIDTH + SIGNAL_WIDTH

    def weight(m, n):
        return (rng.standard_normal((m, n)).astype(np.float32) * np.sqrt(1 / m)).astype(np.float32)

    weights = [
        weight(base, width), np.zeros(width, dtype=np.float32), weight(width, classes),
        np.zeros(classes, dtype=np.float32),
        weight(HISTORY_WIDTH, width), np.zeros(width, dtype=np.float32), weight(width, classes),
        np.zeros(classes, dtype=np.float32), weight(base + 2, 1) * .1, np.zeros(1, dtype=np.float32),
    ]
    first = [np.zeros_like(w) for w in weights]
    second = [np.zeros_like(w) for w in weights]
    counts = np.bincount(y, minlength=classes)
    balance = np.sqrt(len(y) / (classes * counts[y])).astype(np.float32)
    step = 0
    for _ in range(34):
        order = rng.permutation(len(y))
        for start in range(0, len(y), 256):
            batch = order[start:start + 256]
            logits, (c, t, g_input, ch, th, context, history, g) = fusion_forward(x[batch], weights)
            delta = softmax(logits)
            delta[np.arange(len(batch)), y[batch]] -= 1
            delta *= (balance[batch] / balance[batch].sum())[:, None]
            dc, dt = delta * g, delta * (1 - g)
            dhc = (dc @ weights[2].T) * (ch > 0)
            dht = (dt @ weights[6].T) * (th > 0)
            dg = np.sum(delta * (context - history), axis=1, keepdims=True) * g * (1 - g)
            grads = [c.T @ dhc, dhc.sum(axis=0), ch.T @ dc, dc.sum(axis=0),
                     t.T @ dht, dht.sum(axis=0), th.T @ dt, dt.sum(axis=0), g_input.T @ dg, dg.sum(axis=0)]
            step += 1
            for value, mean, variance, grad in zip(weights, first, second, grads):
                if value.ndim == 2:
                    grad += (regularization / 100) * value
                mean *= .9
                mean += .1 * grad
                variance *= .999
                variance += .001 * grad * grad
                value -= .003 * (mean / (1 - .9**step)) / (np.sqrt(variance / (1 - .999**step)) + 1e-8)
    return [weight.tolist() for weight in weights]
