"""The other side: a designer who answers the opponent.

The trial is judged by the mean squared bias over all treatment differences, for the worst trend
in the unit ball of the kernel. Layouts keep their blocks: plots are exchanged within rows.
"""

import numpy as np

from .attacks import smooth_kernel
from .layout import Trial


def bias_matrix(t: Trial) -> np.ndarray:
    """M with f' M f = mean squared bias of all pairwise differences caused by the trend f."""
    v = len(t.names)
    A = t.estimator
    return 2 / (v - 1) * A.T @ A  # A is centred: the effects sum to zero


def exposure(M: np.ndarray, G: np.ndarray) -> float:
    """Root mean squared bias for the worst trend with norm 1."""
    L = np.linalg.cholesky(G + 1e-9 * np.eye(len(G)))
    return float(np.sqrt(max(np.linalg.eigvalsh(L.T @ M @ L)[-1], 0)))


def _swaps(t: Trial):
    rows = t.places[:, 0] if t.blocks == "rows" else np.zeros(len(t.places), int)
    n = len(rows)
    return [(i, j) for i in range(n) for j in range(i + 1, n) if rows[i] == rows[j]]


def _only_rows(t):
    if t.blocks not in ("rows", "none"):
        raise ValueError("the designer knows blocks in rows, or no blocks")
    r = np.bincount(t.codes)
    v = len(t.names)
    if t.blocks == "rows" and any(len(q) != v or len(set(q)) != v for q in _by_row(t)):
        raise ValueError("every row must contain every treatment once")
    if len(set(r)) > 1:
        raise ValueError("equal replication is needed")


def _by_row(t):
    return [t.codes[t.places[:, 0] == r] for r in np.unique(t.places[:, 0])]


def harden(t: Trial, reach: float = 3.0, starts: int = 6, rng=0) -> Trial:
    """Exchange plots within blocks until the worst trend does as little harm as possible."""
    _only_rows(t)
    rng = np.random.default_rng(rng)
    G = smooth_kernel(t, reach)
    Q = np.eye(len(G)) - t.block_projection
    W, v = Q @ G @ Q, len(t.names)
    pairs = _swaps(t)
    best = (np.inf, None)
    for s in range(starts):
        codes = t.codes.copy()
        if s:
            for i, j in (pairs[k] for k in rng.integers(len(pairs), size=4 * len(codes))):
                codes[i], codes[j] = codes[j], codes[i]
        X = (codes[:, None] == np.arange(v)).astype(float)
        value = np.linalg.eigvalsh(X.T @ W @ X)[-1]
        better = True
        while better:
            better = False
            for k in rng.permutation(len(pairs)):
                i, j = pairs[k]
                if codes[i] == codes[j]:
                    continue
                X[[i, j]] = X[[j, i]]
                new = np.linalg.eigvalsh(X.T @ W @ X)[-1]
                if new < value - 1e-10:
                    codes[i], codes[j] = codes[j], codes[i]
                    value, better = new, True
                else:
                    X[[i, j]] = X[[j, i]]
        if value < best[0]:
            best = (value, codes)
    return t.with_codes(best[1])


def _answer(t: Trial, W, pairs, rng, starts=3):
    """Layout with the smallest trace(X' W X): the best answer to a known mixture of trends."""
    v, best = len(t.names), (np.inf, None)
    for _ in range(starts):
        codes = t.codes.copy()
        for i, j in (pairs[k] for k in rng.integers(len(pairs), size=4 * len(codes))):
            codes[i], codes[j] = codes[j], codes[i]
        X = (codes[:, None] == np.arange(v)).astype(float)
        H = W @ X
        i, j = np.array(pairs).T
        while True:
            a, b = codes[i], codes[j]
            d = 2 * (H[j, a] - H[i, a] + H[i, b] - H[j, b]) + 2 * (W[i, i] + W[j, j] - 2 * W[i, j])
            d = np.where(a == b, 0, d)
            k = int(np.argmin(d))
            if d[k] > -1e-10:
                break
            p, q = i[k], j[k]
            codes[p], codes[q] = codes[q], codes[p]
            X[[p, q]] = X[[q, p]]
            H = W @ X
        value = float(np.sum(X * H))
        if value < best[0]:
            best = (value, codes)
    return best


def play(t: Trial, reach: float = 3.0, rounds: int = 300, rng=0) -> dict:
    """Designer and opponent take turns, each answering all earlier moves of the other.

    The opponent keeps a mixture of trends (matrix multiplicative weights), the designer collects
    layouts. Drawing one of these layouts at random is the designer's strategy. `upper` is the
    harm that it allows, `lower` what the opponent can force. The value of the game is between.
    """
    _only_rows(t)
    rng = np.random.default_rng(rng)
    n, v = len(t.places), len(t.names)
    G = smooth_kernel(t, reach)
    L = np.linalg.cholesky(G + 1e-9 * np.eye(n))
    Q = np.eye(n) - t.block_projection
    r = n // v
    scale = 2 / ((v - 1) * r**2)
    pairs = _swaps(t)
    total, S = np.zeros((n, n)), np.eye(n) / n
    lower, layouts, mixed = 0.0, [], np.zeros((n, n))
    top = None
    for k in range(1, rounds + 1):
        mixed += S
        value, codes = _answer(t, Q @ L @ S @ L.T @ Q, pairs, rng)
        layouts.append(codes)
        X = (codes[:, None] == np.arange(v)).astype(float)
        B = L.T @ Q @ X
        K = scale * (B @ B.T)
        total += K
        top = top or np.linalg.eigvalsh(K)[-1]
        w, U = np.linalg.eigh(np.sqrt(np.log(n) / (rounds)) / top * 2 * total)
        w = np.exp(w - w[-1])
        S = (U * (w / w.sum())) @ U.T
        if k % 25 == 0 or k == rounds:
            low, _ = _answer(t, Q @ L @ (mixed / k) @ L.T @ Q, pairs, rng, 10)
            lower = max(lower, scale * low)
    upper = float(np.linalg.eigvalsh(total / rounds)[-1])
    return {"upper": float(np.sqrt(upper)), "lower": float(np.sqrt(lower)), "layouts": layouts}
