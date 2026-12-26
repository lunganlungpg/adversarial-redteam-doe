"""The opponent. Every attack has a budget, and finds the most harmful use of it."""

import dataclasses
from itertools import combinations

import numpy as np

from .layout import Trial, worst_pair


@dataclasses.dataclass(frozen=True)
class Attack:
    """`harm` is on a common scale: 1 = as bad as one standard error of a treatment difference."""

    name: str
    words: str
    harm: float
    pair: tuple[str, str]
    field: np.ndarray | None = dataclasses.field(default=None, repr=False)  # added to the plots
    plots: tuple[int, ...] = ()  # plots that are lost
    details: dict = dataclasses.field(default_factory=dict)


def smooth_kernel(t: Trial, reach: float = 3.0) -> np.ndarray:
    """Allowed trends: Matérn 5/2 kernel. `reach` in plots: larger means smoother."""
    d = np.sqrt(((t.places[None] - t.places[:, None]) ** 2).sum(-1)) * np.sqrt(5) / reach
    return (1 + d + d**2 / 3) * np.exp(-d)


def _pairs(M):
    d = np.diag(M)
    return np.maximum(d[:, None] + d[None] - 2 * M, 0)


def trend(t: Trial, strength: float = 2.0, reach: float = 3.0) -> Attack:
    """The smooth field trend that biases some treatment difference most.

    Trends f with norm at most `strength` in the space of the kernel are allowed. No plot then
    deviates by more than `strength` plot standard deviations. The maximum has a closed form.
    """
    G = smooth_kernel(t, reach)
    A = t.estimator
    B = _pairs(A @ G @ A.T)
    i, j = worst_pair(B / np.where(t.pair_variance > 0, t.pair_variance, np.inf))
    a = A[i] - A[j]
    bias = strength * np.sqrt(B[i, j])
    f = strength**2 * (G @ a) / bias if bias > 0 else np.zeros(len(a))
    harm = bias / np.sqrt(t.pair_variance[i, j])
    words = f"a smooth trend, most like {describe(t, f)}"
    return Attack(
        "smooth trend", words, float(harm), (t.names[i], t.names[j]), f, (), {"bias": float(bias)}
    )


def patterns(t: Trial) -> dict[str, np.ndarray]:
    """Trends with a name. Each is scaled to a range from -1 to 1."""
    R, C = t.shape
    r, c = t.places.T
    out = {}
    if R > 1:
        out["a slope from the first to the last row"] = 2 * r / (R - 1) - 1
    if C > 1:
        out["a slope from the first to the last column"] = 2 * c / (C - 1) - 1
    if R > 1 and C > 1:
        out["a slope along the diagonal"] = r / (R - 1) + c / (C - 1) - 1
        out["a slope along the other diagonal"] = r / (R - 1) - c / (C - 1)
    if R > 2 and C > 2:
        edge = (r == 0) | (c == 0) | (r == R - 1) | (c == C - 1)
        out["different plots at the border"] = 2.0 * edge - 1
    for size, k, word in ((R, r, "rows"), (C, c, "columns")):
        for period in range(2, min(size, 6) + 1):
            for phase in range(period if period > 2 else 1):
                hit = k % period == phase
                name = f"every {('second', 'third', 'fourth', 'fifth', 'sixth')[period - 2]} of the {word}"
                name += f", from number {phase + 1}"
                out[name + " (machine or tractor lane)"] = np.where(hit, 1.0, -1.0)
    for r0 in range(R):
        for c0 in range(C):
            d2 = (r - r0) ** 2 + (c - c0) ** 2
            name = f"a spot around row {r0 + 1}, column {c0 + 1}"
            out[name] = 2 * np.exp(-d2 / (2 * max(1.0, min(R, C) / 4) ** 2)) - 1
    return out


def describe(t: Trial, f: np.ndarray) -> str:
    """The named trend that resembles f most, after removing what the analysis removes."""
    Q = np.eye(len(f)) - t.block_projection
    g = Q @ f
    best, name = -1.0, "nothing in particular"
    for word, p in patterns(t).items():
        q = Q @ p
        size = np.linalg.norm(q) * np.linalg.norm(g)
        if size > 1e-9 and abs(q @ g) / size > best + 1e-9:
            best, name = abs(q @ g) / size, word
    return name


def named_trend(t: Trial, strength: float = 2.0) -> Attack:
    """The worst of the trends with a name: slopes, borders, lanes, spots."""
    A, best = t.estimator, None
    for name, p in patterns(t).items():
        e = A @ (strength / 2 * p)
        d = np.abs(e[:, None] - e[None])
        i, j = worst_pair(d / np.where(t.pair_variance > 0, np.sqrt(t.pair_variance), np.inf))
        if i == j:  # the analysis removes this trend completely
            i, j = 0, 1
        harm = float(d[i, j] / np.sqrt(t.pair_variance[i, j]))
        if best is None or harm > best.harm + 1e-12:
            low, high = sorted((i, j), key=lambda k: e[k])
            best = Attack(
                "known trouble",
                name,
                harm,
                (t.names[high], t.names[low]),
                strength / 2 * p,
                (),
                {"bias": float(d[i, j])},
            )
    return best


def _loss_value(t: Trial, drop):
    s = t.without(drop)
    if len(s.names) < len(t.names) or not s.connected:
        return np.inf, None
    V = s.pair_variance / t.pair_variance.clip(1e-12)
    np.fill_diagonal(V, 0)
    i, j = worst_pair(V)
    return float(np.sqrt(V[i, j])), (t.names[i], t.names[j])


def lost_plots(t: Trial, count: int = 2, exact_up_to: int = 20000) -> Attack:
    """The plots whose loss widens the interval of some difference most.

    All sets are tried if there are not too many, otherwise plots are taken one after the other.
    """
    from math import comb

    n = len(t.places)
    if comb(n, count) <= exact_up_to:
        best = max(
            ((*_loss_value(t, s), s) for s in combinations(range(n), count)), key=lambda x: x[0]
        )
    else:
        s = ()
        for _ in range(count):
            options = [(*_loss_value(t, (*s, i)), (*s, i)) for i in range(n) if i not in s]
            best = max(options, key=lambda x: x[0])
            s = best[2]
    return _loss(t, "lost plots", *best)


def lost_patch(t: Trial, rows: int = 2, columns: int = 2) -> Attack:
    """The worst place for hail or flood that destroys a rectangle."""
    R, C = t.shape
    r, c = t.places.T
    options = []
    for r0 in range(max(1, R - rows + 1)):
        for c0 in range(max(1, C - columns + 1)):
            hit = np.flatnonzero((r >= r0) & (r < r0 + rows) & (c >= c0) & (c < c0 + columns))
            options.append((*_loss_value(t, hit), tuple(int(i) for i in hit)))
    return _loss(t, "lost patch", *max(options, key=lambda x: x[0]))


def _loss(t, name, ratio, pair, plots):
    where = ", ".join(f"({t.places[i][0] + 1}, {t.places[i][1] + 1})" for i in plots)
    if np.isinf(ratio):
        words = (
            f"losing the plots (row, column) {where}: some difference can no longer be estimated"
        )
        return Attack(
            name, words, np.inf, pair or ("?", "?"), None, tuple(plots), {"wider": np.inf}
        )
    words = (
        f"losing the plots (row, column) {where}: the interval gets {100 * (ratio - 1):.0f} % wider"
    )
    return Attack(name, words, ratio - 1, pair, None, tuple(plots), {"wider": ratio - 1})


def correlation(t: Trial, highest: float = 0.9) -> Attack:
    """Correlated errors for which the analysis is most overconfident.

    Errors are an AR(1) process along rows and columns. Reported: true variance of a difference
    divided by the average variance that the analysis states.
    """
    A, M = t.estimator, t.residual_projection
    dr = np.abs(np.subtract.outer(t.places[:, 0], t.places[:, 0]))
    dc = np.abs(np.subtract.outer(t.places[:, 1], t.places[:, 1]))
    best = (0.0,)
    for a in np.linspace(0, highest, 10):
        for b in np.linspace(0, highest, 10):
            S = a**dr * b**dc
            stated = np.trace(M @ S) / t.df
            ratio = (
                _pairs(A @ S @ A.T)
                / np.where(t.pair_variance > 0, t.pair_variance, np.inf)
                / stated
            )
            i, j = worst_pair(ratio)
            if ratio[i, j] > best[0]:
                best = (float(ratio[i, j]), float(a), float(b), i, j)
    q, a, b, i, j = best
    words = (
        f"errors with correlation {a:.1f} between rows and {b:.1f} between columns: "
        f"the real standard error is {np.sqrt(q):.2f} times the stated one"
    )
    return Attack(
        "correlated errors",
        words,
        float(np.sqrt(q) - 1),
        (t.names[i], t.names[j]),
        None,
        (),
        {"ratio": float(np.sqrt(q)), "rows": a, "columns": b},
    )


def black_box(
    t: Trial, analysis, strength=2.0, reach=3.0, steps=60, noise=0.0, rng=0
) -> tuple[np.ndarray, float]:
    """Attack any analysis, also one that is not linear, by an evolution strategy.

    `analysis(trial, y)` returns one effect per treatment. The opponent only sees these numbers.
    Returns the trend and the largest wrong difference that it causes.
    """
    rng = np.random.default_rng(rng)
    n = len(t.places)
    L = np.linalg.cholesky(smooth_kernel(t, reach) + 1e-9 * np.eye(n))
    error = rng.normal(0, noise, n) if noise else np.zeros(n)
    base = np.asarray(analysis(t, error)) if noise else 0.0

    def harm(z):
        e = np.asarray(analysis(t, strength * L @ (z / np.linalg.norm(z)) + error)) - base
        return float(e.max() - e.min())

    many = 24
    mean = rng.normal(size=n) / np.sqrt(n)
    scale, best = 0.7, (-np.inf, None)
    for _ in range(steps):
        Z = mean + scale * rng.normal(size=(many, n)) / np.sqrt(n)
        value = np.array([harm(z) for z in Z])
        order = np.argsort(-value)[: many // 4]
        if value[order[0]] > best[0]:
            best = (float(value[order[0]]), Z[order[0]])
        mean = Z[order].mean(0)
        mean /= np.linalg.norm(mean)
        scale *= 0.95
    z = best[1] / np.linalg.norm(best[1])
    return strength * L @ z, best[0]


def red_team(t: Trial, strength: float = 2.0, reach: float = 3.0, lost: int = 2) -> list[Attack]:
    """All attacks, the worst first."""
    if not t.connected:
        raise ValueError("this layout cannot compare all its treatments, no attack is needed")
    out = [trend(t, strength, reach), named_trend(t, strength), lost_plots(t, lost), lost_patch(t)]
    if t.df > 0:
        out.append(correlation(t))
    return sorted(out, key=lambda a: -a.harm)
