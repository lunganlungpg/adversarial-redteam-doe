"""Rebuild results/ and assets/: python examples/run.py [--quick]"""

import sys

import figstyle as fs
import matplotlib.pyplot as plt
import numpy as np

import redteam as R

QUICK = "--quick" in sys.argv
DRAWS = 5 if QUICK else 300


def blocks(v, b, seed):
    r = np.random.default_rng(seed)
    return R.Trial.of([[chr(65 + i) for i in r.permutation(v)] for _ in range(b)])


def systematic(v, b):
    return R.Trial.of([[chr(65 + i) for i in range(v)]] * b)


def shifted(v, b):
    """Each block starts with the next treatment: ABCDEF, BCDEFA, ..."""
    return R.Trial.of([[chr(65 + (i + 2 * k) % v) for i in range(v)] for k in range(b)])


def layouts():
    """Harm in standard errors of a difference, and false alarms of the F test."""
    rows = []
    kinds = {
        "same order in all blocks": [systematic(6, 4)],
        "shifted by two": [shifted(6, 4)],
        "random blocks": [blocks(6, 4, s) for s in range(DRAWS)],
        "hardened against smooth trends": [
            R.harden(blocks(6, 4, s), starts=3, rng=s) for s in range(max(2, DRAWS // 10))
        ],
    }
    for name, many in kinds.items():
        smooth = [R.trend(t) for t in many]
        named = [R.named_trend(t) for t in many]
        loss = [R.lost_plots(t, 2).harm for t in many[:20]]
        corr = [R.correlation(t).harm for t in many[:40]]
        rows.append(
            {
                "layout": name,
                "smooth_trend": float(np.mean([a.harm for a in smooth])),
                "false_alarms": float(
                    np.mean([t.false_alarms(a.field, 4000) for t, a in zip(many, smooth)])
                ),
                "known_trouble": float(np.mean([a.harm for a in named])),
                "false_alarms_known": float(
                    np.mean([t.false_alarms(a.field, 4000) for t, a in zip(many, named)])
                ),
                "two_lost_plots": float(np.mean(loss)),
                "correlated_errors": float(np.mean(corr)),
            }
        )
    fs.table("layouts", rows, 3)


def friendly():
    """Random smooth trends of the same strength find only a part of the damage."""
    rng = np.random.default_rng(1)
    out = {1: [], 100: [], 10000: []}
    for s in range(3 if QUICK else 40):
        t = blocks(6, 4, s)
        L = np.linalg.cholesky(R.smooth_kernel(t) + 1e-10 * np.eye(24))
        worst = R.trend(t).details["bias"]
        z = rng.normal(size=(200 if QUICK else 10000, 24))
        e = 2 * (z / np.linalg.norm(z, axis=1, keepdims=True)) @ (t.estimator @ L).T
        harm = (e.max(1) - e.min(1)) / worst
        for k in out:
            out[k].append(harm.mean() if k == 1 else harm[:k].max())
    fs.table(
        "friendly",
        [{"random_trends": k, "share_of_worst": float(np.mean(v))} for k, v in out.items()],
        3,
    )


def game():
    rows = []
    for v, b in ((4, 4),) if QUICK else ((4, 4), (6, 4), (5, 5), (8, 4), (12, 3)):
        t = blocks(v, b, 0)
        G = R.smooth_kernel(t)
        one = [R.exposure(R.bias_matrix(blocks(v, b, s)), G) for s in range(DRAWS)]
        Q = np.eye(v * b) - t.block_projection
        every = R.exposure(2 / ((v - 1) * b**2) * Q, G)
        fixed = R.exposure(R.bias_matrix(R.harden(t, starts=2 if QUICK else 10)), G)
        g = R.play(t, rounds=30 if QUICK else 400)
        rows.append(
            {
                "treatments": v,
                "blocks": b,
                "one_random_layout_known": float(np.mean(one)),
                "random_blocks_not_known": every,
                "best_fixed_layout": fixed,
                "best_mixture": g["upper"],
                "opponent_can_force": g["lower"],
            }
        )
    fs.table("game", rows, 3)


def transfer():
    """Hardened against one opponent: how does it do against others?"""
    rows = []
    n = 3 if QUICK else 40
    normal = [blocks(6, 4, s) for s in range(n)]
    hard = [R.harden(t, starts=2, rng=s) for s, t in enumerate(normal)]
    for reach in (1.0, 1.5, 3.0, 6.0, 12.0):
        a, b = (
            np.mean([R.exposure(R.bias_matrix(t), R.smooth_kernel(t, reach)) for t in q])
            for q in (normal, hard)
        )
        rows.append(
            {"reach": reach, "random": float(a), "hardened_for_3": float(b), "ratio": float(b / a)}
        )
    fs.table("transfer", rows, 3)


def papadakis(t, y):
    """Analysis with neighbours: residuals of the plots next to each other as a covariate."""
    v = len(t.names)
    Q = np.eye(len(y)) - t.block_projection
    X = Q @ (t.codes[:, None] == np.arange(v)).astype(float)
    e = Q @ y - X @ (t.estimator @ y)
    near = (np.abs(t.places[:, None] - t.places[None]).sum(-1) == 1).astype(float)
    z = Q @ (near @ e / near.sum(1))
    H = np.column_stack([X, z])
    b = np.linalg.pinv(H) @ (Q @ y)
    return b[:v] - b[:v].mean()


def learning():
    """An opponent that only sees the results of the analysis."""
    rows = []
    for name, f in (("blocks", lambda t, y: t.estimator @ y), ("blocks and neighbours", papadakis)):
        found, exact = [], []
        for s in range(2 if QUICK else 12):
            t = blocks(6, 4, s)
            _, harm = R.black_box(t, f, steps=5 if QUICK else 150, noise=0.0, rng=s)
            found.append(harm)
            exact.append(R.trend(t).details["bias"])
        rows.append(
            {
                "analysis": name,
                "worst_bias_found": float(np.mean(found)),
                "closed_form_for_blocks": float(np.mean(exact)),
            }
        )
    fs.table("learning", rows, 3)


def picture():
    show = {
        "Same order in all blocks": systematic(6, 4),
        "Random blocks": blocks(6, 4, 7),
        "Hardened": R.harden(blocks(6, 4, 7)),
    }
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for a, (name, t) in zip(ax, show.items()):
        w = R.trend(t)
        f = np.zeros(t.shape)
        f[tuple(t.places.T)] = w.field
        a.imshow(
            f,
            cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list(
                "d", [fs.BLUE, "#f3f2ee", fs.ORANGE]
            ),
            vmin=-2,
            vmax=2,
        )
        for (r, c), k in zip(t.places, t.codes):
            hit = t.names[k] in w.pair
            a.text(
                c,
                r,
                t.names[k],
                ha="center",
                va="center",
                fontsize=14 if hit else 10,
                fontweight="bold" if hit else None,
            )
        a.set(
            xticks=[],
            yticks=[],
            title=f"{name}\n{w.harm:.1f} standard errors, false alarms {100 * t.false_alarms(w.field):.0f} %",
        )
        a.title.set_fontsize(10)
        a.grid(False)
    fs.save(fig, "attack")


if __name__ == "__main__":
    layouts()
    friendly()
    game()
    transfer()
    learning()
    if not QUICK:
        picture()
