from pathlib import Path

import numpy as np
import pytest

import redteam as R
from redteam.cli import main

rng = np.random.default_rng(0)


def blocks(v, b, seed=0):
    r = np.random.default_rng(seed)
    return R.Trial.of([[chr(65 + i) for i in r.permutation(v)] for _ in range(b)])


def systematic(v, b):
    return R.Trial.of([[chr(65 + i) for i in range(v)]] * b)


def test_estimator_is_least_squares():
    t = R.Trial.of([["A", "B", "C", "A"], ["C", "", "A", "B"], ["B", "C", "B", "A"]], "both")
    r, c = t.places.T
    X = np.column_stack(
        [t.codes == k for k in range(3)] + [r == k for k in range(3)] + [c == k for k in range(4)]
    ).astype(float)
    y = rng.normal(size=len(r))
    b = np.linalg.pinv(X) @ y
    np.testing.assert_allclose(t.estimator @ y, b[:3] - b[:3].mean(), atol=1e-9)
    assert t.df == len(r) - np.linalg.matrix_rank(X)
    np.testing.assert_allclose(t.residual_projection @ y, y - X @ b, atol=1e-9)


def test_equal_blocks_give_simple_variances():
    t = blocks(5, 4)
    np.testing.assert_allclose(t.pair_variance, 0.5 * (1 - np.eye(5)), atol=1e-12)


def test_the_worst_trend_is_the_worst():
    """No other trend in the budget does more harm, and the trend itself keeps the budget."""
    t = blocks(5, 4, 2)
    a = R.trend(t, 2.0, 3.0)
    G = R.smooth_kernel(t, 3.0)
    assert a.field @ np.linalg.solve(G, a.field) == pytest.approx(4)
    assert np.abs(a.field).max() <= 2 + 1e-9
    e = t.estimator @ a.field
    i, j = (t.names.index(x) for x in a.pair)
    assert abs(e[i] - e[j]) == pytest.approx(a.details["bias"])
    L = np.linalg.cholesky(G + 1e-10 * np.eye(20))
    for _ in range(300):
        z = rng.normal(size=20)
        d = t.estimator @ (2 * L @ (z / np.linalg.norm(z)))
        assert d.max() - d.min() <= a.details["bias"] + 1e-9


def test_a_learning_opponent_finds_the_same_trend():
    t = blocks(4, 4, 1)
    exact = R.trend(t).details["bias"]
    f, harm = R.black_box(t, lambda t, y: t.estimator @ y, steps=150)
    assert 0.97 * exact < harm <= exact * (1 + 1e-6)


def test_exposure_is_the_square_root_of_the_largest_eigenvalue():
    t = blocks(5, 3, 4)
    G, M = R.smooth_kernel(t), R.bias_matrix(t)
    f = G @ np.linalg.eig(M @ G)[1].real[:, np.argmax(np.linalg.eig(M @ G)[0].real)]
    d = t.estimator @ f
    ms = np.mean([(d[i] - d[j]) ** 2 for i in range(5) for j in range(i)])
    assert np.sqrt(ms / (f @ np.linalg.solve(G, f))) == pytest.approx(R.exposure(M, G), rel=1e-5)


def test_random_blocks_have_a_known_average():
    """Averaged over random blocks, the bias matrix is the block-centring matrix, scaled."""
    v, b = 4, 3
    mean = np.mean([R.bias_matrix(blocks(v, b, s)) for s in range(4000)], 0)
    Q = np.eye(12) - blocks(v, b).block_projection
    np.testing.assert_allclose(mean, 2 / ((v - 1) * b**2) * Q, atol=0.01)


def test_systematic_layouts_fall_to_a_slope():
    t = systematic(6, 4)
    a = R.trend(t)
    assert "slope from the first to the last column" in a.words
    assert set(a.pair) == {"A", "F"}
    assert t.false_alarms(a.field) > 0.6
    assert t.false_alarms(np.zeros(24)) == pytest.approx(0.05, abs=0.006)


def test_named_trend():
    t = R.Trial.of([list("ABAB"), list("ABAB"), list("ABAB")])
    a = R.named_trend(t, 2.0)
    assert "every second of the columns" in a.words
    assert a.details["bias"] == pytest.approx(2)


def test_lost_plots():
    t = R.Trial.of([list("ABC"), list("ACB")])
    a = R.lost_plots(t, 2)
    assert np.isinf(a.harm) and "no longer" in a.words
    t = blocks(5, 4)
    one = R.lost_plots(t, 1)
    exact = max(
        np.max((t.without([i]).pair_variance / t.pair_variance.clip(1e-9))[~np.eye(5, dtype=bool)])
        for i in range(20)
    )
    assert (1 + one.harm) ** 2 == pytest.approx(exact)
    greedy = R.lost_plots(t, 2, exact_up_to=0).harm
    assert greedy <= R.lost_plots(t, 2).harm + 1e-12


def test_correlation_attack_is_real():
    t = systematic(4, 4)
    a = R.correlation(t)
    r, c = t.places.T
    S = a.details["rows"] ** abs(r[:, None] - r) * a.details["columns"] ** abs(c[:, None] - c)
    y = np.linalg.cholesky(S + 1e-9 * np.eye(16)) @ rng.normal(size=(16, 40000))
    e = t.estimator @ y
    i, j = (t.names.index(x) for x in a.pair)
    stated = np.mean(np.einsum("ij,ij->j", y, t.residual_projection @ y)) / t.df * 0.5
    assert np.sqrt(np.var(e[i] - e[j]) / stated) == pytest.approx(a.details["ratio"], rel=0.03)


def test_harden_never_makes_it_worse():
    t = blocks(5, 4, 3)
    h = R.harden(t, starts=2)
    G = R.smooth_kernel(t)
    assert R.exposure(R.bias_matrix(h), G) <= R.exposure(R.bias_matrix(t), G) + 1e-12
    assert all(sorted(row) == list("ABCDE") for row in h.grid)


def test_the_value_of_the_game():
    t = blocks(4, 4)
    g = R.play(t, rounds=120)
    G = R.smooth_kernel(t)
    assert 0 < g["lower"] <= g["upper"] * 1.0001
    assert g["upper"] < R.exposure(R.bias_matrix(R.harden(t)), G)  # mixing beats every fixed layout
    M = np.mean([R.bias_matrix(t.with_codes(c)) for c in g["layouts"]], 0)
    assert R.exposure(M, G) == pytest.approx(g["upper"], rel=1e-6)


def test_bad_layouts():
    with pytest.raises(ValueError, match="no attack is needed"):
        R.red_team(R.Trial.of([["A", "A"], ["B", "B"]]))
    with pytest.raises(ValueError, match="same length"):
        R.Trial.of([["A", "B"], ["A"]])
    with pytest.raises(ValueError, match="every row"):
        R.harden(R.Trial.of([["A", "A", "B"], ["B", "A", "B"]]))


def test_command_line(tmp_path, capsys):
    f = tmp_path / "l.csv"
    f.write_text("A,B,C,D\nB,A,D,C\nC,D,,B\n")
    assert R.Trial.read(f).shape == (3, 4) and len(R.Trial.read(f).places) == 11
    out = tmp_path / "r.html"
    assert main([str(f), "--html", str(out)]) == 0
    assert "smooth trend" in capsys.readouterr().out
    assert out.read_text(encoding="utf8").count("<svg") == 5
    example = Path(__file__).parents[1] / "examples" / "layout.csv"
    assert main([str(example)]) == 0


def test_harden_from_the_command_line(tmp_path, capsys):
    f, g = tmp_path / "l.csv", tmp_path / "better.csv"
    f.write_text("A,B,C,D\n" * 4, encoding="utf-8-sig")  # as a spreadsheet saves it
    assert R.Trial.read(f).names == ["A", "B", "C", "D"]
    assert main([str(f), "--harden", str(g)]) == 0
    assert "hardened" in capsys.readouterr().out
    old, new = R.Trial.read(f), R.Trial.read(g)
    assert all(sorted(row) == ["A", "B", "C", "D"] for row in new.grid)
    assert R.trend(new).harm < 0.6 * R.trend(old).harm


@pytest.mark.parametrize(
    "text,word",
    [
        ("A,A\nB,B\n", "cannot compare"),
        ("A,B\nA\n", "same length"),
        ("A,A,B\nB,A,B\n", "every row"),
    ],
)
def test_the_command_line_explains_problems(tmp_path, capsys, text, word):
    f = tmp_path / "l.csv"
    f.write_text(text)
    with pytest.raises(SystemExit):
        main([str(f), "--harden", str(tmp_path / "x.csv")])
    assert word in capsys.readouterr().err
