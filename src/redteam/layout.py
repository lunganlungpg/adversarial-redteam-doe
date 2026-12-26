"""A layout and the analysis that will be used for it."""

import csv
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Trial:
    """Treatment names in field order ('' = no plot) and the blocks of the analysis.

    `blocks`: 'rows', 'columns', 'both' or 'none'. The treatments are estimated by least squares.
    """

    grid: tuple[tuple[str, ...], ...]
    blocks: str = "rows"

    @staticmethod
    def of(grid, blocks: str = "rows") -> "Trial":
        if blocks not in ("rows", "columns", "both", "none"):
            raise ValueError("blocks must be 'rows', 'columns', 'both' or 'none'")
        g = tuple(tuple(str(x).strip() for x in row) for row in grid)
        if len({len(r) for r in g}) != 1:
            raise ValueError("all rows of the layout need the same length")
        return Trial(g, blocks)

    @staticmethod
    def read(path, blocks: str = "rows") -> "Trial":
        """A CSV file that looks like the field: one line per row, one cell per plot.

        Spreadsheets put an invisible mark (BOM) at the start of the file; it is ignored.
        """
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            return Trial.of([row for row in csv.reader(f) if any(c.strip() for c in row)], blocks)

    def write(self, path) -> None:
        with Path(path).open("w", encoding="utf8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(self.grid)

    @cached_property
    def shape(self) -> tuple[int, int]:
        return len(self.grid), len(self.grid[0])

    @cached_property
    def places(self) -> np.ndarray:
        """Row and column of every plot that exists."""
        return np.array([(r, c) for r, row in enumerate(self.grid) for c, t in enumerate(row) if t])

    @cached_property
    def names(self) -> list[str]:
        return sorted({t for row in self.grid for t in row if t})

    @cached_property
    def codes(self) -> np.ndarray:
        index = {t: i for i, t in enumerate(self.names)}
        return np.array([index[t] for row in self.grid for t in row if t])

    def with_codes(self, codes) -> "Trial":
        g = [list(r) for r in self.grid]
        for (r, c), t in zip(self.places, codes):
            g[r][c] = self.names[t]
        return Trial.of(g, self.blocks)

    def without(self, plots) -> "Trial":
        g = [list(r) for r in self.grid]
        for i in plots:
            r, c = self.places[i]
            g[r][c] = ""
        return Trial.of(g, self.blocks)

    @cached_property
    def block_projection(self) -> np.ndarray:
        """Projection onto what the analysis removes: the mean and the blocks."""
        n = len(self.places)
        Z = [np.ones((n, 1))]
        if self.blocks in ("rows", "both"):
            Z.append((self.places[:, [0]] == np.arange(self.shape[0])).astype(float))
        if self.blocks in ("columns", "both"):
            Z.append((self.places[:, [1]] == np.arange(self.shape[1])).astype(float))
        U, s, _ = np.linalg.svd(np.hstack(Z), full_matrices=False)
        U = U[:, s > 1e-9]
        return U @ U.T

    @cached_property
    def estimator(self) -> np.ndarray:
        """Matrix A: A y are the treatment effects, centred. NaN if they cannot be estimated."""
        v, n = len(self.names), len(self.places)
        X = (self.codes[:, None] == np.arange(v)).astype(float)
        QX = X - self.block_projection @ X
        C = X.T @ QX
        w = np.linalg.eigvalsh(C)
        if v < 2 or w[1] < 1e-8:
            return np.full((v, n), np.nan)
        J = np.full((v, v), 1 / v)
        return (np.linalg.inv(C + J) - J) @ QX.T

    @property
    def connected(self) -> bool:
        return not np.isnan(self.estimator).any()

    @cached_property
    def residual_projection(self) -> np.ndarray:
        n = len(self.places)
        X = (self.codes[:, None] == np.arange(len(self.names))).astype(float)
        P = self.block_projection
        return np.eye(n) - P - (X - P @ X) @ self.estimator

    @cached_property
    def df(self) -> int:
        return int(round(np.trace(self.residual_projection)))

    @cached_property
    def pair_variance(self) -> np.ndarray:
        """Variance of each treatment difference for independent errors with variance 1."""
        V = self.estimator @ self.estimator.T
        d = np.diag(V)
        return d[:, None] + d[None] - 2 * V

    def false_alarms(self, field, draws: int = 20000, alpha: float = 0.05, rng=0) -> float:
        """How often the F test finds treatment effects, if there are none but this trend.

        Independent normal errors with standard deviation 1 are added.
        """
        v = len(self.names)
        if self.df < 1:
            return float("nan")
        rng = np.random.default_rng(rng)
        y = np.asarray(field, float) + rng.normal(size=(draws, len(self.places)))
        X = (self.codes[:, None] == np.arange(v)).astype(float)
        total = np.einsum("ij,ij->i", y @ self.estimator.T, y @ (X - self.block_projection @ X))
        rest = np.einsum("ij,ij->i", y @ self.residual_projection, y)
        F = (total / (v - 1)) / (rest / self.df)
        return float(np.mean(F > stats.f.isf(alpha, v - 1, self.df)))


def worst_pair(m: np.ndarray) -> tuple[int, int]:
    i, j = np.unravel_index(np.argmax(m), m.shape)
    return int(i), int(j)
