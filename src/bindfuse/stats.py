"""Correlation helpers shared by the reproduce/ scripts. Standard library only."""
from __future__ import annotations

import math


def pearson(x: list[float], y: list[float]) -> float:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return num / den if den else float("nan")


def average_ranks(values: list[float]) -> list[float]:
    """Ranks with ties averaged, as Spearman requires."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = mean_rank
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    return pearson(average_ranks(x), average_ranks(y))


def ols_beta(y: list[float], controls: list[list[float]]) -> list[float]:
    """OLS coefficients for y on an intercept plus `controls`, by Gaussian elimination.

    Returns [b0, b1, ..., bK], intercept first, so the fit can be applied to rows the
    solver never saw. Solved from the normal equations with partial pivoting; a singular
    design raises ZeroDivisionError rather than returning a minimum-norm answer.
    """
    n = len(y)
    X = [[1.0] + [c[i] for c in controls] for i in range(n)]
    k = len(X[0])
    A = [[sum(X[i][a] * X[i][b] for i in range(n)) for b in range(k)] for a in range(k)]
    B = [sum(X[i][a] * y[i] for i in range(n)) for a in range(k)]
    for i in range(k):
        p = max(range(i, k), key=lambda r: abs(A[r][i]))
        A[i], A[p] = A[p], A[i]
        B[i], B[p] = B[p], B[i]
        for r in range(i + 1, k):
            f = A[r][i] / A[i][i]
            for c in range(i, k):
                A[r][c] -= f * A[i][c]
            B[r] -= f * B[i]
    beta = [0.0] * k
    for i in reversed(range(k)):
        beta[i] = (B[i] - sum(A[i][j] * beta[j] for j in range(i + 1, k))) / A[i][i]
    return beta


def ols_apply(beta: list[float], row: list[float]) -> float:
    """Apply coefficients from `ols_beta` to one row of covariates (no intercept term)."""
    if len(beta) != len(row) + 1:
        raise ValueError(f"beta has {len(beta)} entries, row has {len(row)} covariates")
    return beta[0] + sum(b * v for b, v in zip(beta[1:], row))


def residuals(y: list[float], controls: list[list[float]]) -> list[float]:
    """OLS residuals of y on an intercept plus `controls`.

    Used for the "size-controlled" correlations: residualise both the prediction and
    the label on molecular weight, then correlate what is left.
    """
    beta = ols_beta(y, controls)
    return [y[i] - ols_apply(beta, [c[i] for c in controls]) for i in range(len(y))]


def size_controlled(pred: list[float], target: list[float], mw: list[float]) -> float:
    """Pearson r after removing the linear effect of molecular weight from both sides."""
    return pearson(residuals(pred, [mw]), residuals(target, [mw]))


def size_controlled_log(pred: list[float], target: list[float], mw: list[float]) -> float:
    """Pearson r after residualising both sides on log10(molecular weight).

    Table 4.4 controls for size on the log scale; Table 4.3 controls on raw mw.
    Both are reproduced exactly by their respective definitions, so the difference
    is real rather than a rounding artefact.
    """
    return pearson(residuals(pred, [[math.log10(v) for v in mw]]),
                   residuals(target, [[math.log10(v) for v in mw]]))
