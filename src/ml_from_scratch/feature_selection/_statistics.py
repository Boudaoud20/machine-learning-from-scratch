"""The statistics the filter methods are built on: Pearson correlation and the chi-square test."""
import math

import numpy as np
import pandas as pd


def pearson_correlation(feature: np.ndarray, target: np.ndarray) -> float:
    """
    Pearson correlation of two columns: covariance / (std of the feature * std of the target), a number between -1 and 1.
    It only sees LINEAR relations. A constant column has no correlation (0 is returned).
    """
    a: np.ndarray = np.asarray(feature, dtype=float) - np.mean(feature)
    b: np.ndarray = np.asarray(target, dtype=float) - np.mean(target)
    denominator: float = float(np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)))
    return 0.0 if denominator == 0 else float(np.sum(a * b) / denominator)


def chi_square_statistic(feature: pd.Series, target: pd.Series) -> tuple[float, int]:
    """
    Chi-square statistic of the independence of two categorical columns.

    The observed counts ``O`` are the contingency table of the two columns, the expected counts are the ones for independent
    columns ``E = row total * column total / n``, and the statistic is ``sum((O - E)^2 / E)``. The bigger it is, the more
    the feature and the target depend on each other.

    :returns: The statistic and the degrees of freedom ``(rows - 1) * (columns - 1)`` of the table.
    :rtype: tuple[float, int]
    """
    observed: np.ndarray = pd.crosstab(feature, target).to_numpy(dtype=float)
    expected: np.ndarray = observed.sum(axis=1, keepdims=True) * observed.sum(axis=0, keepdims=True) / observed.sum()
    statistic: float = float(np.sum((observed - expected) ** 2 / expected))
    return statistic, (observed.shape[0] - 1) * (observed.shape[1] - 1)


def chi_square_p_value(statistic: float, dof: int) -> float:
    """
    The p-value of a chi-square statistic: the chance to see a statistic at least this big if the columns were independent.
    It is the regularized upper incomplete gamma function Q(dof / 2, statistic / 2), found with its series or its continued fraction.
    """
    if dof <= 0:
        return 1.0                                      # a column with one value only: nothing can depend
    a: float = dof / 2.0
    x: float = statistic / 2.0
    if x <= 0:
        return 1.0
    log_front: float = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1:                                       # the series converges fast here: Q = 1 - P
        term = total = 1.0 / a
        n = a
        for _ in range(500):
            n += 1
            term *= x / n
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        return float(max(0.0, 1.0 - total * math.exp(log_front)))
    tiny = 1e-300                                       # the continued fraction (modified Lentz), fast for the big x
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return float(min(1.0, math.exp(log_front) * h))
