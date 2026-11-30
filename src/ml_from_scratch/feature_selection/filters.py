import numpy as np
import pandas as pd

from ml_from_scratch.feature_selection._base import FeatureSelector, check_count
from ml_from_scratch.feature_selection._statistics import chi_square_p_value, chi_square_statistic, pearson_correlation
from ml_from_scratch.supervised.ensemble._utils import check_not_negative


class VarianceThreshold(FeatureSelector):
    """
    Filter method that looks at the features alone: drop the features that almost do not change (a feature that is the same
    for all the rows can not help to tell the rows apart). The variance depends on the scale, so scale the features first
    or choose the threshold with the units in mind.
    """
    def __init__(self, threshold: float = 0.0) -> None:
        """
        :param threshold: Keep the features with a variance STRICTLY bigger than this. 0 drops only the constant features.
        """
        self.threshold = threshold

    @property
    def threshold(self) -> float:
        return self._threshold

    @threshold.setter
    def threshold(self, threshold: float) -> None:
        self._threshold: float = check_not_negative("threshold", threshold)

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> None:
        """
        Compute the variance of every column and keep the ones above the threshold.

        :param x: The features, numbers only.
        :type x: pandas.DataFrame

        :param y: Not used (it is here so that all the selectors have the same ``fit``).

        :returns: none. ``self.variances_`` (the population variance, ``scores_`` has the same values), ``support_`` and
                  ``selected_features_`` are stored.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame.
        :raises ValueError: If ``x`` is empty, has missing values, or no feature is above the threshold.
        """
        self._check(x, y)
        variances: np.ndarray = x.to_numpy(dtype=float).var(axis=0)
        support: np.ndarray = variances > self.threshold
        if not support.any():
            raise ValueError("No feature has a variance bigger than the threshold.")
        self.variances_: np.ndarray = variances
        self._store(x, support, variances)


class CorrelationSelector(FeatureSelector):
    """
    Filter method that looks at the correlation of every feature with the target: the score of a feature is the absolute value
    of its Pearson correlation with ``y`` (the sign does not matter: a strong negative relation is as useful as a positive one).
    Keep the best ``k`` features, or all the features with a score of at least ``threshold``.

    It only sees LINEAR relations with the target, and it looks at every feature alone, so two copies of the same good feature are both kept.
    """
    needs_target: bool = True

    def __init__(self, k: int | None = None, threshold: float | None = None) -> None:
        """
        :param k: Number of features to keep. If it is given, ``threshold`` must be ``None``.
        :param threshold: Minimum absolute correlation, between 0 and 1. If it is given, ``k`` must be ``None``.
                          When both are ``None`` the threshold is 0.3.
        """
        if k is not None and threshold is not None:
            raise ValueError("Give k or threshold, not both.")
        if k is None and threshold is None:
            threshold = 0.3
        self.k = k
        self.threshold = threshold

    @property
    def k(self) -> int | None:
        return self._k

    @k.setter
    def k(self, k: int | None) -> None:
        self._k: int | None = check_count("k", k)

    @property
    def threshold(self) -> float | None:
        return self._threshold

    @threshold.setter
    def threshold(self, threshold: float | None) -> None:
        if threshold is not None:
            check_not_negative("threshold", threshold)
            if threshold > 1:
                raise ValueError("threshold must not be bigger than 1.")
        self._threshold: float | None = threshold

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> None:
        """
        Compute the correlation of every column with the target and choose the columns.

        :param x: The features, numbers only.
        :type x: pandas.DataFrame

        :param y: The numeric target of each row (a class coded as numbers works for two classes).
        :type y: pandas.Series

        :returns: none. ``self.correlations_`` (with the sign), ``scores_`` (the absolute values), ``support_`` and ``selected_features_`` are stored.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the data is empty, the row counts or indices do not match, there are missing values,
                            ``k`` is bigger than the number of columns, or no feature passes the threshold.
        """
        self._check(x, y)
        target: np.ndarray = y.to_numpy(dtype=float)
        correlations: np.ndarray = np.array([pearson_correlation(x[column].to_numpy(dtype=float), target) for column in x.columns])
        scores: np.ndarray = np.abs(correlations)
        if self.k is not None:
            if self.k > x.shape[1]:
                raise ValueError("k must not be bigger than the number of columns.")
            support = np.zeros(len(scores), dtype=bool)
            support[np.argsort(-scores, kind="stable")[:self.k]] = True        # stable: on a tie the first column wins
        else:
            support = scores >= self.threshold
            if not support.any():
                raise ValueError("No feature has a correlation with the target of at least the threshold.")
        self.correlations_: np.ndarray = correlations
        self._store(x, support, scores)


class Chi2Selector(FeatureSelector):
    """
    Filter method for CATEGORICAL features and a categorical target: the chi-square test of independence between every feature
    and the target. A big statistic (a small p-value) means that the feature and the target are not independent, so the feature is useful.
    Keep the best ``k`` features, or all the features with a p-value smaller than ``alpha``.

    The columns can have any type (text, integers used as codes ...): every different value is a category. Do not use it with
    continuous numbers (every number would be its own category), cut them in bins first.
    """
    needs_target: bool = True

    def __init__(self, k: int | None = None, alpha: float | None = None) -> None:
        """
        :param k: Number of features to keep, the ones with the biggest statistic. If it is given, ``alpha`` must be ``None``.
        :param alpha: Keep the features with a p-value smaller than this, between 0 and 1. If it is given, ``k`` must be ``None``.
                      When both are ``None`` alpha is 0.05.
        """
        if k is not None and alpha is not None:
            raise ValueError("Give k or alpha, not both.")
        if k is None and alpha is None:
            alpha = 0.05
        self.k = k
        self.alpha = alpha

    @property
    def k(self) -> int | None:
        return self._k

    @k.setter
    def k(self, k: int | None) -> None:
        self._k: int | None = check_count("k", k)

    @property
    def alpha(self) -> float | None:
        return self._alpha

    @alpha.setter
    def alpha(self, alpha: float | None) -> None:
        if alpha is not None:
            check_not_negative("alpha", alpha)
            if alpha > 1:
                raise ValueError("alpha must not be bigger than 1.")
        self._alpha: float | None = alpha

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> None:
        """
        Run the chi-square test of every column against the target and choose the columns.

        :param x: The categorical features.
        :type x: pandas.DataFrame

        :param y: The class of each row.
        :type y: pandas.Series

        :returns: none. ``self.statistics_``, ``self.p_values_``, ``self.dof_``, ``scores_`` (the statistics), ``support_``
                  and ``selected_features_`` are stored.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the data is empty, the row counts or indices do not match, there are missing values,
                            ``k`` is bigger than the number of columns, or no feature passes the test.
        """
        self._check(x, y)
        results: list = [chi_square_statistic(x[column], y) for column in x.columns]
        statistics: np.ndarray = np.array([statistic for statistic, _ in results])
        dof: np.ndarray = np.array([d for _, d in results])
        p_values: np.ndarray = np.array([chi_square_p_value(s, d) for s, d in results])
        if self.k is not None:
            if self.k > x.shape[1]:
                raise ValueError("k must not be bigger than the number of columns.")
            support = np.zeros(len(statistics), dtype=bool)
            support[np.argsort(-statistics, kind="stable")[:self.k]] = True
        else:
            support = p_values < self.alpha
            if not support.any():
                raise ValueError("No feature has a p-value smaller than alpha.")
        self.statistics_: np.ndarray = statistics
        self.p_values_: np.ndarray = p_values
        self.dof_: np.ndarray = dof
        self._store(x, support, statistics)
