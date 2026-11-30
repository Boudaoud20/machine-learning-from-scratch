import numpy as np
import pandas as pd

from ml_from_scratch.feature_selection._base import FeatureSelector
from ml_from_scratch.feature_selection.importance import coefficient_importance
from ml_from_scratch.supervised.ensemble._utils import check_factory


class SelectFromModel(FeatureSelector):
    """
    Embedded method: train a model on all the features, ask it how important every feature is, and keep the important ones.
    With ``LassoRegression`` the importance is the weight, and the useless features have a weight of exactly 0.
    With a tree or an ensemble use ``permutation_importance`` as ``importance_getter``.
    """
    needs_target: bool = True

    def __init__(self, make_model, threshold: float | str = 1e-8, importance_getter=coefficient_importance) -> None:
        """
        :param make_model: A function without arguments that returns a NEW model, for example ``lambda: LassoRegression(0.1)``.
        :param threshold: Keep the features with an importance of at least this number. ``"mean"`` or ``"median"`` use the mean or
                          the median of the importances. The default (1e-8) keeps the non-zero weights.
        :param importance_getter: A function ``importance_getter(model, x, y)`` that returns one importance per column.
                          The default is the absolute weight of a linear model.
        """
        self.make_model = make_model
        self.threshold = threshold
        self.importance_getter = importance_getter

    @property
    def make_model(self):
        return self._make_model

    @make_model.setter
    def make_model(self, make_model) -> None:
        check_factory("make_model", make_model)
        self._make_model = make_model

    @property
    def threshold(self) -> float | str:
        return self._threshold

    @threshold.setter
    def threshold(self, threshold: float | str) -> None:
        if isinstance(threshold, str):
            if threshold not in ("mean", "median"):
                raise ValueError('threshold must be a number, "mean" or "median".')
        elif not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
            raise TypeError('threshold must be a number, "mean" or "median".')
        elif threshold < 0:
            raise ValueError("threshold must not be negative.")
        self._threshold: float | str = threshold

    @property
    def importance_getter(self):
        return self._importance_getter

    @importance_getter.setter
    def importance_getter(self, importance_getter) -> None:
        if not callable(importance_getter):
            raise TypeError("importance_getter must be a function importance_getter(model, x, y).")
        self._importance_getter = importance_getter

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> None:
        """
        Train the model, get the importances and choose the columns.

        :param x: The features.
        :type x: pandas.DataFrame

        :param y: The target of each row.
        :type y: pandas.Series

        :returns: none. ``self.model_`` (the trained model), ``scores_`` (the importances), ``self.threshold_`` (the number used),
                  ``support_`` and ``selected_features_`` are stored.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the data is empty, the row counts or indices do not match, there are missing values,
                            the getter does not return one importance per column, or no feature is above the threshold.
        """
        self._check(x, y)
        model = self.make_model()
        model.fit(x, y)
        importances: np.ndarray = np.asarray(self.importance_getter(model, x, y), dtype=float)
        if importances.shape != (x.shape[1],):
            raise ValueError("importance_getter must return one importance per column.")
        if self.threshold == "mean":
            limit: float = float(importances.mean())
        elif self.threshold == "median":
            limit = float(np.median(importances))
        else:
            limit = float(self.threshold)
        support: np.ndarray = importances >= limit
        if not support.any():
            raise ValueError("No feature has an importance of at least the threshold.")
        self.model_ = model
        self.threshold_: float = limit
        self._store(x, support, importances)
