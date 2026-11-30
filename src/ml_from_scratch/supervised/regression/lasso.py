import numpy as np
import pandas as pd

from ml_from_scratch.regularization.l1 import l1_penalty
from ml_from_scratch.supervised.ensemble._utils import (
    check_not_negative, check_positive_float, check_positive_int, validate_training_data,
)


class LassoRegression:
    """
    Linear regression with the L1 penalty (Lasso): it minimizes ``1 / (2 n) * ||y - x w - b||^2 + lambda_ * sum(|w|)``.

    The L1 penalty pushes the weights of the useless features to EXACTLY zero, so the model does feature selection while it learns
    (the embedded method). The solver is the coordinate descent: one weight at a time is set to its best value with the soft threshold
    (the L1 term is not differentiable at 0, so the plain gradient descent of ``LinearRegression`` can not give exact zeros).

    The features should be on the same scale (use ``StandardScaler``), because the penalty is the same for all the weights.
    """
    def __init__(self, lambda_: float = 0.1, max_iter: int = 1000, tol: float = 1e-6) -> None:
        """
        :param lambda_: Strength of the penalty, 0 or bigger. 0 is the ordinary least squares. The bigger it is, the more weights are zero.
        :param max_iter: Maximum number of passes over all the features.
        :param tol: Stop when the biggest change of a weight in one pass is smaller than this.
        """
        self.lambda_ = lambda_
        self.max_iter = max_iter
        self.tol = tol
        self.weights: np.ndarray = np.array([])
        self.bias: float | None = None

    @property
    def lambda_(self) -> float:
        return self._lambda_

    @lambda_.setter
    def lambda_(self, lambda_: float) -> None:
        self._lambda_: float = check_not_negative("lambda_", lambda_)

    @property
    def max_iter(self) -> int:
        return self._max_iter

    @max_iter.setter
    def max_iter(self, max_iter: int) -> None:
        self._max_iter: int = check_positive_int("max_iter", max_iter)

    @property
    def tol(self) -> float:
        return self._tol

    @tol.setter
    def tol(self, tol: float) -> None:
        self._tol: float = check_positive_float("tol", tol)

    @staticmethod
    def soft_threshold(value: float, limit: float) -> float:
        """Move ``value`` towards 0 by ``limit`` and stop at 0: sign(value) * max(|value| - limit, 0)."""
        return float(np.sign(value) * max(abs(value) - limit, 0.0)) + 0.0         # + 0.0: no "negative zero"

    def fit(self, x: pd.DataFrame, y: pd.Series) -> None:
        """
        Train the model with the coordinate descent.

        :param x: Training features, one sample per row.
        :type x: pandas.DataFrame

        :param y: The target value of each row in ``x``.
        :type y: pandas.Series

        :returns: none. ``self.weights``, ``self.bias``, ``self.n_iter_`` (passes done) and ``self.loss_history_``
                  (the value of the objective after every pass) are stored.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the input data is empty, the row counts or indices do not match, or missing values are found.
        """
        validate_training_data(x, y)
        data: np.ndarray = x.to_numpy(dtype=float)
        target: np.ndarray = y.to_numpy(dtype=float)
        rows_n, features_n = data.shape

        data_mean: np.ndarray = data.mean(axis=0)
        target_mean: float = float(target.mean())
        centered: np.ndarray = data - data_mean                                  # centered data: the bias is found at the end
        residual: np.ndarray = target - target_mean
        curvature: np.ndarray = np.sum(centered ** 2, axis=0) / rows_n           # (1/n) x_j . x_j of every feature
        weights: np.ndarray = np.zeros(features_n)

        self.loss_history_: list = []
        self.n_iter_: int = self.max_iter
        for i in range(self.max_iter):
            biggest_change: float = 0.0
            for j in range(features_n):
                if curvature[j] == 0:                                             # a constant feature: nothing to learn
                    continue
                old: float = weights[j]
                rho: float = centered[:, j] @ residual / rows_n + curvature[j] * old       # the fit of feature j without its own term
                weights[j] = self.soft_threshold(rho, self.lambda_) / curvature[j]
                if weights[j] != old:
                    residual -= (weights[j] - old) * centered[:, j]
                    biggest_change = max(biggest_change, abs(weights[j] - old))
            self.loss_history_.append(float(residual @ residual / (2 * rows_n) + l1_penalty(weights, self.lambda_)))
            if biggest_change < self.tol:
                self.n_iter_ = i + 1
                break

        self.weights = weights
        self.bias = target_mean - float(data_mean @ weights)

    def predict(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Predict the target values: x @ weights + bias.

        :param x: Rows with the same number of features as in ``fit``.
        :type x: pandas.DataFrame or numpy.ndarray

        :returns: The predicted values, one per row.
        :rtype: numpy.ndarray

        :raises ValueError: If the model has not been fitted yet or the input features do not match the number of weights.
        """
        if isinstance(x, pd.DataFrame):
            x = x.to_numpy(dtype=float)
        if self.weights.size == 0 or self.bias is None:
            raise ValueError("Model has not been fitted yet.")
        features_n: int = 1 if x.ndim == 1 else x.shape[1]
        if features_n != len(self.weights):
            raise ValueError("Input features do not match the number of weights.")
        return x @ self.weights + self.bias
