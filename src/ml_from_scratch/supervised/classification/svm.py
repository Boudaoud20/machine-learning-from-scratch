import numpy as np
import pandas as pd

from ml_from_scratch.losses.classification import hinge
from ml_from_scratch.regularization.l2 import l2_gradient, l2_penalty
from ml_from_scratch.supervised.ensemble._utils import (
    check_not_negative, check_positive_float, check_positive_int, check_seed, validate_training_data,
)


class SVMClassifier:
    """
    Linear Support Vector Machine for two classes (soft margin), trained in the primal with the hinge loss.

    The objective is J(w, b) = (lambda / 2) * ||w||^2 + (1 / n) * sum max(0, 1 - y_i * (w . x_i + b)) with y_i in {-1, +1}.
    Every update moves w and b a step against the subgradient of J, computed from the margin violators only (the
    points with y * f(x) < 1). Scale the features first, otherwise one big feature dominates the gradient.

    A non-linear kernel needs the dual problem (SMO), which is not implemented: see ``kernels/functions.py`` for the kernels.
    For more than two classes use ``OneVsRestClassifier`` or ``OneVsOneClassifier`` with ``lambda: SVMClassifier()``.
    """
    def __init__(self, learning_rate: float = 0.1, lambda_: float = 0.01, epochs: int = 30,
                 batch_size: int | None = 32, random_state: int = 29, approach: str = "python") -> None:
        """
        :param learning_rate: The step eta of the gradient descent.
        :param lambda_: Strength of the regularizer (lambda). Large = wide margin, more tolerance (can under-fit).
                        It is linked to the C of the constrained form by lambda = 1 / (n * C).
        :param epochs: Number of passes over all the training points.
        :param batch_size: Examples used for each update: ``None`` (all the rows, batch gradient descent), ``1``
                           (stochastic) or a small group like 32 (mini-batch).
        :param random_state: Seed of the shuffle of the rows done at the start of every epoch.
        :param approach: ``"python"`` (a plain loop over the rows of the batch) or ``"numpy"`` (matrix products).
        """
        self.learning_rate: float = learning_rate
        self.lambda_: float = lambda_
        self.epochs: int = epochs
        self.batch_size: int | None = batch_size
        self.random_state: int = random_state
        self.approach: str = approach
        self.weights: np.ndarray = np.array([])
        self.bias: float | None = None

    @property
    def learning_rate(self) -> float:
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, learning_rate: float) -> None:
        self._learning_rate: float = check_positive_float("learning_rate", learning_rate)

    @property
    def lambda_(self) -> float:
        return self._lambda

    @lambda_.setter
    def lambda_(self, lambda_: float) -> None:
        self._lambda: float = check_not_negative("lambda_", lambda_)

    @property
    def epochs(self) -> int:
        return self._epochs

    @epochs.setter
    def epochs(self, epochs: int) -> None:
        self._epochs: int = check_positive_int("epochs", epochs)

    @property
    def batch_size(self) -> int | None:
        return self._batch_size

    @batch_size.setter
    def batch_size(self, batch_size: int | None) -> None:
        self._batch_size: int | None = None if batch_size is None else check_positive_int("batch_size", batch_size)

    @property
    def random_state(self) -> int:
        return self._random_state

    @random_state.setter
    def random_state(self, random_state: int) -> None:
        self._random_state: int = check_seed(random_state)

    @property
    def approach(self) -> str:
        return self._approach

    @approach.setter
    def approach(self, approach: str) -> None:
        if not isinstance(approach, str):
            raise TypeError("You need to enter string value as approach.")
        if approach not in ["python", "numpy"]:
            raise ValueError('approach must be "python" or "numpy".')
        self._approach: str = approach

    def fit(self, x: pd.DataFrame, y: pd.Series) -> None:
        """
        Train the SVM with gradient descent on the hinge loss.

        :param x: Training features, with one sample per row.
        :type x: pandas.DataFrame

        :param y: The class of each row in ``x``, exactly two different labels (any type).
        :type y: pandas.Series

        :returns: none. The model is stored in ``self.weights``, ``self.bias`` and ``self.classes_`` (the smaller label
                  is the negative class). ``self.loss_history_`` holds the value of J after every epoch.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the input data is empty, the row counts or indices do not match, or missing values are found.
        :raises ValueError: If ``y`` does not contain exactly two classes.
        """
        validate_training_data(x, y)
        classes: np.ndarray = np.unique(y.to_numpy())
        if len(classes) != 2:
            raise ValueError("SVMClassifier needs exactly two classes, use OneVsRestClassifier or OneVsOneClassifier for more.")

        arr: np.ndarray = x.to_numpy(dtype=float)
        signs: np.ndarray = np.where(y.to_numpy() == classes[1], 1.0, -1.0)      # the SVM works with -1 and +1
        rows_n: int = arr.shape[0]
        batch_size: int = rows_n if self.batch_size is None else min(self.batch_size, rows_n)

        self.classes_ = classes
        self.weights = np.zeros(arr.shape[1])
        self.bias = 0.0
        self.loss_history_: list[float] = []
        rng = np.random.default_rng(self.random_state)

        for _ in range(self.epochs):
            order = rng.permutation(rows_n)                                # shuffle once per epoch
            for start in range(0, rows_n, batch_size):
                rows = order[start:start + batch_size]
                self._gradient_descent(arr[rows], signs[rows])
            self.loss_history_.append(self._objective(arr, signs))

    def _objective(self, x: np.ndarray, y: np.ndarray) -> float:
        """The value of J = (lambda / 2) ||w||^2 + mean hinge loss. It is only for the history, so it always uses numpy."""
        return l2_penalty(self.weights, self.lambda_ / 2) + hinge(y, x @ self.weights + self.bias)

    def _gradient_descent(self, x: np.ndarray, y: np.ndarray) -> None:
        """
        One update of w and b from one batch of rows.

        Only the violators (y * f(x) < 1) have a gradient: -y * x for w and -y for b. The sum is divided by the size
        of the batch, then the regularizer lambda * w is added to the part of w (b is not regularized).

        :param x: Features of the batch, shape (batch size, n features).
        :type x: np.ndarray

        :param y: Labels of the batch, only -1 and +1.
        :type y: np.ndarray

        :raises ValueError: If the model parameters are not initialized or x and y do not have the same number of rows.

        :returns: none
        :rtype: None
        """
        if self.weights.size == 0 or self.bias is None:
            raise ValueError("Model parameters have not been initialized.")

        if x.shape[0] != y.shape[0]:
            raise ValueError("x and y must contain the same number of samples.")

        batch_n: int = y.shape[0]

        if self.approach == "python":
            gradient_weights: np.ndarray = np.zeros_like(self.weights)
            gradient_bias: float = 0.0
            for row, label in zip(x, y):
                margin: float = label * (np.dot(row, self.weights) + self.bias)
                if margin < 1:                                              # a violator
                    gradient_weights -= label * row
                    gradient_bias -= label
            gradient_weights /= batch_n
            gradient_bias /= batch_n
        else:
            margins: np.ndarray = y * (x @ self.weights + self.bias)
            violators: np.ndarray = margins < 1
            gradient_weights = -(y[violators, None] * x[violators]).sum(axis=0) / batch_n
            gradient_bias = -y[violators].sum() / batch_n

        gradient_weights = gradient_weights + l2_gradient(self.weights, self.lambda_ / 2)     # lambda/2 -> gradient lambda * w

        self.weights -= self.learning_rate * gradient_weights
        self.bias -= self.learning_rate * gradient_bias

    def predict(self, x: pd.DataFrame | np.ndarray, return_score: bool = False) -> np.ndarray | float | object:
        """
        Predict the class of each row of ``x``.

        :param x: Samples to classify, shape (n_samples, n_features). A 1D array is one sample.
        :type x: pandas.DataFrame or numpy.ndarray

        :param return_score: ``True`` gives the raw decision value f(x) = w . x + b (the signed distance to the hyperplane
                             times ||w||) instead of the class. The multi-class strategies use it.
        :type return_score: bool

        :returns: The class of each row (the larger label when f(x) >= 0), or the scores.
        :rtype: numpy.ndarray

        :raises ValueError: If the model has not been fitted yet or if the input features do not match the number of weights.
        """
        if isinstance(x, pd.DataFrame):
            x = x.to_numpy(dtype=float)
        if self.weights.size == 0 or self.bias is None:
            raise ValueError("Model has not been fitted yet.")
        x = np.asarray(x, dtype=float)
        features_n: int = 1 if x.ndim == 0 else (x.shape[0] if x.ndim == 1 else x.shape[1])
        if features_n != len(self.weights):
            raise ValueError("Input features do not match the number of weights.")

        scores = x @ self.weights + self.bias
        if return_score:
            return scores
        return self.classes_[(scores >= 0).astype(int)]
