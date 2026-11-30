import numpy as np
import pandas as pd

from ml_from_scratch.supervised.ensemble._utils import check_positive_int, check_seed


def coefficient_importance(model, x: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """The importance of a feature for a linear model: the absolute value of its weight (the features must have the same scale)."""
    if not hasattr(model, "weights") or len(model.weights) == 0:
        raise ValueError("The model has no fitted weights, give an importance_getter for this kind of model.")
    return np.abs(np.asarray(model.weights, dtype=float))


def permutation_importance(model, x: pd.DataFrame, y: pd.Series, scoring, greater_is_better: bool = True,
                           n_repeats: int = 5, random_state: int = 29) -> np.ndarray:
    """
    The importance of a feature for ANY fitted model: shuffle the values of the column (this breaks its link with the target,
    the other columns are not touched) and see how much the score gets worse. A feature the model does not use changes nothing.

    :param model: A fitted model with ``predict(x)``.
    :param x: The rows to score (the training rows or better, other rows).
    :type x: pandas.DataFrame

    :param y: The true targets of ``x``.
    :type y: pandas.Series

    :param scoring: A function ``scoring(y_true, y_pred)``, for example ``accuracy`` or ``mse``.
    :param greater_is_better: ``True`` if a bigger score is better (accuracy), ``False`` if a smaller one is better (mse).
    :param n_repeats: How many times every column is shuffled, the result is the mean.
    :param random_state: Seed of the shuffles.

    :returns: The mean loss of score of every column (it can be a little negative for a useless column, by chance).
    :rtype: numpy.ndarray

    :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
    :raises ValueError: If the data does not match.
    """
    if not isinstance(x, pd.DataFrame):
        raise TypeError("x must be a pandas DataFrame.")
    if not isinstance(y, pd.Series):
        raise TypeError("y must be a pandas Series.")
    if len(x) != len(y):
        raise ValueError("x and y must contain the same number of samples (rows).")
    if not callable(scoring):
        raise TypeError("scoring must be a function scoring(y_true, y_pred).")
    n_repeats = check_positive_int("n_repeats", n_repeats)
    rng = np.random.default_rng(check_seed(random_state))

    sign: float = 1.0 if greater_is_better else -1.0                    # so that "bigger is better" always
    baseline: float = sign * scoring(y.to_numpy(), np.asarray(model.predict(x)))
    losses: np.ndarray = np.zeros(x.shape[1])
    for j, column in enumerate(x.columns):
        for _ in range(n_repeats):
            shuffled: pd.DataFrame = x.copy()
            shuffled[column] = rng.permutation(x[column].to_numpy())
            losses[j] += baseline - sign * scoring(y.to_numpy(), np.asarray(model.predict(shuffled)))
    return losses / n_repeats
