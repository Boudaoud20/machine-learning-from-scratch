"""Small helpers shared by all the ensembles (checks and the majority vote)."""
import inspect

import numpy as np
import pandas as pd


def validate_training_data(x: pd.DataFrame, y: pd.Series) -> None:
    """
    Check the training data the same way every model of the library does.

    :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
    :raises ValueError: If the data is empty, the row counts or indexes do not match, or missing values are found.
    """
    if not isinstance(x, pd.DataFrame):
        raise TypeError("x must be a pandas DataFrame.")

    if not isinstance(y, pd.Series):
        raise TypeError("y must be a pandas Series.")

    if x.empty:
        raise ValueError("x must not be empty.")

    if len(x) != len(y):
        raise ValueError("x and y must contain the same number of samples (rows).")

    if not x.index.equals(y.index):
        raise ValueError("X and y must have matching indixes.")

    if y.isna().any():
        raise ValueError("y must not contain missing values.")

    if x.isna().any().any():
        raise ValueError("x must not contain missing values.")


def check_positive_int(name: str, value: int) -> int:
    """Return ``value`` if it is an integer bigger than zero, otherwise raise an error."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be bigger than zero.")
    return value


def check_seed(value: int) -> int:
    """Return ``value`` if it is a non-negative integer, otherwise raise an error."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("random_state must be an integer.")
    if value < 0:
        raise ValueError("Seed must be a non-negative integer.")
    return value


def check_approach(approach: str) -> str:
    """The way an ensemble trains its models: a plain loop, Python threads, or an OpenMP loop in C."""
    if not isinstance(approach, str):
        raise TypeError("You need to enter string value as approach.")
    if approach not in ["python", "threads", "c"]:
        raise ValueError('approach must be "python", "threads" or "c".')
    return approach


def check_factory(name: str, factory) -> None:
    """Models are given as a function without arguments that returns a NEW model each time it is called."""
    if not callable(factory):
        raise TypeError(f"{name} must be a function without arguments that returns a new model, "
                        "for example: lambda: LinearRegression().")


def give_seed(model, seed: int) -> None:
    """Give a seed to the model if it has a ``random_state`` (so that every model of the ensemble is different)."""
    if hasattr(model, "random_state"):
        model.random_state = seed


def accepts_sample_weight(model) -> bool:
    """Does ``model.fit`` have a ``sample_weight`` argument?"""
    return "sample_weight" in inspect.signature(model.fit).parameters


def majority_vote(predictions: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """
    Vote of the models for every sample.

    :param predictions: Predicted labels, one row per model and one column per sample.
    :type predictions: numpy.ndarray

    :param weights: Importance of each model (one weight per row). Every model counts the same by default.
    :type weights: numpy.ndarray or None

    :returns: The label with the most votes for each sample. On a tie the smallest label wins.
    :rtype: numpy.ndarray
    """
    if weights is None:
        weights = np.ones(predictions.shape[0])
    classes = np.unique(predictions)
    votes = np.stack([((predictions == label) * weights[:, None]).sum(axis=0) for label in classes])   # one row per class
    return classes[votes.argmax(axis=0)]


def check_positive_float(name: str, value: float) -> float:
    """Return ``value`` if it is a number bigger than zero, otherwise raise an error."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a number.")
    if value <= 0:
        raise ValueError(f"{name} must be bigger than zero.")
    return value


def check_not_negative(name: str, value: float) -> float:
    """Return ``value`` if it is a number that is not negative, otherwise raise an error."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a number.")
    if value < 0:
        raise ValueError(f"{name} must not be negative.")
    return value


def check_fraction(name: str, value: float) -> float:
    """Return ``value`` if it is in the interval (0, 1], otherwise raise an error."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a number.")
    if not 0 < value <= 1:
        raise ValueError(f"{name} must be in the interval (0, 1].")
    return value
