"""Small helpers shared by the clustering algorithms (checks of the parameters and of the data)."""
import numpy as np
import pandas as pd

from ml_from_scratch.distances.functions import METRICS


def validate_features(x: pd.DataFrame) -> np.ndarray:
    """
    Check the data the same way for every clustering algorithm and return it as a 2D float array.

    :raises TypeError: If ``x`` is not a DataFrame.
    :raises ValueError: If the data is empty, not numeric, or has missing or infinite values.
    """
    if not isinstance(x, pd.DataFrame):
        raise TypeError("x must be a pandas DataFrame.")

    if x.empty:
        raise ValueError("x must not be empty.")

    try:
        array: np.ndarray = x.to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise ValueError("x must contain only numbers, encode the text columns first.") from None

    if np.isnan(array).any():
        raise ValueError("x must not contain missing values.")

    if np.isinf(array).any():
        raise ValueError("x must not contain infinite values.")

    return array


def check_metric(metric: str) -> str:
    """Return ``metric`` if it is one of the distances of the library, otherwise raise an error."""
    if not isinstance(metric, str):
        raise TypeError("metric must be a string.")
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}.")
    return metric


def check_order(p: float) -> float:
    """Return ``p`` (the order of the Minkowski distance) if it is a number of at least 1, otherwise raise an error."""
    if not isinstance(p, (int, float)) or isinstance(p, bool):
        raise TypeError("p must be a number.")
    if p < 1:
        raise ValueError("p must be at least 1.")
    return p


def check_eps(name: str, value: float) -> float:
    """Return ``value`` (a distance) if it is a number bigger than zero, otherwise raise an error. ``np.inf`` is allowed."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a number.")
    if not value > 0:
        raise ValueError(f"{name} must be bigger than zero.")
    return value
