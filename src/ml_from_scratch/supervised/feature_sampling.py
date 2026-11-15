"""How many features a tree may look at in each split (the second layer of randomness of a Random Forest)."""
import math

import numpy as np


def check_max_features(max_features) -> None:
    """
    ``None`` (all features), ``"sqrt"``, ``"log2"``, an integer (a number of features) or a float in (0, 1] (a fraction).

    :raises TypeError: If the value has another type.
    :raises ValueError: If the value is not in the accepted range.
    """
    if max_features is None:
        return
    if isinstance(max_features, str):
        if max_features not in ["sqrt", "log2"]:
            raise ValueError('max_features must be "sqrt", "log2", an integer, a float or None.')
        return
    if isinstance(max_features, bool) or not isinstance(max_features, (int, float, np.integer, np.floating)):
        raise TypeError('max_features must be "sqrt", "log2", an integer, a float or None.')
    if isinstance(max_features, (int, np.integer)):
        if max_features < 1:
            raise ValueError("max_features must be at least 1.")
    elif not 0 < max_features <= 1:
        raise ValueError("A float max_features must be in the interval (0, 1].")


def count_features(max_features, n_features: int) -> int | None:
    """
    Number of features to look at in one split.

    :returns: The number, or ``None`` when all the features are used.
    :rtype: int | None
    """
    if max_features is None:
        return None
    if max_features == "sqrt":
        return max(1, int(math.sqrt(n_features)))
    if max_features == "log2":
        return max(1, int(math.log2(n_features)))
    if isinstance(max_features, (int, np.integer)):
        return min(int(max_features), n_features)
    return max(1, int(max_features * n_features))
