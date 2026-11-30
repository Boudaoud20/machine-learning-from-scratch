"""Small helpers shared by the feature extraction methods (PCA, LDA, t-SNE, ICA and Factor Analysis)."""
import numpy as np
import pandas as pd

from ml_from_scratch.unsupervised.clustering._utils import validate_features


def check_components(n_components, maximum: int, name: str = "n_components") -> int:
    """
    Return the number of components as an integer. ``None`` means the maximum.

    :raises TypeError: If it is not an integer or None.
    :raises ValueError: If it is smaller than 1 or bigger than ``maximum``.
    """
    if n_components is None:
        return maximum
    if not isinstance(n_components, (int, np.integer)) or isinstance(n_components, bool):
        raise TypeError(f"{name} must be an integer or None.")
    if n_components < 1:
        raise ValueError(f"{name} must be bigger than zero.")
    if n_components > maximum:
        raise ValueError(f"{name} must not be bigger than {maximum} for this data.")
    return int(n_components)


def check_new_features(x: pd.DataFrame, expected: int) -> np.ndarray:
    """Check a DataFrame to transform (same checks as for the fit) and that it has the same number of columns as in the fit."""
    data: np.ndarray = validate_features(x)
    if data.shape[1] != expected:
        raise ValueError("Input features do not match the features seen during the fit.")
    return data


def to_frame(array: np.ndarray, prefix: str, index: pd.Index) -> pd.DataFrame:
    """The new features as a DataFrame (columns ``prefix1``, ``prefix2`` ...) with the index of the input rows."""
    return pd.DataFrame(array, columns=[f"{prefix}{i + 1}" for i in range(array.shape[1])], index=index)


def sign_flip(components: np.ndarray) -> np.ndarray:
    """Make the biggest value (in absolute value) of every row of ``components`` positive: the sign of a component is arbitrary, this fixes it."""
    flipped = components.copy()
    biggest = np.argmax(np.abs(flipped), axis=1)
    flipped *= np.sign(flipped[np.arange(len(flipped)), biggest])[:, None]
    return flipped
