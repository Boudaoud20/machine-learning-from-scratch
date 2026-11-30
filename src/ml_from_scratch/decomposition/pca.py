import numpy as np
import pandas as pd

from ml_from_scratch.decomposition._utils import check_components, check_new_features, sign_flip, to_frame
from ml_from_scratch.unsupervised.clustering._utils import validate_features


class PCA:
    """
    Principal Component Analysis: a linear transformation that projects the data on new axes (the principal components), the
    first one in the direction of the biggest variance, the second one in the biggest variance that is left and orthogonal to
    the first, and so on. Each component is a linear combination of the original features.

    The components are the eigenvectors of the covariance matrix of the centered data, and the variance along a component is its
    eigenvalue. Scale the features first (PCA follows the variance, so a feature with big numbers dominates).
    """
    def __init__(self, n_components: int | float | None = None) -> None:
        """
        :param n_components: How many components to keep. An integer (a number of components), a float between 0 and 1 (keep the smallest
                             number of components that explain MORE than this part of the variance) or ``None`` (the maximum, min(rows, features)).
        """
        self.n_components = n_components

    @property
    def n_components(self) -> int | float | None:
        return self._n_components

    @n_components.setter
    def n_components(self, n_components: int | float | None) -> None:
        if isinstance(n_components, bool):
            raise TypeError("n_components must be an integer, a float or None.")
        if n_components is not None and not isinstance(n_components, (int, float, np.integer, np.floating)):
            raise TypeError("n_components must be an integer, a float or None.")
        if isinstance(n_components, (float, np.floating)) and not 0 < n_components < 1:
            raise ValueError("A float n_components must be strictly between 0 and 1 (the part of the variance to keep).")
        if isinstance(n_components, (int, np.integer)) and n_components < 1:
            raise ValueError("n_components must be bigger than zero.")
        self._n_components: int | float | None = n_components

    def fit(self, x: pd.DataFrame) -> None:
        """
        Find the principal components.

        :param x: The data, one sample per row, numbers only.
        :type x: pandas.DataFrame

        :returns: none. ``self.components_`` (one component per row, shape (k, features)), ``self.explained_variance_`` (the variance
                  along each component), ``self.explained_variance_ratio_`` (the part of the total variance), ``self.mean_``,
                  ``self.n_components_`` and ``self.feature_names_`` are stored. The sign of a component is fixed: its biggest value is positive.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame.
        :raises ValueError: If the data is empty, not numeric or has missing values, has fewer than 2 rows, or n_components is too big.
        """
        data: np.ndarray = validate_features(x)
        rows_n, features_n = data.shape
        if rows_n < 2:
            raise ValueError("x must have at least 2 rows.")
        maximum: int = min(rows_n, features_n)

        self.mean_: np.ndarray = data.mean(axis=0)
        centered: np.ndarray = data - self.mean_
        covariance: np.ndarray = centered.T @ centered / (rows_n - 1)
        values, vectors = np.linalg.eigh(covariance)                        # eigh: for symmetric matrices, the values go up
        order = np.argsort(values)[::-1]
        values, vectors = np.maximum(values[order], 0.0), vectors[:, order]  # maximum: rounding can give -1e-17

        total: float = float(values.sum())
        ratios: np.ndarray = values / total if total > 0 else np.zeros_like(values)
        if isinstance(self.n_components, (float, np.floating)):
            kept: int = min(int(np.searchsorted(np.cumsum(ratios), self.n_components, side="right")) + 1, maximum)
        else:
            kept = check_components(self.n_components, maximum)

        self.n_components_: int = kept
        self.components_: np.ndarray = sign_flip(vectors[:, :kept].T)
        self.explained_variance_: np.ndarray = values[:kept]
        self.explained_variance_ratio_: np.ndarray = ratios[:kept]
        self.total_variance_: float = total
        self.feature_names_: list = list(x.columns)

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """
        Project the rows on the principal components: (x - mean) @ components.T.

        :param x: Rows with the same number of columns as in ``fit``.
        :type x: pandas.DataFrame

        :returns: A DataFrame with the columns PC1, PC2 ... and the index of ``x``.
        :rtype: pandas.DataFrame

        :raises TypeError: If ``x`` is not a DataFrame.
        :raises ValueError: If the model has not been fitted, or the number of columns is not the same as in ``fit``.
        """
        if not hasattr(self, "components_"):
            raise ValueError("Model has not been fitted yet.")
        data: np.ndarray = check_new_features(x, len(self.mean_))
        return to_frame((data - self.mean_) @ self.components_.T, "PC", x.index)

    def fit_transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Fit the model and project the same rows."""
        self.fit(x)
        return self.transform(x)

    def inverse_transform(self, z: pd.DataFrame) -> pd.DataFrame:
        """
        Go back to the original space: z @ components + mean. The information of the removed components is lost,
        so the result is only an approximation of the original rows (the reconstruction).

        :param z: Rows in the space of the components, with ``n_components_`` columns.
        :type z: pandas.DataFrame

        :returns: A DataFrame with the original column names.
        :rtype: pandas.DataFrame

        :raises ValueError: If the model has not been fitted, or z does not have ``n_components_`` columns.
        """
        if not hasattr(self, "components_"):
            raise ValueError("Model has not been fitted yet.")
        data: np.ndarray = check_new_features(z, self.n_components_)
        return pd.DataFrame(data @ self.components_ + self.mean_, columns=self.feature_names_, index=z.index)
