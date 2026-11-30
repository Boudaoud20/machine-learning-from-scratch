import numpy as np
import pandas as pd

from ml_from_scratch.decomposition._utils import check_components, check_new_features, to_frame
from ml_from_scratch.supervised.ensemble._utils import check_positive_float, check_positive_int, check_seed
from ml_from_scratch.unsupervised.clustering._utils import validate_features


class FastICA:
    """
    Independent Component Analysis with the FastICA algorithm: it finds the directions where the data is the least Gaussian,
    so that the new features (the sources) are statistically independent. The classic use is the blind source separation
    (the cocktail party problem): recover the original signals from mixtures of them.

    The data is centered and whitened first (PCA with unit variance), then the rotation is found with the fixed point iteration
    ``w = E[x g(w.x)] - E[g'(w.x)] w`` with ``g = tanh``, all the components at once (symmetric decorrelation).
    The order, the sign and the scale of the sources can not be known: the sources have unit variance.
    """
    def __init__(self, n_components: int | None = None, max_iter: int = 200, tol: float = 1e-4, random_state: int = 29) -> None:
        """
        :param n_components: Number of sources to find, at most min(rows, features). ``None`` means this maximum.
        :param max_iter: Maximum number of fixed point iterations.
        :param tol: Stop when no unmixing vector changes direction by more than this.
        :param random_state: Seed of the random start.
        """
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    @property
    def n_components(self) -> int | None:
        return self._n_components

    @n_components.setter
    def n_components(self, n_components: int | None) -> None:
        if n_components is not None:
            check_components(n_components, 10 ** 9)
        self._n_components: int | None = n_components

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

    @property
    def random_state(self) -> int:
        return self._random_state

    @random_state.setter
    def random_state(self, random_state: int) -> None:
        self._random_state: int = check_seed(random_state)

    @staticmethod
    def _decorrelate(w: np.ndarray) -> np.ndarray:
        """Make the rows of w orthonormal: (w w^T)^(-1/2) w."""
        values, vectors = np.linalg.eigh(w @ w.T)
        return (vectors / np.sqrt(np.maximum(values, 1e-12))) @ vectors.T @ w

    def fit(self, x: pd.DataFrame) -> None:
        """
        Find the independent components.

        :param x: The mixed signals, one sample per row, numbers only.
        :type x: pandas.DataFrame

        :returns: none. ``self.components_`` (the unmixing matrix, shape (k, features): sources = (x - mean) @ components.T),
                  ``self.mixing_`` (shape (features, k), the pseudo inverse: x = sources @ mixing.T + mean), ``self.mean_``,
                  ``self.n_components_`` and ``self.n_iter_`` are stored.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame.
        :raises ValueError: If the data is empty, not numeric or has missing values, has fewer than 2 rows, or n_components is too big.
        """
        data: np.ndarray = validate_features(x)
        rows_n, features_n = data.shape
        if rows_n < 2:
            raise ValueError("x must have at least 2 rows.")
        kept: int = check_components(self.n_components, min(rows_n, features_n))

        self.mean_: np.ndarray = data.mean(axis=0)
        centered: np.ndarray = data - self.mean_
        values, vectors = np.linalg.eigh(centered.T @ centered / rows_n)
        order = np.argsort(values)[::-1][:kept]
        if values[order].min() <= values.max() * 1e-12:
            raise ValueError("The data has fewer independent directions than n_components.")
        whitening: np.ndarray = (vectors[:, order] / np.sqrt(values[order])).T      # (k, features), the whitened data has covariance I
        white: np.ndarray = whitening @ centered.T                                  # (k, rows)

        rng = np.random.default_rng(self.random_state)
        w: np.ndarray = self._decorrelate(rng.normal(size=(kept, kept)))
        self.n_iter_: int = self.max_iter
        for i in range(self.max_iter):
            projected = np.tanh(w @ white)
            w_new = projected @ white.T / rows_n - (1 - projected ** 2).mean(axis=1)[:, None] * w
            w_new = self._decorrelate(w_new)
            change = np.max(np.abs(np.abs(np.einsum("ij,ij->i", w_new, w)) - 1))     # 0 when the directions do not move
            w = w_new
            if change < self.tol:
                self.n_iter_ = i + 1
                break

        self.components_: np.ndarray = w @ whitening
        self.mixing_: np.ndarray = np.linalg.pinv(self.components_)
        self.n_components_: int = kept

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """
        Estimate the sources: (x - mean) @ components.T.

        :param x: Rows with the same number of columns as in ``fit``.
        :type x: pandas.DataFrame

        :returns: A DataFrame with the columns IC1, IC2 ... and the index of ``x``.
        :rtype: pandas.DataFrame

        :raises ValueError: If the model has not been fitted, or the number of columns is not the same as in ``fit``.
        """
        if not hasattr(self, "components_"):
            raise ValueError("Model has not been fitted yet.")
        data: np.ndarray = check_new_features(x, len(self.mean_))
        return to_frame((data - self.mean_) @ self.components_.T, "IC", x.index)

    def fit_transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Fit the model and return the sources of the same rows."""
        self.fit(x)
        return self.transform(x)
