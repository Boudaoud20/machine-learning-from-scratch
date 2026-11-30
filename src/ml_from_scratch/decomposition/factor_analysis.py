import numpy as np
import pandas as pd

from ml_from_scratch.decomposition._utils import check_components, check_new_features, sign_flip, to_frame
from ml_from_scratch.supervised.ensemble._utils import check_positive_float, check_positive_int
from ml_from_scratch.unsupervised.clustering._utils import validate_features


class FactorAnalysis:
    """
    Factor Analysis: every feature is a linear combination of a few hidden (latent) factors plus its own noise,
    ``x = mean + W z + noise`` with ``z ~ N(0, I)`` and a different noise variance ``psi`` for every feature.

    The difference with PCA: PCA explains the total variance, Factor Analysis only the variance the features SHARE
    (the covariance between them), and the variance that is specific of one feature goes to ``noise_variance_``.
    The loadings ``W`` and the noise are found by maximum likelihood, with the iterations of the SVD based algorithm.
    """
    def __init__(self, n_components: int | None = None, max_iter: int = 1000, tol: float = 1e-2) -> None:
        """
        :param n_components: Number of factors, at most the number of features. ``None`` means this maximum.
        :param max_iter: Maximum number of iterations.
        :param tol: Stop when the log likelihood improves by less than this.
        """
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol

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

    def fit(self, x: pd.DataFrame) -> None:
        """
        Find the loadings and the noise variances.

        :param x: The data, one sample per row, numbers only.
        :type x: pandas.DataFrame

        :returns: none. ``self.components_`` (the loadings, shape (k, features), the sign is fixed: the biggest value of a factor is positive),
                  ``self.noise_variance_`` (one value per feature), ``self.mean_``, ``self.loglike_`` (the log likelihood of every
                  iteration), ``self.n_components_`` and ``self.n_iter_`` are stored.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame.
        :raises ValueError: If the data is empty, not numeric or has missing values, has fewer than 2 rows, or n_components is too big.
        """
        data: np.ndarray = validate_features(x)
        rows_n, features_n = data.shape
        if rows_n < 2:
            raise ValueError("x must have at least 2 rows.")
        kept: int = check_components(self.n_components, features_n)

        small: float = 1e-12                                               # avoids the division by zero and log(0)
        self.mean_: np.ndarray = data.mean(axis=0)
        centered: np.ndarray = data - self.mean_
        variance: np.ndarray = centered.var(axis=0)
        psi: np.ndarray = np.ones(features_n)
        constant: float = features_n * np.log(2 * np.pi) + kept
        root_n: float = np.sqrt(rows_n)

        self.loglike_: list = []
        old: float = -np.inf
        self.n_iter_: int = self.max_iter
        for i in range(self.max_iter):
            root_psi = np.sqrt(psi) + small
            _, s, vt = np.linalg.svd(centered / (root_n * root_psi), full_matrices=False)
            unexplained: float = float(np.sum(s[kept:] ** 2))
            s = s[:kept] ** 2
            loadings = np.sqrt(np.maximum(s - 1.0, 0.0))[:, None] * vt[:kept] * root_psi
            loglike = -rows_n / 2 * (constant + np.sum(np.log(s)) + unexplained + np.sum(np.log(psi)))   # total log likelihood
            self.loglike_.append(float(loglike))
            if loglike - old < self.tol:
                self.n_iter_ = i + 1
                break
            old = loglike
            psi = np.maximum(variance - np.sum(loadings ** 2, axis=0), small)

        self.components_: np.ndarray = sign_flip(loadings)
        self.noise_variance_: np.ndarray = psi
        self.n_components_: int = kept

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """
        The expected value of the factors of every row: (x - mean) psi^-1 W^T (I + W psi^-1 W^T)^-1.

        :param x: Rows with the same number of columns as in ``fit``.
        :type x: pandas.DataFrame

        :returns: A DataFrame with the columns F1, F2 ... and the index of ``x``.
        :rtype: pandas.DataFrame

        :raises ValueError: If the model has not been fitted, or the number of columns is not the same as in ``fit``.
        """
        if not hasattr(self, "components_"):
            raise ValueError("Model has not been fitted yet.")
        data: np.ndarray = check_new_features(x, len(self.mean_))
        scaled: np.ndarray = self.components_ / self.noise_variance_
        covariance: np.ndarray = np.linalg.inv(np.eye(self.n_components_) + scaled @ self.components_.T)
        return to_frame((data - self.mean_) @ scaled.T @ covariance, "F", x.index)

    def fit_transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Fit the model and return the factors of the same rows."""
        self.fit(x)
        return self.transform(x)

    def covariance(self) -> np.ndarray:
        """The covariance of the features the model explains: W^T W + diag(noise)."""
        if not hasattr(self, "components_"):
            raise ValueError("Model has not been fitted yet.")
        return self.components_.T @ self.components_ + np.diag(self.noise_variance_)
