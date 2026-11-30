import numpy as np
import pandas as pd

from ml_from_scratch.decomposition._utils import check_components, check_new_features, to_frame
from ml_from_scratch.supervised.ensemble._utils import validate_training_data


class LinearDiscriminantAnalysis:
    """
    Linear Discriminant Analysis (the supervised dimensionality reduction): it finds the axes where the classes are the best
    separated, the axes that maximize the ratio between the variance BETWEEN the class means and the variance INSIDE the classes.

    With the within-class scatter S_w and the between-class scatter S_b, the axes are the solutions of S_b v = lambda S_w v.
    There are at most ``min(features, classes - 1)`` useful axes (S_b has this rank). It is used to project the data, it is not a classifier here.
    """
    def __init__(self, n_components: int | None = None) -> None:
        """
        :param n_components: Number of axes to keep, at most ``min(features, classes - 1)``. ``None`` means this maximum.
        """
        self.n_components = n_components

    @property
    def n_components(self) -> int | None:
        return self._n_components

    @n_components.setter
    def n_components(self, n_components: int | None) -> None:
        if n_components is not None:
            check_components(n_components, 10 ** 9)                  # the type and the sign are checked here, the maximum in fit
        self._n_components: int | None = n_components

    def fit(self, x: pd.DataFrame, y: pd.Series) -> None:
        """
        Find the discriminant axes.

        :param x: Training features, one sample per row.
        :type x: pandas.DataFrame

        :param y: The class of each row in ``x``, at least two different labels (any type).
        :type y: pandas.Series

        :returns: none. ``self.scalings_`` (shape (features, k), one axis per column, scaled so that the within-class variance is 1),
                  ``self.explained_variance_ratio_`` (the part of the class separation of each axis), ``self.means_``, ``self.mean_``
                  and ``self.classes_`` are stored.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the input data is empty, the row counts or indices do not match, or missing values are found.
        :raises ValueError: If ``y`` has fewer than 2 classes, or n_components is bigger than ``min(features, classes - 1)``.
        """
        validate_training_data(x, y)
        data: np.ndarray = x.to_numpy(dtype=float)
        labels: np.ndarray = y.to_numpy()
        classes: np.ndarray = np.unique(labels)
        if len(classes) < 2:
            raise ValueError("y must contain at least two classes.")
        features_n: int = data.shape[1]
        maximum: int = min(features_n, len(classes) - 1)
        kept: int = check_components(self.n_components, maximum)

        overall: np.ndarray = data.mean(axis=0)
        within = np.zeros((features_n, features_n))
        between = np.zeros((features_n, features_n))
        means = np.empty((len(classes), features_n))
        for k, label in enumerate(classes):
            rows = data[labels == label]
            means[k] = rows.mean(axis=0)
            within += (rows - means[k]).T @ (rows - means[k])
            gap = (means[k] - overall)[:, None]
            between += len(rows) * (gap @ gap.T)

        within /= len(data)                                               # variances (not sums), so the axes have a within-class variance of 1
        between /= len(data)
        # S_b v = lambda S_w v with a symmetric problem: v = S_w^(-1/2) u, where u is an eigenvector of S_w^(-1/2) S_b S_w^(-1/2).
        # The directions of S_w that have no variance (a constant feature, a copy of another feature) are ignored.
        values_w, vectors_w = np.linalg.eigh(within)
        usable = values_w > values_w.max() * 1e-10
        inverse_root = (vectors_w[:, usable] / np.sqrt(values_w[usable])) @ vectors_w[:, usable].T
        values, vectors = np.linalg.eigh(inverse_root @ between @ inverse_root)
        order = np.argsort(values)[::-1]
        values, vectors = np.maximum(values[order], 0.0), vectors[:, order]
        axes = inverse_root @ vectors[:, :kept]
        axes *= np.where(axes[np.argmax(np.abs(axes), axis=0), np.arange(kept)] < 0, -1.0, 1.0)   # biggest value of an axis positive

        self.classes_: np.ndarray = classes
        self.means_: np.ndarray = means
        self.mean_: np.ndarray = overall
        self.scalings_: np.ndarray = axes
        self.explained_variance_ratio_: np.ndarray = values[:kept] / values.sum()
        self.n_components_: int = kept

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """
        Project the rows on the discriminant axes: (x - mean) @ scalings.

        :param x: Rows with the same number of columns as in ``fit``.
        :type x: pandas.DataFrame

        :returns: A DataFrame with the columns LD1, LD2 ... and the index of ``x``.
        :rtype: pandas.DataFrame

        :raises TypeError: If ``x`` is not a DataFrame.
        :raises ValueError: If the model has not been fitted, or the number of columns is not the same as in ``fit``.
        """
        if not hasattr(self, "scalings_"):
            raise ValueError("Model has not been fitted yet.")
        data: np.ndarray = check_new_features(x, len(self.mean_))
        return to_frame((data - self.mean_) @ self.scalings_, "LD", x.index)

    def fit_transform(self, x: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Fit the model and project the same rows."""
        self.fit(x, y)
        return self.transform(x)
