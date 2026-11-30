import numpy as np
import pandas as pd

from ml_from_scratch.supervised.ensemble._utils import check_positive_int, validate_training_data


class FeatureSelector:
    """
    What all the selectors have in common. After ``fit`` the selector knows which columns to keep:

        - ``support_``: a boolean array, one value per column of the fit (True = keep)
        - ``selected_features_``: the names of the kept columns
        - ``scores_``: a Series with the score every method gave to every column (bigger = more useful), it can be empty

    ``transform`` keeps only the selected columns. The selectors do not change the values, so the result is easy to read.
    """
    needs_target: bool = False                       # the filters that look at y (and the wrappers) say True

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> None:
        raise NotImplementedError

    def _check(self, x: pd.DataFrame, y: pd.Series | None) -> None:
        """The same checks as every model of the library."""
        if self.needs_target:
            validate_training_data(x, y)
            return
        if not isinstance(x, pd.DataFrame):
            raise TypeError("x must be a pandas DataFrame.")
        if x.empty:
            raise ValueError("x must not be empty.")
        if x.isna().any().any():
            raise ValueError("x must not contain missing values.")

    def _store(self, x: pd.DataFrame, support: np.ndarray, scores: np.ndarray | None = None) -> None:
        """Keep the result of the fit."""
        self.feature_names_: list = list(x.columns)
        self.support_: np.ndarray = np.asarray(support, dtype=bool)
        self.selected_features_: list = [name for name, keep in zip(self.feature_names_, self.support_) if keep]
        self.scores_: pd.Series = pd.Series(scores if scores is not None else [], index=self.feature_names_ if scores is not None else None, dtype=float)

    def get_support(self, indices: bool = False) -> np.ndarray:
        """
        :param indices: ``True`` gives the column numbers of the kept features, ``False`` (default) a boolean array.
        :raises ValueError: If the selector has not been fitted.
        """
        if not hasattr(self, "support_"):
            raise ValueError("Selector has not been fitted yet.")
        return np.flatnonzero(self.support_) if indices else self.support_

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """
        Keep only the selected columns.

        :param x: Rows with the same column names as in ``fit``.
        :type x: pandas.DataFrame

        :returns: A DataFrame with the selected columns, in the original order, and the same index as ``x``.
        :rtype: pandas.DataFrame

        :raises TypeError: If ``x`` is not a DataFrame.
        :raises ValueError: If the selector has not been fitted or a selected column is missing in ``x``.
        """
        self.get_support()
        if not isinstance(x, pd.DataFrame):
            raise TypeError("x must be a pandas DataFrame.")
        missing: list = [name for name in self.selected_features_ if name not in x.columns]
        if missing:
            raise ValueError(f"These selected columns are not in x: {missing}.")
        return x[self.selected_features_]

    def fit_transform(self, x: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
        """Fit the selector and keep the selected columns of the same rows."""
        self.fit(x, y)
        return self.transform(x)


def check_count(name: str, value: int | None) -> int | None:
    """A number of features: ``None`` or an integer bigger than zero."""
    return None if value is None else check_positive_int(name, value)
