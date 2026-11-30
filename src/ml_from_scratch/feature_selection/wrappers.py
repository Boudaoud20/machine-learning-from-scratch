import itertools

import numpy as np
import pandas as pd

from ml_from_scratch.feature_selection._base import FeatureSelector, check_count
from ml_from_scratch.feature_selection.importance import coefficient_importance
from ml_from_scratch.optimization.grid_search import accuracy
from ml_from_scratch.preprocessing.cross_validation import k_fold_indices
from ml_from_scratch.supervised.ensemble._utils import check_factory, check_positive_int, check_seed, give_seed


class _Wrapper(FeatureSelector):
    """
    What the wrapper methods have in common: they choose the features by TRAINING a model on different subsets of the features
    and comparing the cross validation score. They find the subsets that suit the model, but they are slow (many trainings).
    """
    needs_target: bool = True

    def __init__(self, make_model, n_features: int | None = None, scoring=accuracy, greater_is_better: bool = True,
                 n_splits: int = 5, random_state: int = 29) -> None:
        """
        :param make_model: A function without arguments that returns a NEW model, for example ``lambda: LogisticRegression(approach="numpy")``.
        :param n_features: How many features to select. ``None``: the method decides (see each class).
        :param scoring: A function ``scoring(y_true, y_pred)``, ``accuracy`` by default.
        :param greater_is_better: ``True`` if a bigger score is better (accuracy), ``False`` if a smaller one is better (mse).
        :param n_splits: Number of folds of the cross validation.
        :param random_state: Seed of the folds (and of the models that have a ``random_state``).
        """
        self.make_model = make_model
        self.n_features = n_features
        self.scoring = scoring
        self.greater_is_better = greater_is_better
        self.n_splits = n_splits
        self.random_state = random_state

    @property
    def make_model(self):
        return self._make_model

    @make_model.setter
    def make_model(self, make_model) -> None:
        check_factory("make_model", make_model)
        self._make_model = make_model

    @property
    def n_features(self) -> int | None:
        return self._n_features

    @n_features.setter
    def n_features(self, n_features: int | None) -> None:
        self._n_features: int | None = check_count("n_features", n_features)

    @property
    def scoring(self):
        return self._scoring

    @scoring.setter
    def scoring(self, scoring) -> None:
        if not callable(scoring):
            raise TypeError("scoring must be a function scoring(y_true, y_pred).")
        self._scoring = scoring

    @property
    def greater_is_better(self) -> bool:
        return self._greater_is_better

    @greater_is_better.setter
    def greater_is_better(self, greater_is_better: bool) -> None:
        if not isinstance(greater_is_better, bool):
            raise TypeError("greater_is_better must be a boolean.")
        self._greater_is_better: bool = greater_is_better

    @property
    def n_splits(self) -> int:
        return self._n_splits

    @n_splits.setter
    def n_splits(self, n_splits: int) -> None:
        n_splits = check_positive_int("n_splits", n_splits)
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        self._n_splits: int = n_splits

    @property
    def random_state(self) -> int:
        return self._random_state

    @random_state.setter
    def random_state(self, random_state: int) -> None:
        self._random_state: int = check_seed(random_state)

    def _prepare(self, x: pd.DataFrame, y: pd.Series) -> None:
        """Checks and the folds (the same folds for all the subsets, so that their scores can be compared)."""
        self._check(x, y)
        if self.n_features is not None and self.n_features > x.shape[1]:
            raise ValueError("n_features must not be bigger than the number of columns.")
        self._x: pd.DataFrame = x.reset_index(drop=True)
        self._y: pd.Series = y.reset_index(drop=True)
        self._folds: list = k_fold_indices(len(x), self.n_splits, True, self.random_state)
        self.history_: list = []                                       # (the columns, the score) of every subset that was tried

    def _score(self, columns: list) -> float:
        """The mean cross validation score of a model trained on these columns, made so that bigger is always better."""
        sign: float = 1.0 if self.greater_is_better else -1.0
        scores: list = []
        for train, validation in self._folds:
            model = self.make_model()
            give_seed(model, self.random_state)
            data: pd.DataFrame = self._x[[self._x.columns[c] for c in columns]]
            model.fit(data.iloc[train], self._y.iloc[train])
            scores.append(self.scoring(self._y.iloc[validation].to_numpy(), np.asarray(model.predict(data.iloc[validation]))))
        score: float = sign * float(np.mean(scores))
        self.history_.append((list(columns), float(np.mean(scores))))
        return score

    def _finish(self, x: pd.DataFrame, columns: list, score: float) -> None:
        support: np.ndarray = np.zeros(x.shape[1], dtype=bool)
        support[columns] = True
        self.best_score_: float = score * (1.0 if self.greater_is_better else -1.0)
        self._store(x, support)
        del self._x, self._y, self._folds


class ForwardSelection(_Wrapper):
    """
    Forward selection: start with no feature and add, one by one, the feature that gives the best cross validation score together with
    the ones already chosen. With ``n_features`` it stops at this number, without it it stops when no feature improves the score.
    """
    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> None:
        """
        :param x: The features.
        :type x: pandas.DataFrame

        :param y: The target of each row.
        :type y: pandas.Series

        :returns: none. ``self.history_`` (every subset tried and its score), ``self.best_score_``, ``support_`` and ``selected_features_``
                  are stored. ``self.order_`` is the order in which the columns were added.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the data is empty, the row counts or indices do not match, there are missing values, or n_features is too big.
        """
        self._prepare(x, y)
        chosen: list = []
        best: float = -np.inf
        while len(chosen) < (self.n_features or x.shape[1]):
            candidates: list = [c for c in range(x.shape[1]) if c not in chosen]
            scores: list = [self._score(chosen + [c]) for c in candidates]
            winner: int = int(np.argmax(scores))                         # on a tie the first column wins
            if self.n_features is None and scores[winner] <= best:
                break                                                    # no feature improves the score
            chosen.append(candidates[winner])
            best = scores[winner]
        self.order_: list = [x.columns[c] for c in chosen]
        self._finish(x, sorted(chosen), best)


class BackwardElimination(_Wrapper):
    """
    Backward elimination: start with all the features and remove, one by one, the feature whose removal gives the best cross validation
    score. With ``n_features`` it stops at this number, without it it stops when every removal makes the score worse.
    """
    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> None:
        """
        :param x: The features.
        :type x: pandas.DataFrame

        :param y: The target of each row.
        :type y: pandas.Series

        :returns: none. ``self.history_``, ``self.best_score_``, ``support_`` and ``selected_features_`` are stored.
                  ``self.order_`` is the order in which the columns were removed.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the data is empty, the row counts or indices do not match, there are missing values, or n_features is too big.
        """
        self._prepare(x, y)
        remaining: list = list(range(x.shape[1]))
        best: float = self._score(remaining)
        removed: list = []
        while len(remaining) > (self.n_features or 1):
            scores: list = [self._score([c for c in remaining if c != out]) for out in remaining]
            winner: int = int(np.argmax(scores))
            if self.n_features is None and scores[winner] < best:
                break                                                    # every removal makes the score worse
            best = scores[winner]
            removed.append(remaining.pop(winner))
        self.order_: list = [x.columns[c] for c in removed]
        self._finish(x, remaining, best)


class RFE(_Wrapper):
    """
    Recursive Feature Elimination: train the model on the remaining features, remove the LEAST important one (the smallest absolute
    weight by default), and repeat until ``n_features`` are left. It trains one model per step, not one per candidate, so it is much
    faster than the other wrappers, but the importances must be comparable (scale the features).

    ``ranking_`` is 1 for the selected features, and a bigger number for the features that were removed earlier.
    """
    def __init__(self, make_model, n_features: int = 5, importance_getter=coefficient_importance, scoring=accuracy,
                 greater_is_better: bool = True, n_splits: int = 5, random_state: int = 29) -> None:
        """
        :param make_model: A function without arguments that returns a NEW model.
        :param n_features: How many features to keep (here it is needed).
        :param importance_getter: A function ``importance_getter(model, x, y)`` with one importance per column (default: the absolute weight).
        """
        super().__init__(make_model, n_features, scoring, greater_is_better, n_splits, random_state)
        if not callable(importance_getter):
            raise TypeError("importance_getter must be a function importance_getter(model, x, y).")
        self.importance_getter = importance_getter
        if n_features is None:
            raise ValueError("RFE needs n_features.")

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> None:
        """
        :param x: The features.
        :type x: pandas.DataFrame

        :param y: The target of each row.
        :type y: pandas.Series

        :returns: none. ``self.ranking_`` (one number per column), ``self.order_`` (the names in the order they were removed),
                  ``support_`` and ``selected_features_`` are stored. ``best_score_`` is the cross validation score of the selected features.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the data is empty, the row counts or indices do not match, there are missing values, or n_features is too big.
        """
        self._prepare(x, y)
        remaining: list = list(range(x.shape[1]))
        ranking: np.ndarray = np.ones(x.shape[1], dtype=int)
        removed: list = []
        while len(remaining) > self.n_features:
            model = self.make_model()
            give_seed(model, self.random_state)
            data: pd.DataFrame = self._x.iloc[:, remaining]
            model.fit(data, self._y)
            importances: np.ndarray = np.asarray(self.importance_getter(model, data, self._y), dtype=float)
            weakest: int = int(np.argmin(importances))                   # on a tie the first column goes
            removed.append(remaining.pop(weakest))
        for place, column in enumerate(reversed(removed)):               # the last one removed has the ranking 2
            ranking[column] = place + 2
        self.ranking_: np.ndarray = ranking
        self.order_: list = [x.columns[c] for c in removed]
        self._finish(x, remaining, self._score(remaining))


class ExhaustiveSelection(_Wrapper):
    """
    Exhaustive search: try ALL the subsets of the features (2^n - 1 of them) and keep the one with the best cross validation score.
    It is the only method that is sure to find the best subset, and it is only possible for few features
    (``max_features``, 15 by default, are already 32 767 subsets, each one trained once for every fold).
    With ``n_features`` only the subsets of this size are tried. On a tie the smaller subset wins.
    """
    def __init__(self, make_model, n_features: int | None = None, scoring=accuracy, greater_is_better: bool = True,
                 n_splits: int = 5, random_state: int = 29, max_features: int = 15) -> None:
        """
        :param max_features: The biggest number of columns accepted, so that nobody starts a search that never ends.
        """
        super().__init__(make_model, n_features, scoring, greater_is_better, n_splits, random_state)
        self.max_features = max_features

    @property
    def max_features(self) -> int:
        return self._max_features

    @max_features.setter
    def max_features(self, max_features: int) -> None:
        self._max_features: int = check_positive_int("max_features", max_features)

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> None:
        """
        :param x: The features.
        :type x: pandas.DataFrame

        :param y: The target of each row.
        :type y: pandas.Series

        :returns: none. ``self.history_`` (every subset and its score), ``self.best_score_``, ``support_`` and ``selected_features_`` are stored.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the data is empty, the row counts or indices do not match, there are missing values,
                            n_features is too big, or there are more columns than ``max_features``.
        """
        self._check(x, y)
        if x.shape[1] > self.max_features:
            raise ValueError(f"The search tries 2^n subsets, so it is limited to {self.max_features} columns.")
        self._prepare(x, y)
        sizes: range = range(1, x.shape[1] + 1) if self.n_features is None else range(self.n_features, self.n_features + 1)
        best_columns: list = []
        best: float = -np.inf
        for size in sizes:                                               # the small subsets first: they win the ties
            for columns in itertools.combinations(range(x.shape[1]), size):
                score = self._score(list(columns))
                if score > best:
                    best, best_columns = score, list(columns)
        self._finish(x, best_columns, best)
