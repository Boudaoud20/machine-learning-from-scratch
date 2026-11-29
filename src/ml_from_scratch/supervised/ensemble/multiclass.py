from itertools import combinations

import numpy as np
import pandas as pd

from ml_from_scratch.c_backend.parallel_loop import run_tasks
from ml_from_scratch.supervised.ensemble._utils import (
    check_approach, check_factory, check_positive_int, check_seed, give_seed, validate_training_data,
)


class _MultiClass:
    """
    Base class of OneVsRestClassifier and OneVsOneClassifier: a classifier for two classes (an SVM for example) used
    for K classes by training several binary models and combining their answers.

    The binary models do not depend on each other, so they can be trained at the same time (approach and n_threads).
    The binary model must have ``fit(x, y)`` and ``predict(x, return_score=True)`` (the signed score of the second class).
    """
    def __init__(self, make_model, random_state: int = 29, approach: str = "python", n_threads: int = 1) -> None:
        """
        :param make_model: A function without arguments that returns a NEW binary model every time, for example
                           ``lambda: SVMClassifier(approach="numpy")``.
        :param random_state: Seed. Binary model number ``i`` uses the seed ``random_state + i``.
        :param approach: How the models are trained: ``"python"`` (one after another), ``"threads"`` (Python threads)
                         or ``"c"`` (an OpenMP loop written in C).
        :param n_threads: Number of threads of ``"threads"`` and ``"c"``.
        """
        check_factory("make_model", make_model)
        self.make_model = make_model
        self.random_state: int = random_state
        self.approach: str = approach
        self.n_threads: int = n_threads

    @property
    def random_state(self) -> int:
        return self._random_state

    @random_state.setter
    def random_state(self, random_state: int) -> None:
        self._random_state: int = check_seed(random_state)

    @property
    def approach(self) -> str:
        return self._approach

    @approach.setter
    def approach(self, approach: str) -> None:
        self._approach: str = check_approach(approach)

    @property
    def n_threads(self) -> int:
        return self._n_threads

    @n_threads.setter
    def n_threads(self, n_threads: int) -> None:
        self._n_threads: int = check_positive_int("n_threads", n_threads)

    def _problems(self, classes: np.ndarray) -> list[tuple]:
        """The binary problems to train, one tuple per model (defined by the two strategies)."""
        raise NotImplementedError

    def _train_data(self, x: pd.DataFrame, y: pd.Series, problem: tuple) -> tuple[pd.DataFrame, pd.Series]:
        """The rows and the 0/1 labels of one binary problem (defined by the two strategies)."""
        raise NotImplementedError

    def fit(self, x: pd.DataFrame, y: pd.Series) -> None:
        """
        Train the binary models.

        :param x: Training features, with one sample per row.
        :type x: pandas.DataFrame

        :param y: The class of each row in ``x``, at least two different labels.
        :type y: pandas.Series

        :returns: none. The models are stored in ``self.estimators_`` and the sorted labels in ``self.classes_``.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the input data is empty, the row counts or indices do not match, or missing values are found.
        :raises ValueError: If ``y`` contains only one class.
        """
        validate_training_data(x, y)
        self.classes_ = np.unique(y.to_numpy())
        if len(self.classes_) < 2:
            raise ValueError("y must contain at least two classes.")

        self.problems_ = self._problems(self.classes_)
        self.estimators_ = [None] * len(self.problems_)

        def train_one(i: int) -> None:
            rows, labels = self._train_data(x, y, self.problems_[i])
            model = self.make_model()
            give_seed(model, self.random_state + i)
            model.fit(rows, labels)
            self.estimators_[i] = model                          # each task writes only to its own slot

        run_tasks(train_one, len(self.problems_), self.n_threads, self.approach)

    def _scores_all(self, x: pd.DataFrame) -> np.ndarray:
        """Score of every binary model, one row per model (positive = the second class of the model)."""
        if not isinstance(x, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if not hasattr(self, "estimators_"):
            raise ValueError("The model must be fitted before prediction.")

        scores = [None] * len(self.estimators_)

        def score_one(i: int) -> None:
            scores[i] = np.asarray(self.estimators_[i].predict(x, return_score=True), dtype=float)

        run_tasks(score_one, len(self.estimators_), self.n_threads, self.approach)
        return np.stack(scores)

    def predict(self, x: pd.DataFrame, return_score: bool = False) -> np.ndarray:
        """
        Predict the class of each row in ``x``.

        :param x: Samples to classify.
        :type x: pandas.DataFrame

        :param return_score: ``True`` gives one column per class (the score of OvR, or the votes of OvO) instead of the labels.
        :type return_score: bool

        :returns: The predicted label of each row.
        :rtype: numpy.ndarray

        :raises TypeError: If ``x`` is not a pandas DataFrame.
        :raises ValueError: If the model has not been fitted.
        """
        table, tie_break = self._class_table(self._scores_all(x))
        if return_score:
            return table
        best = table == table.max(axis=1, keepdims=True)         # the classes with the best score (or the most votes)
        return self.classes_[np.where(best, tie_break, -np.inf).argmax(axis=1)]    # then the tie-break, then the smallest label

    def _class_table(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The result of every class for every sample (one column per class) and the values used to break a tie."""
        raise NotImplementedError


class OneVsRestClassifier(_MultiClass):
    """
    One-vs-Rest (One-vs-All): K models, model k separates the class k (positive) from all the other classes together.
    The class with the highest score wins.

    The scores of different models are not calibrated and the "rest" side is much bigger than the class,
    so this strategy can suffer from imbalanced data. It trains only K models: good when there are many classes.
    """
    def _problems(self, classes: np.ndarray) -> list[tuple]:
        return [(label,) for label in classes]

    def _train_data(self, x: pd.DataFrame, y: pd.Series, problem: tuple) -> tuple[pd.DataFrame, pd.Series]:
        return x, (y == problem[0]).astype(int)                  # the class is 1, all the rest is 0

    def _class_table(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return scores.T, scores.T                                # one column per class, no tie-break needed


class OneVsOneClassifier(_MultiClass):
    """
    One-vs-One: one model for every pair of classes, K * (K - 1) / 2 models, each one trained only on the rows of its
    two classes. Every model votes for one of its two classes, the class with the most votes wins.

    More robust than One-vs-Rest on imbalanced data, but it trains many more models when K is large.
    On a tie of votes the class with the biggest sum of decision values wins (then the smallest label).
    """
    def _problems(self, classes: np.ndarray) -> list[tuple]:
        return list(combinations(classes, 2))

    def _train_data(self, x: pd.DataFrame, y: pd.Series, problem: tuple) -> tuple[pd.DataFrame, pd.Series]:
        first, second = problem
        rows = y.isin(problem).to_numpy()
        return x[rows], (y[rows] == second).astype(int)          # the second class is 1, the first is 0

    def _class_table(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Votes of every class, and the sums of the decision values of every class (for the tie-break)."""
        index = {label: k for k, label in enumerate(self.classes_)}
        votes = np.zeros((scores.shape[1], len(self.classes_)))
        sums = np.zeros_like(votes)
        for (first, second), score in zip(self.problems_, scores):
            winner_is_second = score >= 0
            votes[winner_is_second, index[second]] += 1
            votes[~winner_is_second, index[first]] += 1
            sums[:, index[second]] += score                      # a positive score is for the second class
            sums[:, index[first]] -= score
        return votes, sums
