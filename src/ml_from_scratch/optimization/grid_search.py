import itertools

import numpy as np
import pandas as pd

from ml_from_scratch.c_backend import grid_search as c_grid_search
from ml_from_scratch.c_backend.parallel_loop import run_tasks
from ml_from_scratch.losses.regression import mae, mse, rmse
from ml_from_scratch.preprocessing.cross_validation import k_fold_indices
from ml_from_scratch.supervised.classification.logistic_regression import LogisticRegression
from ml_from_scratch.supervised.ensemble._utils import (
    check_approach, check_positive_int, check_seed, give_seed, validate_training_data,
)
from ml_from_scratch.supervised.regression.linear_regression import LinearRegression


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Fraction of the predictions that are equal to the true labels (use it with ``greater_is_better=True``).

    :param y_true: the true labels
    :type y_true: np.ndarray

    :param y_pred: the predicted labels
    :type y_pred: np.ndarray

    :return: the accuracy, between 0 and 1
    :rtype: float
    """
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


_C_METRICS = {mse: "mse", rmse: "rmse", mae: "mae", accuracy: "accuracy"}      # the metrics the C kernel knows


class GridSearch:
    """
    Grid search with K-fold cross validation. It works with every model of the library (and any model that has
    ``fit(x, y)`` and ``predict(x)``).

        1. every combination of the values in ``param_grid`` is a candidate
        2. every candidate is trained K times (K-1 folds) and scored on the remaining fold
        3. the candidate with the best mean score wins
        4. the winner is trained again on all the data (``refit``) and is used by ``predict``

    All the trainings are independent, so they can run at the same time (approach and n_threads).

    With ``approach="c"`` and a ``LinearRegression`` or ``LogisticRegression`` scored with ``mse``, ``rmse``, ``mae``
    or ``accuracy``, the whole search (training, prediction and score of every candidate and fold) runs in ONE C call
    (``c_backend/kernel/optimization/grid_search.c``), without the GIL. Any other model or metric uses the generic
    loop. ``self.fast_path_`` tells which one was used.
    """
    def __init__(self, make_model, param_grid: dict[str, list], scoring, greater_is_better: bool = False,
                 n_splits: int = 5, refit: bool = True, random_state: int = 29,
                 approach: str = "python", n_threads: int = 1) -> None:
        """
        :param make_model: A function that takes the parameters as keyword arguments and returns a NEW model.
                           A model class is already such a function, for example ``LinearRegression``, or
                           ``lambda **p: BaggingClassifier(lambda: DecisionTreeClassifier(), **p)`` for an ensemble.
        :param param_grid: A dictionary ``{parameter name: list of values}``, for example
                           ``{"learning_rate": [0.01, 0.04], "iteration_count": [100, 500]}``.
        :param scoring: A function ``scoring(y_true, y_pred) -> float``, for example ``mse``, ``mae`` or ``accuracy``.
        :param greater_is_better: ``True`` if a bigger score is better (``accuracy``), ``False`` for an error (``mse``).
        :param n_splits: Number of folds K.
        :param refit: Train the best candidate again on all the data (needed to use ``predict``).
        :param random_state: Seed of the shuffle of the folds. Fold number ``i`` gives the seed ``random_state + i``
                             to the model (when it has a ``random_state`` that is not in ``param_grid``), so every
                             candidate is trained in the same conditions.
        :param approach: How the trainings run: ``"python"`` (one after another), ``"threads"`` or ``"c"`` (OpenMP,
                         and the C kernel for linear and logistic regression, see the class description).
        :param n_threads: Number of threads of ``"threads"`` and ``"c"``.
        """
        self.make_model = make_model
        self.param_grid = param_grid
        self.scoring = scoring
        self.greater_is_better : bool = greater_is_better
        self.n_splits : int = n_splits
        self.refit : bool = refit
        self.random_state : int = random_state
        self.approach : str = approach
        self.n_threads : int = n_threads

    @property
    def make_model(self):
        return self._make_model

    @make_model.setter
    def make_model(self, make_model) -> None:
        if not callable(make_model):
            raise TypeError("make_model must be a model class or a function that takes the parameters "
                            "as keyword arguments and returns a new model, for example: LinearRegression.")
        self._make_model = make_model

    @property
    def param_grid(self) -> dict:
        return self._param_grid

    @param_grid.setter
    def param_grid(self, param_grid: dict) -> None:
        if not isinstance(param_grid, dict) or len(param_grid) == 0:
            raise TypeError("param_grid must be a non-empty dictionary {parameter name: list of values}.")
        for name, values in param_grid.items():
            if not isinstance(name, str):
                raise TypeError("The names in param_grid must be strings.")
            if not isinstance(values, (list, tuple)) or len(values) == 0:
                raise TypeError(f"The values of '{name}' must be a non-empty list.")
        self._param_grid = param_grid

    @property
    def scoring(self):
        return self._scoring

    @scoring.setter
    def scoring(self, scoring) -> None:
        if not callable(scoring):
            raise TypeError("scoring must be a function scoring(y_true, y_pred) -> float, for example mse.")
        self._scoring = scoring

    @property
    def greater_is_better(self) -> bool:
        return self._greater_is_better

    @greater_is_better.setter
    def greater_is_better(self, greater_is_better: bool) -> None:
        if not isinstance(greater_is_better, bool):
            raise TypeError("greater_is_better must be True or False.")
        self._greater_is_better : bool = greater_is_better

    @property
    def n_splits(self) -> int:
        return self._n_splits

    @n_splits.setter
    def n_splits(self, n_splits: int) -> None:
        if not isinstance(n_splits, int) or isinstance(n_splits, bool):
            raise TypeError("n_splits must be an integer.")
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        self._n_splits : int = n_splits

    @property
    def refit(self) -> bool:
        return self._refit

    @refit.setter
    def refit(self, refit: bool) -> None:
        if not isinstance(refit, bool):
            raise TypeError("refit must be True or False.")
        self._refit : bool = refit

    @property
    def random_state(self) -> int:
        return self._random_state

    @random_state.setter
    def random_state(self, random_state: int) -> None:
        self._random_state : int = check_seed(random_state)

    @property
    def approach(self) -> str:
        return self._approach

    @approach.setter
    def approach(self, approach: str) -> None:
        self._approach : str = check_approach(approach)

    @property
    def n_threads(self) -> int:
        return self._n_threads

    @n_threads.setter
    def n_threads(self, n_threads: int) -> None:
        self._n_threads : int = check_positive_int("n_threads", n_threads)


    def fit(self, x: pd.DataFrame, y: pd.Series) -> None:
        """
        Try every combination of ``param_grid`` with K-fold cross validation and keep the best one.

        :param x: Training features, with one sample per row.
        :type x: pandas.DataFrame

        :param y: Target of each row in ``x``.
        :type y: pandas.Series

        :returns: none. The results are stored in ``self.results_`` (a DataFrame with one row per candidate),
                  ``self.best_params_``, ``self.best_score_``, ``self.best_index_`` and, if ``refit`` is
                  ``True``, the best model trained on all the data in ``self.best_estimator_``.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the input data is invalid or ``n_splits`` is bigger than the number of rows.
        """
        validate_training_data(x, y)
        names = list(self.param_grid.keys())
        candidates = [dict(zip(names, values)) for values in itertools.product(*self.param_grid.values())]
        splits = k_fold_indices(len(x), self.n_splits, shuffle=True, random_state=self.random_state)

        scores = self._scores_in_c(x, y, candidates, splits) if self.approach == "c" else None
        self.fast_path_ : bool = scores is not None

        if scores is None:
            # task t = (candidate, fold), each task writes only to its own slot
            scores = np.zeros((len(candidates), self.n_splits))

            def score_one(t: int) -> None:
                candidate, fold = divmod(t, self.n_splits)
                train_rows, validation_rows = splits[fold]
                model = self._new_model(candidates[candidate], self.random_state + fold)
                model.fit(x.iloc[train_rows].reset_index(drop=True), y.iloc[train_rows].reset_index(drop=True))
                predictions = model.predict(x.iloc[validation_rows].reset_index(drop=True))
                scores[candidate, fold] = float(self.scoring(y.iloc[validation_rows].to_numpy(), np.asarray(predictions)))

            run_tasks(score_one, len(candidates) * self.n_splits, self.n_threads, self.approach)

        mean_scores = scores.mean(axis=1)
        best = int(np.argmax(mean_scores) if self.greater_is_better else np.argmin(mean_scores))   # the first one on a tie

        order = np.argsort(-mean_scores if self.greater_is_better else mean_scores, kind="stable")
        rank = np.empty(len(candidates), dtype=int)
        rank[order] = np.arange(1, len(candidates) + 1)

        self.results_ : pd.DataFrame = pd.DataFrame(candidates, columns=names)
        self.results_["mean_score"] = mean_scores
        self.results_["std_score"] = scores.std(axis=1)
        self.results_["rank"] = rank
        self.fold_scores_ : np.ndarray = scores
        self.best_index_ : int = best
        self.best_params_ : dict = candidates[best]
        self.best_score_ : float = float(mean_scores[best])

        if hasattr(self, "best_estimator_"):
            del self.best_estimator_                             # the one of an older fit
        if self.refit:
            self.best_estimator_ = self._new_model(self.best_params_, self.random_state)
            self.best_estimator_.fit(x, y)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """
        Predict with the best model found by ``fit``.

        :param x: Samples to predict.
        :type x: pandas.DataFrame

        :returns: The predictions of ``best_estimator_``.
        :rtype: numpy.ndarray

        :raises TypeError: If ``x`` is not a pandas DataFrame.
        :raises ValueError: If the search was not fitted, or it was fitted with ``refit=False``.
        """
        if not isinstance(x, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if not hasattr(self, "best_estimator_"):
            raise ValueError("The search must be fitted with refit=True before prediction.")
        return np.asarray(self.best_estimator_.predict(x))

    def _scores_in_c(self, x: pd.DataFrame, y: pd.Series, candidates: list, splits: list) -> np.ndarray | None:
        """
        Score every (candidate, fold) pair with the C kernel.

        :returns: The scores, shape (n_candidates, n_splits), or ``None`` when the kernel cannot be used (the model
                  is not a LinearRegression / LogisticRegression, the metric is not known by the kernel, or
                  ``gs.so`` was not built). The generic loop is used then.
        """
        metric = _C_METRICS.get(self.scoring)
        if metric is None:
            return None
        try:
            c_grid_search.load_library()
        except FileNotFoundError:
            return None

        # the models are only built to read their parameters (learning rate, iterations, seed)
        models = [self._new_model(candidate, self.random_state + fold) for candidate in candidates
                  for fold in range(self.n_splits)]
        model_type = type(models[0])
        if model_type not in (LinearRegression, LogisticRegression) or any(type(m) is not model_type for m in models):
            return None

        features_n = x.shape[1]
        init = np.zeros((len(models), features_n + 1))
        for t, model in enumerate(models):
            rnd = np.random.default_rng(model.random_state)       # the same numbers as model.fit
            init[t, :features_n] = rnd.random(features_n)
            init[t, features_n] = rnd.random()

        fold_of = np.zeros(len(x), dtype=np.int32)
        for fold, (_, validation_rows) in enumerate(splits):
            fold_of[validation_rows] = fold

        flat = c_grid_search.gd_grid_scores(
            x.to_numpy(dtype=float), y.to_numpy(dtype=float), fold_of, self.n_splits,
            np.array([m.learning_rate for m in models], dtype=float),
            np.array([m.iteration_count for m in models], dtype=np.int32),
            init, model_type is LogisticRegression, metric, self.n_threads)
        return flat.reshape(len(candidates), self.n_splits)

    def _new_model(self, params: dict, seed: int):
        """A NEW model with these parameters. The seed is given only if ``random_state`` is not searched."""
        model = self.make_model(**params)
        if "random_state" not in params:
            give_seed(model, seed)
        return model
