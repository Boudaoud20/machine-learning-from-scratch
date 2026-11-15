import numpy as np
import pandas as pd

from ml_from_scratch.c_backend.parallel_loop import run_tasks
from ml_from_scratch.supervised.ensemble._utils import (
    check_approach, check_factory, check_positive_int, check_seed, give_seed, majority_vote, validate_training_data,
)


class _Bagging:
    """
    Base class of BaggingClassifier and BaggingRegressor.

    Every model is trained on a bootstrap sample (rows drawn with replacement) and the predictions are combined.
    The models do not depend on each other, so they can be trained at the same time (approach and n_threads).
    """
    def __init__(self, make_model, n_estimators: int = 10, bootstrap: bool = True, random_state: int = 29,
                 approach: str = "python", n_threads: int = 1) -> None:
        """
        :param make_model: A function without arguments that returns a NEW model every time, for example
                           ``lambda: LogisticRegression(approach="numpy")``.
        :param n_estimators: Number of models.
        :param bootstrap: ``True`` draws the rows with replacement. ``False`` gives every model all the rows.
        :param random_state: Seed. Model number ``i`` uses the seed ``random_state + i``.
        :param approach: How the models are trained: ``"python"`` (one after another), ``"threads"`` (Python threads)
                         or ``"c"`` (an OpenMP loop written in C).
        :param n_threads: Number of threads of ``"threads"`` and ``"c"``.
        """
        check_factory("make_model", make_model)
        self.make_model = make_model
        self.n_estimators : int= n_estimators
        self.bootstrap : bool= bootstrap
        self.random_state : int= random_state
        self.approach : str= approach
        self.n_threads : int= n_threads

    @property
    def n_estimators(self)->int:
        return self._n_estimators

    @n_estimators.setter
    def n_estimators(self, n_estimators:int)->None:
        self._n_estimators :int = check_positive_int("n_estimators", n_estimators)

    @property
    def bootstrap(self)->bool:
        return self._bootstrap

    @bootstrap.setter
    def bootstrap(self, bootstrap:bool)->None:
        if not isinstance(bootstrap, bool):
            raise TypeError("bootstrap must be True or False.")
        self._bootstrap :bool = bootstrap

    @property
    def random_state(self)->int:
        return self._random_state

    @random_state.setter
    def random_state(self, random_state:int)->None:
        self._random_state :int = check_seed(random_state)

    @property
    def approach(self)->str:
        return self._approach

    @approach.setter
    def approach(self, approach:str)->None:
        self._approach :str = check_approach(approach)

    @property
    def n_threads(self)->int:
        return self._n_threads

    @n_threads.setter
    def n_threads(self, n_threads:int)->None:
        self._n_threads :int = check_positive_int("n_threads", n_threads)


    def fit(self, x: pd.DataFrame, y: pd.Series) -> None:
        """
        Train the models, each one on its own bootstrap sample.

        :param x: Training features, with one sample per row.
        :type x: pandas.DataFrame

        :param y: Target of each row in ``x``.
        :type y: pandas.Series

        :returns: none. The trained models are stored in ``self.estimators_``.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the input data is empty, the row counts or indices do not match, or missing values are found.
        """
        validate_training_data(x, y)
        rows_n: int = len(x)
        self._remember_targets(y)
        self.estimators_ = [None] * self.n_estimators

        def train_one(i: int) -> None:
            # own seed for every model
            rng = np.random.default_rng(self.random_state + i)
            rows = rng.integers(0, rows_n, rows_n) if self.bootstrap else np.arange(rows_n)
            model = self.make_model()
            give_seed(model, self.random_state + i)
            # reset_index, a bootstrap sample repeats the same index labels
            model.fit(x.iloc[rows].reset_index(drop=True), y.iloc[rows].reset_index(drop=True))
            self.estimators_[i] = model                          # each task writes only to its own slot

        run_tasks(train_one, self.n_estimators, self.n_threads, self.approach)


    def _predict_all(self, x: pd.DataFrame) -> np.ndarray:
        """Predictions of all the models, one row per model."""
        if not isinstance(x, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if not hasattr(self, "estimators_"):
            raise ValueError("The model must be fitted before prediction.")

        predictions = [None] * self.n_estimators

        def predict_one(i: int) -> None:
            predictions[i] = np.asarray(self.estimators_[i].predict(x))

        run_tasks(predict_one, self.n_estimators, self.n_threads, self.approach)
        return np.stack(predictions)

    def _remember_targets(self, y: pd.Series) -> None:
        pass


class BaggingClassifier(_Bagging):
    """Bagging for classification, the class with the most votes wins."""

    def _remember_targets(self, y: pd.Series) -> None:
        self.classes_ = np.unique(y)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """
        Predict the class label for each row in ``x``.

        :param x: Samples to classify.
        :type x: pandas.DataFrame

        :returns: The class with the most votes for each row (on a tie, the smallest label).
        :rtype: numpy.ndarray

        :raises TypeError: If ``x`` is not a pandas DataFrame.
        :raises ValueError: If the model has not been fitted.
        """
        return majority_vote(self._predict_all(x))


class BaggingRegressor(_Bagging):
    """Bagging for regression, the average of the models."""

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """
        Predict the target value for each row in ``x``.

        :param x: Samples to predict.
        :type x: pandas.DataFrame

        :returns: The average prediction of the models for each row.
        :rtype: numpy.ndarray

        :raises TypeError: If ``x`` is not a pandas DataFrame.
        :raises ValueError: If the model has not been fitted.
        """
        return self._predict_all(x).mean(axis=0)
