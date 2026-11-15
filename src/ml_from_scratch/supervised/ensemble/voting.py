import numpy as np
import pandas as pd

from ml_from_scratch.c_backend.parallel_loop import run_tasks
from ml_from_scratch.supervised.ensemble._utils import (
    check_approach, check_factory, check_positive_int, give_seed, majority_vote, validate_training_data,
)


class _Voting:
    """
    Base class of VotingClassifier and VotingRegressor.

    Different models are trained on the same data. The final prediction is the majority vote
    (classification) or the average (regression) of the models. There is no meta-model, that is stacking.
    """
    def __init__(self, models: list[tuple[str, object]], weights: list[float] | None = None,
                 approach: str = "python", n_threads: int = 1) -> None:
        """
        :param models: A list of ``(name, make_model)`` pairs. ``make_model`` is a function without arguments that
                       returns a NEW model, for example ``("logistic", lambda: LogisticRegression())``.
        :param weights: Importance of each model. Every model counts the same by default.
        :param approach: How the models are trained: ``"python"`` (one after another), ``"threads"`` or ``"c"`` (OpenMP).
        :param n_threads: Number of threads of ``"threads"`` and ``"c"``.
        """
        self.models = models
        self.weights = weights
        self.approach : str= approach
        self.n_threads : int= n_threads

    @property
    def models(self)->list:
        return self._models

    @models.setter
    def models(self, models:list)->None:
        if not isinstance(models, list) or len(models) == 0:
            raise TypeError("models must be a non-empty list of (name, make_model) pairs.")
        names = []
        for item in models:
            if not isinstance(item, tuple) or len(item) != 2 or not isinstance(item[0], str):
                raise TypeError("models must be a list of (name, make_model) pairs.")
            check_factory(f"the model '{item[0]}'", item[1])
            names.append(item[0])
        if len(set(names)) != len(names):
            raise ValueError("The names of the models must be different.")
        self._models = models

    @property
    def weights(self)->list | None:
        return self._weights

    @weights.setter
    def weights(self, weights:list | None)->None:
        if weights is not None:
            if len(weights) != len(self.models):
                raise ValueError("weights must have one value per model.")
            if any(w < 0 for w in weights) or sum(weights) <= 0:
                raise ValueError("weights must not be negative and must not be all zero.")
        self._weights = weights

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
        Train every model on the whole training data.

        :param x: Training features, with one sample per row.
        :type x: pandas.DataFrame

        :param y: Target of each row in ``x``.
        :type y: pandas.Series

        :returns: none. The trained models are stored in ``self.estimators_`` (a dictionary name -> model).
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the input data is empty, the row counts or indices do not match, or missing values are found.
        """
        validate_training_data(x, y)
        self._remember_targets(y)
        trained = [None] * len(self.models)

        def train_one(i: int) -> None:
            model = self.models[i][1]()
            give_seed(model, i)
            model.fit(x, y)
            trained[i] = model

        run_tasks(train_one, len(self.models), self.n_threads, self.approach)
        self.estimators_ = {name: model for (name, _), model in zip(self.models, trained)}


    def _predict_all(self, x: pd.DataFrame) -> np.ndarray:
        """Predictions of all the models, one row per model."""
        if not isinstance(x, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if not hasattr(self, "estimators_"):
            raise ValueError("The model must be fitted before prediction.")

        models = list(self.estimators_.values())
        predictions = [None] * len(models)

        def predict_one(i: int) -> None:
            predictions[i] = np.asarray(models[i].predict(x))

        run_tasks(predict_one, len(models), self.n_threads, self.approach)
        return np.stack(predictions)

    def _remember_targets(self, y: pd.Series) -> None:
        pass


class VotingClassifier(_Voting):
    """Voting for classification, the (weighted) majority vote of the models."""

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
        weights = None if self.weights is None else np.asarray(self.weights, dtype=float)
        return majority_vote(self._predict_all(x), weights)


class VotingRegressor(_Voting):
    """Voting for regression, the (weighted) average of the models."""

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """
        Predict the target value for each row in ``x``.

        :param x: Samples to predict.
        :type x: pandas.DataFrame

        :returns: The (weighted) average prediction of the models for each row.
        :rtype: numpy.ndarray

        :raises TypeError: If ``x`` is not a pandas DataFrame.
        :raises ValueError: If the model has not been fitted.
        """
        return np.average(self._predict_all(x), axis=0, weights=self.weights)
