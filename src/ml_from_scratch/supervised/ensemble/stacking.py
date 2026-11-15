import numpy as np
import pandas as pd

from ml_from_scratch.c_backend.parallel_loop import run_tasks
from ml_from_scratch.preprocessing.cross_validation import k_fold_indices
from ml_from_scratch.supervised.ensemble._utils import (
    check_approach, check_factory, check_positive_int, check_seed, give_seed, validate_training_data,
)


class _Stacking:
    """
    Base class of StackingClassifier and StackingRegressor.

        1. K-fold: the base models are trained on K-1 folds and predict the other fold (out of fold predictions)
        2. the meta-model is trained on these predictions, with the real target
        3. the base models are trained again on all the data
        4. to predict: the base models predict, then the meta-model gives the final prediction

    All the trainings of one step are independent, so they can run at the same time (approach and n_threads).
    """
    def __init__(self, base_models: list[tuple[str, object]], meta_model, n_splits: int = 5, random_state: int = 29,
                 approach: str = "python", n_threads: int = 1) -> None:
        """
        :param base_models: A list of ``(name, make_model)`` pairs. ``make_model`` is a function without arguments
                            that returns a NEW model. All the base models receive the same ``x``.
        :param meta_model: A function without arguments that returns a NEW model for the second level.
        :param n_splits: Number of folds K.
        :param random_state: Seed of the shuffle of the folds and of the models that have a ``random_state``.
        :param approach: How the models are trained: ``"python"`` (one after another), ``"threads"`` or ``"c"`` (OpenMP).
        :param n_threads: Number of threads of ``"threads"`` and ``"c"``.
        """
        self.base_models = base_models
        check_factory("meta_model", meta_model)
        self.meta_model = meta_model
        self.n_splits : int= n_splits
        self.random_state : int= random_state
        self.approach : str= approach
        self.n_threads : int= n_threads

    @property
    def base_models(self)->list:
        return self._base_models

    @base_models.setter
    def base_models(self, base_models:list)->None:
        if not isinstance(base_models, list) or len(base_models) == 0:
            raise TypeError("base_models must be a non-empty list of (name, make_model) pairs.")
        names = []
        for item in base_models:
            if not isinstance(item, tuple) or len(item) != 2 or not isinstance(item[0], str):
                raise TypeError("base_models must be a list of (name, make_model) pairs.")
            check_factory(f"the model '{item[0]}'", item[1])
            names.append(item[0])
        if len(set(names)) != len(names):
            raise ValueError("The names of the models must be different.")
        self._base_models = base_models

    @property
    def n_splits(self)->int:
        return self._n_splits

    @n_splits.setter
    def n_splits(self, n_splits:int)->None:
        if not isinstance(n_splits, int) or isinstance(n_splits, bool):
            raise TypeError("n_splits must be an integer.")
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        self._n_splits :int = n_splits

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
        Train the base models (K-fold and on all the data) and then the meta-model.

        :param x: Training features, with one sample per row.
        :type x: pandas.DataFrame

        :param y: Target of each row in ``x``.
        :type y: pandas.Series

        :returns: none. The base models are in ``self.estimators_`` (a dictionary name -> model) and the
                  meta-model in ``self.meta_model_``.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the input data is invalid or ``n_splits`` is bigger than the number of rows.
        """
        validate_training_data(x, y)
        self._remember_targets(y)
        names = [name for name, _ in self.base_models]
        n_models = len(names)
        splits = k_fold_indices(len(x), self.n_splits, shuffle=True, random_state=self.random_state)

        # out of fold predictions, task t = (fold, model)
        meta_features = np.zeros((len(x), n_models))

        def predict_fold(t: int) -> None:
            fold, m = divmod(t, n_models)
            train_rows, validation_rows = splits[fold]
            model = self.base_models[m][1]()
            give_seed(model, self.random_state + t)
            model.fit(x.iloc[train_rows].reset_index(drop=True), y.iloc[train_rows].reset_index(drop=True))
            predictions = model.predict(x.iloc[validation_rows].reset_index(drop=True))
            meta_features[validation_rows, m] = self._to_number(predictions)

        run_tasks(predict_fold, self.n_splits * n_models, self.n_threads, self.approach)

        # meta-model
        self.meta_model_ = self.meta_model()
        give_seed(self.meta_model_, self.random_state)
        self.meta_model_.fit(pd.DataFrame(meta_features, columns=names), self._meta_target(y))

        # base models again, on all the data
        trained = [None] * n_models

        def train_full(m: int) -> None:
            model = self.base_models[m][1]()
            give_seed(model, self.random_state + m)
            model.fit(x, y)
            trained[m] = model

        run_tasks(train_full, n_models, self.n_threads, self.approach)
        self.estimators_ = dict(zip(names, trained))


    def _meta_features(self, x: pd.DataFrame) -> pd.DataFrame:
        """Predictions of the base models, one column per model."""
        if not isinstance(x, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if not hasattr(self, "estimators_"):
            raise ValueError("The model must be fitted before prediction.")

        models = list(self.estimators_.values())
        columns = [None] * len(models)

        def predict_one(m: int) -> None:
            columns[m] = self._to_number(models[m].predict(x))

        run_tasks(predict_one, len(models), self.n_threads, self.approach)
        return pd.DataFrame(np.column_stack(columns), columns=list(self.estimators_.keys()))

    def _remember_targets(self, y: pd.Series) -> None:
        pass

    def _to_number(self, predictions) -> np.ndarray:
        return np.asarray(predictions, dtype=float)

    def _meta_target(self, y: pd.Series) -> pd.Series:
        return y.reset_index(drop=True)


class StackingClassifier(_Stacking):
    """
    Stacking for classification.

    The meta-model needs numbers, so every base prediction is replaced by the number of its class (0, 1 ...).
    """

    def _remember_targets(self, y: pd.Series) -> None:
        self.classes_ = np.unique(y)

    def _to_number(self, predictions) -> np.ndarray:
        return np.searchsorted(self.classes_, np.asarray(predictions)).astype(float)

    def _meta_target(self, y: pd.Series) -> pd.Series:
        return pd.Series(np.searchsorted(self.classes_, y.to_numpy()))

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """
        Predict the class label for each row in ``x``.

        :param x: Samples to classify.
        :type x: pandas.DataFrame

        :returns: The label chosen by the meta-model.
        :rtype: numpy.ndarray

        :raises TypeError: If ``x`` is not a pandas DataFrame.
        :raises ValueError: If the model has not been fitted.
        """
        codes = np.asarray(self.meta_model_.predict(self._meta_features(x))).astype(int)
        return self.classes_[np.clip(codes, 0, len(self.classes_) - 1)]


class StackingRegressor(_Stacking):
    """Stacking for regression, the meta-model mixes the predicted values."""

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """
        Predict the target value for each row in ``x``.

        :param x: Samples to predict.
        :type x: pandas.DataFrame

        :returns: The value computed by the meta-model.
        :rtype: numpy.ndarray

        :raises TypeError: If ``x`` is not a pandas DataFrame.
        :raises ValueError: If the model has not been fitted.
        """
        return np.asarray(self.meta_model_.predict(self._meta_features(x)), dtype=float)
