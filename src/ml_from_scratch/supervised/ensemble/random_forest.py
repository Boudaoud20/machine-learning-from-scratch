import numpy as np
import pandas as pd

from ml_from_scratch.c_backend.parallel_loop import run_tasks
from ml_from_scratch.supervised.classification import decision_tree as decision_tree_module
from ml_from_scratch.supervised.classification.decision_tree import DecisionTreeClassifier, encode_dataset
from ml_from_scratch.supervised.ensemble._utils import (
    check_approach, check_positive_int, check_seed, majority_vote, validate_training_data,
)
from ml_from_scratch.supervised.feature_sampling import check_max_features
from ml_from_scratch.supervised.regression.decision_tree import DecisionTreeRegressor


class _RandomForest:
    """
    Base class of RandomForestClassifier and RandomForestRegressor.

    A random forest is bagging of decision trees, and every split looks only at a random part of the
    features (max_features). The trees are independent, so they are trained at the same time (approach and n_threads).
    """
    def __init__(self, n_estimators: int = 100, max_depth: int = 8, min_samples_split: int = 2,
                 max_features: int | float | str | None = "sqrt", bootstrap: bool = True, random_state: int = 29,
                 approach: str = "python", n_threads: int = 1) -> None:
        self.n_estimators : int= n_estimators
        self.max_depth : int= max_depth
        self.min_samples_split : int= min_samples_split
        self.max_features = max_features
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
    def max_depth(self)->int:
        return self._max_depth

    @max_depth.setter
    def max_depth(self, max_depth:int)->None:
        self._max_depth :int = check_positive_int("max_depth", max_depth)

    @property
    def min_samples_split(self)->int:
        return self._min_samples_split

    @min_samples_split.setter
    def min_samples_split(self, min_samples_split:int)->None:
        if not isinstance(min_samples_split, int) or isinstance(min_samples_split, bool):
            raise TypeError("min_samples_split must be integer value.")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2.")
        self._min_samples_split :int = min_samples_split

    @property
    def max_features(self):
        return self._max_features

    @max_features.setter
    def max_features(self, max_features)->None:
        check_max_features(max_features)
        self._max_features = max_features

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


    def _bootstrap_rows(self, i: int, rows_n: int) -> np.ndarray:
        """Rows of the sample of tree i. The seed 2i is used for the rows and 2i+1 for the tree."""
        if not self.bootstrap:
            return np.arange(rows_n)
        return np.random.default_rng(self.random_state + 2 * i).integers(0, rows_n, rows_n)

    def _predict_all(self, x) -> np.ndarray:
        """Predictions of all the trees, one row per tree."""
        if not hasattr(self, "estimators_"):
            raise ValueError("The model must be fitted before prediction.")
        predictions = [None] * self.n_estimators

        def predict_one(i: int) -> None:
            predictions[i] = np.asarray(self.estimators_[i].predict(x))

        run_tasks(predict_one, self.n_estimators, self.n_threads, self.approach)
        return np.stack(predictions)


class RandomForestClassifier(_RandomForest):
    """
    Random forest for classification, the class with the most votes wins.

    The features must be categorical (text), because the trees are the DecisionTreeClassifier of this library.
    """
    def __init__(self, n_estimators: int = 100, max_depth: int = 8, min_samples_split: int = 2,
                 max_features: int | float | str | None = "sqrt", bootstrap: bool = True, criterion: str = "entropy",
                 random_state: int = 29, approach: str = "python", n_threads: int = 1,
                 tree_approach: str = "c_fast") -> None:
        """
        :param max_features: Features that a split can look at: ``"sqrt"`` (default), ``"log2"``, an integer, a
                             fraction, or ``None`` for all of them.
        :param criterion: Split quality. Only ``"entropy"`` is implemented in the tree.
        :param approach: How the trees are trained: ``"python"`` (one after another), ``"threads"`` or ``"c"`` (OpenMP).
        :param tree_approach: Approach of every tree (``"python"``, ``"c"`` or ``"c_fast"``). With ``"c_fast"`` the data
                              is encoded one time for the whole forest.
        """
        super().__init__(n_estimators, max_depth, min_samples_split, max_features, bootstrap, random_state, approach, n_threads)
        self.criterion : str= criterion
        self.tree_approach : str= tree_approach

    @property
    def criterion(self)->str:
        return self._criterion

    @criterion.setter
    def criterion(self, criterion:str)->None:
        if not isinstance(criterion, str):
            raise TypeError("You need to enter string value as criterion.")
        if criterion not in ["entropy"]:
            raise ValueError("This criteria is not implemented.")
        self._criterion :str = criterion

    @property
    def tree_approach(self)->str:
        return self._tree_approach

    @tree_approach.setter
    def tree_approach(self, tree_approach:str)->None:
        if not isinstance(tree_approach, str):
            raise TypeError("You need to enter string value as tree_approach.")
        if tree_approach not in ["python", "c", "c_fast"]:
            raise ValueError("This approach is not implemented.")
        self._tree_approach :str = tree_approach


    def fit(self, x: pd.DataFrame, y: pd.Series) -> None:
        """
        Train the trees, each one on its own bootstrap sample and with random features at every split.

        :param x: Training features (categorical), with one sample per row.
        :type x: pandas.DataFrame

        :param y: Class label for each row in ``x``.
        :type y: pandas.Series

        :returns: none. The trees are stored in ``self.estimators_``.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the input data is empty, the row counts or indices do not match, or missing values are found.
        """
        validate_training_data(x, y)
        rows_n: int = len(x)
        self.classes_ = np.unique(y)
        self.estimators_ = [None] * self.n_estimators

        data = None
        if self.tree_approach == "c_fast":
            data = encode_dataset(x, y)                          # encode only one time
            decision_tree_module._load_library()                 # load the library before the threads start

        def train_one(i: int) -> None:
            rows = self._bootstrap_rows(i, rows_n)
            tree = DecisionTreeClassifier(
                criterion=self.criterion, max_depth=self.max_depth, random_state=self.random_state + 2 * i + 1,
                approach=self.tree_approach, max_features=self.max_features, min_samples_split=self.min_samples_split,
            )
            if data is not None:
                tree.fit_encoded(data, rows)                     # no copy, the tree gets only row numbers
            else:
                tree.fit(x.iloc[rows].reset_index(drop=True), y.iloc[rows].reset_index(drop=True))
            self.estimators_[i] = tree

        run_tasks(train_one, self.n_estimators, self.n_threads, self.approach)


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
        if not isinstance(x, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        return majority_vote(self._predict_all(x))


class RandomForestRegressor(_RandomForest):
    """Random forest for regression, the average of the trees."""

    def __init__(self, n_estimators: int = 100, max_depth: int = 8, min_samples_split: int = 2, min_samples_leaf: int = 1,
                 max_features: int | float | str | None = 0.33, bootstrap: bool = True, random_state: int = 29,
                 approach: str = "python", n_threads: int = 1) -> None:
        """``max_features`` is a third of the features by default, the usual choice for regression."""
        super().__init__(n_estimators, max_depth, min_samples_split, max_features, bootstrap, random_state, approach, n_threads)
        self.min_samples_leaf : int= min_samples_leaf

    @property
    def min_samples_leaf(self)->int:
        return self._min_samples_leaf

    @min_samples_leaf.setter
    def min_samples_leaf(self, min_samples_leaf:int)->None:
        if not isinstance(min_samples_leaf, int) or isinstance(min_samples_leaf, bool):
            raise TypeError("min_samples_leaf must be integer value.")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1.")
        self._min_samples_leaf :int = min_samples_leaf


    def fit(self, x: pd.DataFrame, y: pd.Series) -> None:
        """
        Train the trees, each one on its own bootstrap sample and with random features at every split.

        :param x: Training features (numeric), with one sample per row.
        :type x: pandas.DataFrame

        :param y: Numeric target of each row in ``x``.
        :type y: pandas.Series

        :returns: none. The trees are stored in ``self.estimators_``.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the input data is empty, the row counts or indices do not match, or missing values are found.
        """
        validate_training_data(x, y)
        rows_n: int = len(x)
        x_arr = x.to_numpy(dtype=float)                          # one conversion for all the trees
        y_arr = y.to_numpy(dtype=float)
        self.n_features_ = x_arr.shape[1]
        self.estimators_ = [None] * self.n_estimators

        def train_one(i: int) -> None:
            rows = self._bootstrap_rows(i, rows_n)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf, max_features=self.max_features,
                random_state=self.random_state + 2 * i + 1,
            )
            tree.fit(x_arr[rows], y_arr[rows])
            self.estimators_[i] = tree

        run_tasks(train_one, self.n_estimators, self.n_threads, self.approach)


    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """
        Predict the target value for each row in ``x``.

        :param x: Samples to predict.
        :type x: pandas.DataFrame

        :returns: The average prediction of the trees for each row.
        :rtype: numpy.ndarray

        :raises TypeError: If ``x`` is not a pandas DataFrame.
        :raises ValueError: If the model has not been fitted.
        """
        if not isinstance(x, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        return self._predict_all(x.to_numpy(dtype=float)).mean(axis=0)
