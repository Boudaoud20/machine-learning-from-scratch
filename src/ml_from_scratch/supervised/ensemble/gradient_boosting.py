import numpy as np
import pandas as pd

from ml_from_scratch.supervised.ensemble._utils import check_positive_int, check_seed, validate_training_data
from ml_from_scratch.supervised.regression.decision_tree import DecisionTreeRegressor


class _GradientBoosting:
    """
    Base class of GradientBoostingRegressor and GradientBoostingClassifier.

    Start with a constant. Every new tree learns the error (the residual) of the model so far and is added
    with a small weight (learning_rate):  F_m = F_(m-1) + learning_rate * tree_m
    """
    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1, max_depth: int = 3,
                 min_samples_split: int = 2, min_samples_leaf: int = 1, subsample: float = 1.0,
                 random_state: int = 29) -> None:
        """
        :param n_estimators: Number of trees (boosting rounds).
        :param learning_rate: How much each tree is allowed to change the prediction. Small values need more trees.
        :param max_depth: Depth of every tree. Shallow trees are the weak learners.
        :param subsample: Fraction of the rows (drawn without replacement) used for each tree. 1.0 uses all the rows.
        :param random_state: Seed of the row sampling.
        """
        self.n_estimators : int= n_estimators
        self.learning_rate : float= learning_rate
        self.max_depth : int= max_depth
        self.min_samples_split : int= min_samples_split
        self.min_samples_leaf : int= min_samples_leaf
        self.subsample : float= subsample
        self.random_state : int= random_state

    @property
    def n_estimators(self)->int:
        return self._n_estimators

    @n_estimators.setter
    def n_estimators(self, n_estimators:int)->None:
        self._n_estimators :int = check_positive_int("n_estimators", n_estimators)

    @property
    def learning_rate(self) -> float:
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value: float) -> None:
        if not isinstance(value, (float, int)) or isinstance(value, bool):
            raise TypeError("Learning rate must be a float or int.")
        if value <= 0:
            raise ValueError("Learning rate must be positive.")
        self._learning_rate = value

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
    def min_samples_leaf(self)->int:
        return self._min_samples_leaf

    @min_samples_leaf.setter
    def min_samples_leaf(self, min_samples_leaf:int)->None:
        self._min_samples_leaf :int = check_positive_int("min_samples_leaf", min_samples_leaf)

    @property
    def subsample(self)->float:
        return self._subsample

    @subsample.setter
    def subsample(self, subsample:float)->None:
        if not isinstance(subsample, (float, int)) or isinstance(subsample, bool):
            raise TypeError("subsample must be a float.")
        if not 0 < subsample <= 1:
            raise ValueError("subsample must be in the interval (0, 1].")
        self._subsample :float = subsample

    @property
    def random_state(self)->int:
        return self._random_state

    @random_state.setter
    def random_state(self, random_state:int)->None:
        self._random_state :int = check_seed(random_state)


    def _new_tree(self) -> DecisionTreeRegressor:
        return DecisionTreeRegressor(max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                                     min_samples_leaf=self.min_samples_leaf)

    def _rows_of_round(self, rng: np.random.Generator, rows_n: int) -> np.ndarray:
        if self.subsample == 1:
            return np.arange(rows_n)
        return np.sort(rng.choice(rows_n, size=max(1, int(self.subsample * rows_n)), replace=False))

    def _raw_score(self, x: pd.DataFrame) -> np.ndarray:
        """F(x), the start value plus the trees."""
        if not isinstance(x, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if not hasattr(self, "estimators_"):
            raise ValueError("The model must be fitted before prediction.")
        x_arr = x.to_numpy(dtype=float)
        score = np.full(len(x), self.init_)
        for tree in self.estimators_:
            score += self.learning_rate * tree.predict(x_arr)
        return score


class GradientBoostingRegressor(_GradientBoosting):
    """Gradient boosting for regression with the squared error, every tree learns y - F(x)."""

    def fit(self, x: pd.DataFrame, y: pd.Series) -> None:
        """
        Add the trees one after the other.

        :param x: Training features (numeric), with one sample per row.
        :type x: pandas.DataFrame

        :param y: Numeric target of each row in ``x``.
        :type y: pandas.Series

        :returns: none. The trees are stored in ``self.estimators_``, the starting value in ``self.init_``.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the input data is empty, the row counts or indices do not match, or missing values are found.
        """
        validate_training_data(x, y)
        x_arr = x.to_numpy(dtype=float)
        y_arr = y.to_numpy(dtype=float)
        rng = np.random.default_rng(self.random_state)

        self.init_ :float = float(y_arr.mean())                  # F_0, the mean
        score = np.full(len(y_arr), self.init_)
        self.estimators_ = []
        for _ in range(self.n_estimators):
            residual = y_arr - score                             # error of the model
            rows = self._rows_of_round(rng, len(y_arr))
            tree = self._new_tree()
            tree.fit(x_arr[rows], residual[rows])
            score += self.learning_rate * tree.predict(x_arr)
            self.estimators_.append(tree)


    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """
        Predict the target value for each row in ``x``.

        :param x: Samples to predict.
        :type x: pandas.DataFrame

        :returns: One predicted value per row.
        :rtype: numpy.ndarray

        :raises TypeError: If ``x`` is not a pandas DataFrame.
        :raises ValueError: If the model has not been fitted.
        """
        return self._raw_score(x)


class GradientBoostingClassifier(_GradientBoosting):
    """
    Gradient boosting for two classes with the logistic loss.

    The probability of the second class is sigmoid(F(x)) and every tree learns y - probability.
    The value of every leaf is then replaced by a newton step (sum of residuals / sum of p * (1 - p)).
    """

    def fit(self, x: pd.DataFrame, y: pd.Series) -> None:
        """
        Add the trees one after the other.

        :param x: Training features (numeric), with one sample per row.
        :type x: pandas.DataFrame

        :param y: Class label of each row in ``x`` (exactly two different classes).
        :type y: pandas.Series

        :returns: none. The trees are stored in ``self.estimators_``, the starting score in ``self.init_``.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the data is invalid or there are not exactly two classes.
        """
        validate_training_data(x, y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("GradientBoostingClassifier needs exactly two classes.")

        x_arr = x.to_numpy(dtype=float)
        target = (y.to_numpy() == self.classes_[1]).astype(float)           # 1 for the second class, 0 for the first
        rng = np.random.default_rng(self.random_state)

        share = np.clip(target.mean(), 1e-6, 1 - 1e-6)
        self.init_ :float = float(np.log(share / (1 - share)))               # F_0, the log-odds
        score = np.full(len(target), self.init_)
        self.estimators_ = []
        for _ in range(self.n_estimators):
            probability = self._sigmoid(score)
            residual = target - probability
            rows = self._rows_of_round(rng, len(target))

            tree = self._new_tree()
            tree.fit(x_arr[rows], residual[rows])

            # newton step in every leaf
            leaf = tree.apply(x_arr[rows])
            top = np.bincount(leaf, weights=residual[rows], minlength=len(tree.value_))
            bottom = np.bincount(leaf, weights=(probability * (1 - probability))[rows], minlength=len(tree.value_))
            used = np.unique(leaf)
            tree.value_[used] = top[used] / np.maximum(bottom[used], 1e-12)

            score += self.learning_rate * tree.predict(x_arr)
            self.estimators_.append(tree)


    def predict(self, x: pd.DataFrame, return_score: bool = False) -> np.ndarray:
        """
        Predict the class label for each row in ``x``.

        :param x: Samples to classify.
        :type x: pandas.DataFrame

        :param return_score: Return the probability of the second class (``classes_[1]``) instead of the label.
        :type return_score: bool

        :returns: The predicted labels, or the probabilities.
        :rtype: numpy.ndarray

        :raises TypeError: If ``x`` is not a pandas DataFrame.
        :raises ValueError: If the model has not been fitted.
        """
        probability = self._sigmoid(self._raw_score(x))
        if return_score:
            return probability
        return np.where(probability >= 0.5, self.classes_[1], self.classes_[0])

    @staticmethod
    def _sigmoid(score: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(score, -35, 35)))                   # clip, no overflow
