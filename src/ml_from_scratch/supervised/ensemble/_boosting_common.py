"""What XGBoost and LightGBM have in common: the loop that adds the trees, the losses and the tree storage."""
import numpy as np
import pandas as pd

from ml_from_scratch.supervised.ensemble._utils import (
    check_fraction, check_not_negative, check_positive_float, check_positive_int, check_seed, validate_training_data,
)


class GradientTree:
    """
    One tree of a boosting model. The tree is stored in flat arrays, one entry per node.
    ``feature_`` is -1 for a leaf and ``value_`` is the weight of the leaf.
    """
    def __init__(self, feature: list, threshold: list, left: list, right: list, value: list) -> None:
        self.feature_ = np.asarray(feature, dtype=np.int64)
        self.threshold_ = np.asarray(threshold, dtype=float)
        self.left_ = np.asarray(left, dtype=np.int64)
        self.right_ = np.asarray(right, dtype=np.int64)
        self.value_ = np.asarray(value, dtype=float)

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Number of the leaf where each row ends."""
        node = np.zeros(x.shape[0], dtype=np.int64)               # all rows start at the root
        while True:
            feature = self.feature_[node]
            inside = np.flatnonzero(feature >= 0)                 # rows not in a leaf yet
            if inside.size == 0:
                return node
            at = node[inside]
            go_left = x[inside, feature[inside]] <= self.threshold_[at]
            node[inside] = np.where(go_left, self.left_[at], self.right_[at])

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Weight of the leaf where each row ends."""
        return self.value_[self.apply(x)]

    @property
    def depth(self) -> int:
        """Number of splits on the longest path from the root to a leaf."""
        deepest, stack = 0, [(0, 0)]
        while stack:
            node, level = stack.pop()
            deepest = max(deepest, level)
            if self.feature_[node] >= 0:
                stack += [(self.left_[node], level + 1), (self.right_[node], level + 1)]
        return deepest

    @property
    def n_leaves(self) -> int:
        return int((self.feature_ < 0).sum())


def compact_tree(feature: list, threshold: list, left: list, right: list, value: list) -> tuple:
    """
    Copy the nodes that can be reached from the root and number them again.
    After pruning, the children of a node that became a leaf are still in the lists but nobody reaches them.
    """
    order, stack = [], [0]
    while stack:
        node = stack.pop()
        order.append(node)
        if feature[node] >= 0:
            stack += [right[node], left[node]]                     # left child first
    new_id = {old: new for new, old in enumerate(order)}
    return (
        [feature[old] for old in order],
        [threshold[old] for old in order],
        [new_id[left[old]] if feature[old] >= 0 else -1 for old in order],
        [new_id[right[old]] if feature[old] >= 0 else -1 for old in order],
        [value[old] for old in order],
    )


def sigmoid(score: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(score, -35, 35)))           # clip, no overflow


class _BoostedModel:
    """
    Boosting with a newton step and a penalty on the leaf weights.

    For every row we know the first derivative g and the second derivative h of the loss. The weight of a leaf
    is -G / (H + lambda), where G and H are the sums of g and h of its rows, and lambda (reg_lambda) is the
    L2 penalty. XGBoost and LightGBM only differ in the way they grow a tree (_grow_tree).
    """
    def __init__(self, n_estimators: int, learning_rate: float, reg_lambda: float, subsample: float,
                 colsample_bytree: float, random_state: int) -> None:
        self.n_estimators : int= n_estimators
        self.learning_rate : float= learning_rate
        self.reg_lambda : float= reg_lambda
        self.subsample : float= subsample
        self.colsample_bytree : float= colsample_bytree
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
    def reg_lambda(self)->float:
        return self._reg_lambda

    @reg_lambda.setter
    def reg_lambda(self, value:float)->None:
        self._reg_lambda :float = check_not_negative("reg_lambda", value)

    @property
    def subsample(self)->float:
        return self._subsample

    @subsample.setter
    def subsample(self, value:float)->None:
        self._subsample :float = check_fraction("subsample", value)

    @property
    def colsample_bytree(self)->float:
        return self._colsample_bytree

    @colsample_bytree.setter
    def colsample_bytree(self, value:float)->None:
        self._colsample_bytree :float = check_fraction("colsample_bytree", value)

    @property
    def random_state(self)->int:
        return self._random_state

    @random_state.setter
    def random_state(self, random_state:int)->None:
        self._random_state :int = check_seed(random_state)


    def fit(self, x: pd.DataFrame, y: pd.Series) -> None:
        """
        Add the trees one after the other.

        :param x: Training features (numeric), with one sample per row.
        :type x: pandas.DataFrame

        :param y: Target of each row in ``x``.
        :type y: pandas.Series

        :returns: none. The trees are stored in ``self.estimators_`` and the starting score in ``self.init_``.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the input data is invalid (empty, different lengths, missing values, wrong classes).
        """
        validate_training_data(x, y)
        x_arr = np.ascontiguousarray(x.to_numpy(dtype=float))
        target = self._prepare_target(y)
        data = self._prepare_data(x_arr)
        rng = np.random.default_rng(self.random_state)

        self.n_features_ :int = x_arr.shape[1]
        self.init_ :float = self._start_score(target)
        score = np.full(len(target), self.init_)
        self.estimators_ = []
        for _ in range(self.n_estimators):
            g, h = self._gradients(score, target)
            rows = self._pick(rng, len(target), self.subsample)
            features = self._pick(rng, x_arr.shape[1], self.colsample_bytree)
            tree = self._grow_tree(data, g, h, rows, features)
            score += self.learning_rate * tree.predict(x_arr)
            self.estimators_.append(tree)

    @staticmethod
    def _pick(rng: np.random.Generator, n: int, fraction: float) -> np.ndarray:
        """Row numbers (or feature numbers) used by one tree: all of them, or a random part."""
        if fraction == 1:
            return np.arange(n, dtype=np.int32)
        return np.sort(rng.choice(n, size=max(1, int(fraction * n)), replace=False)).astype(np.int32)

    def _raw_score(self, x: pd.DataFrame) -> np.ndarray:
        if not isinstance(x, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if not hasattr(self, "estimators_"):
            raise ValueError("The model must be fitted before prediction.")
        x_arr = np.ascontiguousarray(x.to_numpy(dtype=float))
        if x_arr.shape[1] != self.n_features_:
            raise ValueError("Input features do not match the number of features of the training data.")
        score = np.full(len(x_arr), self.init_)
        for tree in self.estimators_:
            score += self.learning_rate * tree.predict(x_arr)
        return score

    def _prepare_data(self, x_arr: np.ndarray):
        return x_arr

    def _grow_tree(self, data, g: np.ndarray, h: np.ndarray, rows: np.ndarray, features: np.ndarray) -> GradientTree:
        raise NotImplementedError


class RegressionLoss:
    """Squared error:  g = prediction - target,  h = 1."""

    def _prepare_target(self, y: pd.Series) -> np.ndarray:
        return y.to_numpy(dtype=float)

    def _start_score(self, target: np.ndarray) -> float:
        return float(target.mean())

    def _gradients(self, score: np.ndarray, target: np.ndarray):
        return score - target, np.ones(len(target))

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """
        Predict the target value for each row in ``x``.

        :param x: Samples to predict.
        :type x: pandas.DataFrame

        :returns: One predicted value per row.
        :rtype: numpy.ndarray

        :raises TypeError: If ``x`` is not a pandas DataFrame.
        :raises ValueError: If the model has not been fitted or the number of features is wrong.
        """
        return self._raw_score(x)


class ClassificationLoss:
    """Logistic loss for two classes:  g = p - target,  h = p * (1 - p),  with p = sigmoid(score)."""

    def _prepare_target(self, y: pd.Series) -> np.ndarray:
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError(f"{type(self).__name__} needs exactly two classes.")
        return (y.to_numpy() == self.classes_[1]).astype(float)       # 1 for the second class, 0 for the first

    def _start_score(self, target: np.ndarray) -> float:
        share = np.clip(target.mean(), 1e-6, 1 - 1e-6)
        return float(np.log(share / (1 - share)))                    # log-odds of the second class

    def _gradients(self, score: np.ndarray, target: np.ndarray):
        p = sigmoid(score)
        return p - target, np.maximum(p * (1 - p), 1e-16)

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
        :raises ValueError: If the model has not been fitted or the number of features is wrong.
        """
        probability = sigmoid(self._raw_score(x))
        if return_score:
            return probability
        return np.where(probability >= 0.5, self.classes_[1], self.classes_[0])
