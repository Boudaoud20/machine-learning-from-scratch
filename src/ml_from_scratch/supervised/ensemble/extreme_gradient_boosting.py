import numpy as np

from ml_from_scratch.c_backend import boosting_kernel
from ml_from_scratch.supervised.ensemble._boosting_common import (
    ClassificationLoss, GradientTree, RegressionLoss, _BoostedModel, compact_tree,
)
from ml_from_scratch.supervised.ensemble._utils import check_approach, check_not_negative, check_positive_int


class _XGBoost(_BoostedModel):
    """
    XGBoost: gradient boosting with a regularized objective.

    Differences with the plain gradient boosting of this library:
      - the second derivative is used too (newton step), the weight of a leaf is -G / (H + lambda)
      - reg_lambda (L2 penalty), gamma (a split must gain more than this) and min_child_weight keep the trees simple
      - subsample and colsample_bytree: every tree uses a part of the rows and of the features
      - the split search of every feature is independent, so it runs in parallel (approach="c", OpenMP)

    The gain of a split is GL^2/(HL+lambda) + GR^2/(HR+lambda) - G^2/(H+lambda), like the xgboost library
    (the paper has a factor 1/2). The tree grows until max_depth. Then every split that has two leaves under it
    and a gain smaller than gamma is removed (pruning from the bottom).
    """
    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.3, max_depth: int = 6, reg_lambda: float = 1.0,
                 gamma: float = 0.0, min_child_weight: float = 1.0, subsample: float = 1.0, colsample_bytree: float = 1.0,
                 random_state: int = 29, approach: str = "python", n_threads: int = 1, parallel_threshold: int = 20000) -> None:
        """
        :param max_depth: Maximum depth of every tree.
        :param gamma: Minimum gain that a split must have.
        :param min_child_weight: Minimum sum of h in a child (for the squared error h is 1, so it is a number of rows).
        :param approach: ``"python"`` (NumPy) or ``"c"`` (the split search runs in C with OpenMP).
        :param n_threads: Threads of the OpenMP loop over the features.
        :param parallel_threshold: A node goes parallel only if (rows) x (features) is at least this value.
        """
        super().__init__(n_estimators, learning_rate, reg_lambda, subsample, colsample_bytree, random_state)
        self.max_depth : int= max_depth
        self.gamma : float= gamma
        self.min_child_weight : float= min_child_weight
        self.approach : str= approach
        self.n_threads : int= n_threads
        self.parallel_threshold : int= parallel_threshold

    @property
    def max_depth(self)->int:
        return self._max_depth

    @max_depth.setter
    def max_depth(self, max_depth:int)->None:
        self._max_depth :int = check_positive_int("max_depth", max_depth)

    @property
    def gamma(self)->float:
        return self._gamma

    @gamma.setter
    def gamma(self, value:float)->None:
        self._gamma :float = check_not_negative("gamma", value)

    @property
    def min_child_weight(self)->float:
        return self._min_child_weight

    @min_child_weight.setter
    def min_child_weight(self, value:float)->None:
        self._min_child_weight :float = check_not_negative("min_child_weight", value)

    @property
    def approach(self)->str:
        if self._approach == "threads":
            return "c"
        return self._approach

    @approach.setter
    def approach(self, approach:str)->None:
        if not isinstance(approach, str):
            raise TypeError("You need to enter string value as approach.")
        if approach not in ["python", "c"]:
            raise ValueError('approach must be "python" or "c".')
        self._approach :str = approach

    @property
    def n_threads(self)->int:
        return self._n_threads

    @n_threads.setter
    def n_threads(self, n_threads:int)->None:
        self._n_threads :int = check_positive_int("n_threads", n_threads)

    @property
    def parallel_threshold(self)->int:
        return self._parallel_threshold

    @parallel_threshold.setter
    def parallel_threshold(self, value:int)->None:
        self._parallel_threshold :int = check_not_negative("parallel_threshold", value)


    def _grow_tree(self, data: np.ndarray, g: np.ndarray, h: np.ndarray, rows: np.ndarray, features: np.ndarray) -> GradientTree:
        """Grow one tree. rows and features are the ones that this tree may use."""
        feature_list, threshold_list, left_list, right_list, value_list, gain_list = [], [], [], [], [], []

        def grow(node_rows: np.ndarray, depth: int) -> int:
            node = len(value_list)
            G, H = g[node_rows].sum(), h[node_rows].sum()
            feature_list.append(-1)
            threshold_list.append(0.0)
            left_list.append(-1)
            right_list.append(-1)
            gain_list.append(0.0)
            value_list.append(-G / (H + self.reg_lambda))          # weight of the leaf

            if depth >= self.max_depth or len(node_rows) < 2:
                return node
            split = self._best_split(data, g, h, node_rows, features)
            if split is None:
                return node                                        # no good split

            feature, threshold, gain = split
            goes_left = data[node_rows, feature] <= threshold
            feature_list[node] = feature
            threshold_list[node] = threshold
            gain_list[node] = gain
            left_list[node] = grow(node_rows[goes_left], depth + 1)
            right_list[node] = grow(node_rows[~goes_left], depth + 1)
            return node

        def prune(node: int) -> None:
            # from the bottom, a split with two leaves under it goes away if its gain is smaller than gamma
            if feature_list[node] < 0:
                return
            prune(left_list[node])
            prune(right_list[node])
            both_leaves = feature_list[left_list[node]] < 0 and feature_list[right_list[node]] < 0
            if both_leaves and gain_list[node] < self.gamma:
                feature_list[node], left_list[node], right_list[node] = -1, -1, -1

        grow(rows, 0)
        tree = (feature_list, threshold_list, left_list, right_list, value_list)
        if self.gamma > 0:
            prune(0)
            tree = compact_tree(*tree)                             # drop the nodes under the pruned splits
        return GradientTree(*tree)


    def _best_split(self, data: np.ndarray, g: np.ndarray, h: np.ndarray, rows: np.ndarray, features: np.ndarray):
        """``(feature, threshold, gain)`` of the best split, or ``None`` if no split has a gain bigger than zero."""
        if self.approach == "c":
            gains, thresholds = boosting_kernel.exact_best_splits(
                data, g, h, rows, features, self.reg_lambda, 0.0, self.min_child_weight,
                self.n_threads, self.parallel_threshold,
            )
        else:
            gains, thresholds = self._search_in_python(data, g, h, rows, features)

        # first feature with (almost) the biggest gain. Equal splits have equal gains up to rounding,
        # and the rounding must not decide
        top = gains.max()
        best = int(np.flatnonzero(gains >= top - 1e-12 * max(1.0, abs(top)))[0])
        G, H = g[rows].sum(), h[rows].sum()
        if gains[best] <= 1e-6 + 1e-12 * G * G / (H + self.reg_lambda):    # only rounding noise
            return None
        return int(features[best]), float(thresholds[best]), float(gains[best])


    def _search_in_python(self, data: np.ndarray, g: np.ndarray, h: np.ndarray, rows: np.ndarray, features: np.ndarray):
        """Same as the C kernel: sort the rows by the feature, then cumulative sums give all the cuts."""
        g_rows, h_rows = g[rows], h[rows]
        G, H = g_rows.sum(), h_rows.sum()
        parent = G * G / (H + self.reg_lambda)

        gains = np.full(len(features), -1e300)
        thresholds = np.zeros(len(features))
        for c, feature in enumerate(features):
            values = data[rows, feature]
            order = np.argsort(values, kind="stable")
            sorted_values = values[order]
            GL = np.cumsum(g_rows[order])[:-1]
            HL = np.cumsum(h_rows[order])[:-1]
            GR, HR = G - GL, H - HL

            # the cut needs two different values and enough weight in both children
            valid = (sorted_values[:-1] < sorted_values[1:]) & (HL >= self.min_child_weight) & (HR >= self.min_child_weight)
            if not valid.any():
                continue
            gain = GL * GL / (HL + self.reg_lambda) + GR * GR / (HR + self.reg_lambda) - parent
            gain = np.where(valid, gain, -1e300)
            top = gain.max()
            i = int(np.flatnonzero(gain >= top - 1e-12 * max(1.0, abs(top)))[0])     # first cut with (almost) the biggest gain
            threshold = (sorted_values[i] + sorted_values[i + 1]) / 2
            if threshold >= sorted_values[i + 1]:                  # neighbours in floating point
                threshold = sorted_values[i]
            gains[c], thresholds[c] = gain[i], threshold
        return gains, thresholds


class XGBoostRegressor(RegressionLoss, _XGBoost):
    """XGBoost for regression (squared error)."""


class XGBoostClassifier(ClassificationLoss, _XGBoost):
    """XGBoost for two classes (logistic loss). ``predict(x, return_score=True)`` gives the probabilities."""
