from types import SimpleNamespace

import numpy as np

from ml_from_scratch.supervised.ensemble._boosting_common import (
    ClassificationLoss, GradientTree, RegressionLoss, _BoostedModel,
)
from ml_from_scratch.supervised.ensemble._utils import check_not_negative, check_positive_int


class _Leaf:
    """A leaf that can still be split: its rows, the sums G and H, its histograms and its best split."""
    __slots__ = ("node", "rows", "G", "H", "depth", "histogram", "split")

    def __init__(self, node: int, rows: np.ndarray, G: float, H: float, depth: int, histogram: tuple) -> None:
        self.node, self.rows, self.G, self.H, self.depth, self.histogram = node, rows, G, H, depth, histogram
        self.split = None                                        # (gain, feature position, bin) once it is computed


class _LightGBM(_BoostedModel):
    """
    LightGBM: fast boosting with two ideas.

      1. histograms: every feature is cut one time into at most max_bin bins, and a split is searched between
         bins, using the sums of g, h and the number of rows of every bin. No sorting is needed, and the
         histogram of one child is the histogram of the parent minus the one of the other child.
      2. leaf-wise growth: at every step the leaf with the biggest gain is split, wherever it is in the tree.
         The tree can become deep and thin, so its size is limited with num_leaves (and min_child_samples).

    The weight of a leaf and the gain are the same as in XGBoost.
    """
    min_child_hessian = 1e-3                                     # same small limit as lightgbm

    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1, num_leaves: int = 31, max_depth: int | None = None,
                 min_child_samples: int = 20, reg_lambda: float = 0.0, min_split_gain: float = 0.0, max_bin: int = 255,
                 subsample: float = 1.0, colsample_bytree: float = 1.0, random_state: int = 29) -> None:
        """
        :param num_leaves: Maximum number of leaves of a tree.
        :param max_depth: Maximum depth of a tree (``None`` means no limit).
        :param min_child_samples: A leaf must have at least this number of rows.
        :param min_split_gain: A split must gain more than this.
        :param max_bin: Maximum number of bins of a feature.
        """
        super().__init__(n_estimators, learning_rate, reg_lambda, subsample, colsample_bytree, random_state)
        self.num_leaves : int= num_leaves
        self.max_depth : int | None= max_depth
        self.min_child_samples : int= min_child_samples
        self.min_split_gain : float= min_split_gain
        self.max_bin : int= max_bin

    @property
    def num_leaves(self)->int:
        return self._num_leaves

    @num_leaves.setter
    def num_leaves(self, value:int)->None:
        value = check_positive_int("num_leaves", value)
        if value < 2:
            raise ValueError("num_leaves must be at least 2.")
        self._num_leaves :int = value

    @property
    def max_depth(self)->int | None:
        return self._max_depth

    @max_depth.setter
    def max_depth(self, value:int | None)->None:
        self._max_depth :int | None = None if value is None else check_positive_int("max_depth", value)

    @property
    def min_child_samples(self)->int:
        return self._min_child_samples

    @min_child_samples.setter
    def min_child_samples(self, value:int)->None:
        self._min_child_samples :int = check_positive_int("min_child_samples", value)

    @property
    def min_split_gain(self)->float:
        return self._min_split_gain

    @min_split_gain.setter
    def min_split_gain(self, value:float)->None:
        self._min_split_gain :float = check_not_negative("min_split_gain", value)

    @property
    def max_bin(self)->int:
        return self._max_bin

    @max_bin.setter
    def max_bin(self, value:int)->None:
        value = check_positive_int("max_bin", value)
        if value < 2 or value > 65535:
            raise ValueError("max_bin must be between 2 and 65535.")
        self._max_bin :int = value


    def _prepare_data(self, x_arr: np.ndarray) -> SimpleNamespace:
        """
        Cut every feature into bins, one time.

        codes[i, j] is the bin of row i for the feature j. A value x goes to the bin b if edges[j][b-1] < x <= edges[j][b].
        """
        codes = np.empty(x_arr.shape, dtype=np.uint16)
        edges = []
        for j in range(x_arr.shape[1]):
            column = x_arr[:, j]
            values = np.unique(column)
            if len(values) <= self.max_bin:
                cuts = (values[:-1] + values[1:]) / 2            # one bin for every value
            else:
                # same number of rows in every bin: quantiles, moved to the middle of
                # two neighbour values, so a cut never falls on a value
                quantiles = np.quantile(column, np.linspace(0, 1, self.max_bin + 1)[1:-1])
                below = np.clip(np.searchsorted(values, quantiles, side="right") - 1, 0, len(values) - 2)
                cuts = np.unique((values[below] + values[below + 1]) / 2)
            edges.append(cuts)
            codes[:, j] = np.searchsorted(cuts, column, side="left")
        n_bins = np.array([len(cuts) + 1 for cuts in edges])
        return SimpleNamespace(codes=codes, edges=edges, n_bins=n_bins, max_bins=int(n_bins.max()))


    def _histogram(self, data: SimpleNamespace, g: np.ndarray, h: np.ndarray, rows: np.ndarray, features: np.ndarray) -> tuple:
        """For every candidate feature and every bin: the sum of g, the sum of h and the number of rows."""
        size = (len(features), data.max_bins)
        hist_g, hist_h, hist_n = np.zeros(size), np.zeros(size), np.zeros(size)
        codes = data.codes[rows][:, features].astype(np.intp)
        g_rows, h_rows = g[rows], h[rows]
        for i in range(len(features)):
            hist_g[i] = np.bincount(codes[:, i], weights=g_rows, minlength=data.max_bins)
            hist_h[i] = np.bincount(codes[:, i], weights=h_rows, minlength=data.max_bins)
            hist_n[i] = np.bincount(codes[:, i], minlength=data.max_bins)
        return hist_g, hist_h, hist_n


    def _best_split(self, leaf: _Leaf) -> None:
        """Look at every cut of every feature at once (cumulative sums of the histograms) and keep the best one."""
        hist_g, hist_h, hist_n = leaf.histogram
        n_rows = hist_n[0].sum()
        left_g, left_h, left_n = np.cumsum(hist_g, axis=1), np.cumsum(hist_h, axis=1), np.cumsum(hist_n, axis=1)
        right_g, right_h, right_n = leaf.G - left_g, leaf.H - left_h, n_rows - left_n

        valid = ((left_n >= self.min_child_samples) & (right_n >= self.min_child_samples)
                 & (left_h >= self.min_child_hessian) & (right_h >= self.min_child_hessian))
        parent = leaf.G * leaf.G / (leaf.H + self.reg_lambda)
        with np.errstate(divide="ignore", invalid="ignore"):       # empty bins give 0 / 0, they are not valid anyway
            gain = left_g ** 2 / (left_h + self.reg_lambda) + right_g ** 2 / (right_h + self.reg_lambda) - parent
        gain = np.where(valid, gain, -np.inf)

        best = int(gain.argmax())                                # first maximum
        position, cut = divmod(best, gain.shape[1])
        noise = 1e-12 * parent                                   # a constant leaf must not split because of rounding
        best_gain = float(gain[position, cut])
        leaf.split = (best_gain, position, cut) if best_gain > self.min_split_gain + noise + 1e-12 else None


    def _grow_tree(self, data: SimpleNamespace, g: np.ndarray, h: np.ndarray, rows: np.ndarray, features: np.ndarray) -> GradientTree:
        """Grow one tree leaf by leaf: always split the leaf with the biggest gain, until there are num_leaves leaves."""
        feature_list, threshold_list, left_list, right_list, value_list = [], [], [], [], []

        def new_node(G: float, H: float) -> int:
            feature_list.append(-1)
            threshold_list.append(0.0)
            left_list.append(-1)
            right_list.append(-1)
            value_list.append(-G / (H + self.reg_lambda))          # weight of the leaf
            return len(value_list) - 1

        def new_leaf(rows_of_leaf: np.ndarray, depth: int, histogram: tuple) -> _Leaf:
            G, H = g[rows_of_leaf].sum(), h[rows_of_leaf].sum()
            leaf = _Leaf(new_node(G, H), rows_of_leaf, G, H, depth, histogram)
            if self.max_depth is None or depth < self.max_depth:
                self._best_split(leaf)
            return leaf

        leaves = [new_leaf(rows, 0, self._histogram(data, g, h, rows, features))]
        while len(leaves) < self.num_leaves:
            splittable = [leaf for leaf in leaves if leaf.split is not None]
            if not splittable:
                break
            leaf = max(splittable, key=lambda candidate: candidate.split[0])     # the biggest gain in the whole tree
            _, position, cut = leaf.split
            feature = int(features[position])

            goes_left = data.codes[leaf.rows, feature] <= cut
            left_rows, right_rows = leaf.rows[goes_left], leaf.rows[~goes_left]

            # histogram of the bigger child = histogram of the parent - histogram of the smaller child
            if len(left_rows) <= len(right_rows):
                small = self._histogram(data, g, h, left_rows, features)
                big = tuple(parent - part for parent, part in zip(leaf.histogram, small))
                left_hist, right_hist = small, big
            else:
                small = self._histogram(data, g, h, right_rows, features)
                big = tuple(parent - part for parent, part in zip(leaf.histogram, small))
                left_hist, right_hist = big, small

            left, right = new_leaf(left_rows, leaf.depth + 1, left_hist), new_leaf(right_rows, leaf.depth + 1, right_hist)
            feature_list[leaf.node] = feature
            threshold_list[leaf.node] = float(data.edges[feature][cut])      # x <= edge  is the same as  bin <= cut
            left_list[leaf.node], right_list[leaf.node] = left.node, right.node
            leaves.remove(leaf)
            leaves.extend([left, right])
            leaf.histogram = None                                # not needed any more

        return GradientTree(feature_list, threshold_list, left_list, right_list, value_list)


class LightGBMRegressor(RegressionLoss, _LightGBM):
    """LightGBM for regression (squared error)."""


class LightGBMClassifier(ClassificationLoss, _LightGBM):
    """LightGBM for two classes (logistic loss). ``predict(x, return_score=True)`` gives the probabilities."""
