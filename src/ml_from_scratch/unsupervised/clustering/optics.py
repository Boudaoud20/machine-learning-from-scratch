import numpy as np
import pandas as pd

from ml_from_scratch.distances.functions import pairwise_distances
from ml_from_scratch.supervised.ensemble._utils import check_positive_int
from ml_from_scratch.unsupervised.clustering._utils import check_eps, check_metric, check_order, validate_features


class OPTICS:
    """
    OPTICS: DBSCAN that does not commit to one ``eps``. It visits the rows in an order such that close rows are next to each other,
    and it records for every row its reachability distance. The reachability plot (the reachability of the rows in this order)
    shows the clusters as valleys, even when their densities are different. A cut of the plot at a height ``eps`` gives the
    clusters of DBSCAN for this ``eps``, and the cut can be changed without a new fit (``extract_dbscan``).

    The core distance of a row is the distance to its ``min_samples``-th nearest neighbor (the row itself is the first one).
    The reachability distance of q from p is max(core distance of p, distance(p, q)). Scale the features first.
    """
    def __init__(self, min_samples: int = 5, max_eps: float = np.inf, metric: str = "euclidean", p: float = 2,
                 cluster_eps: float = 0.5) -> None:
        """
        :param min_samples: Rows (the row itself included) needed to be a core point.
        :param max_eps: The biggest neighborhood radius used. Infinity is fine, a smaller value is only for the time.
        :param metric: Distance between the rows, see ``pairwise_distances``.
        :param p: Order of the Minkowski distance (only used when metric is ``"minkowski"``).
        :param cluster_eps: Height of the cut of the reachability plot that gives ``labels_`` (at most ``max_eps``).
        """
        self.min_samples: int = min_samples
        self.max_eps: float = max_eps
        self.metric: str = metric
        self.p: float = p
        self.cluster_eps: float = cluster_eps

    @property
    def min_samples(self) -> int:
        return self._min_samples

    @min_samples.setter
    def min_samples(self, min_samples: int) -> None:
        self._min_samples: int = check_positive_int("min_samples", min_samples)

    @property
    def max_eps(self) -> float:
        return self._max_eps

    @max_eps.setter
    def max_eps(self, max_eps: float) -> None:
        self._max_eps: float = check_eps("max_eps", max_eps)

    @property
    def metric(self) -> str:
        return self._metric

    @metric.setter
    def metric(self, metric: str) -> None:
        self._metric: str = check_metric(metric)

    @property
    def p(self) -> float:
        return self._p

    @p.setter
    def p(self, p: float) -> None:
        self._p: float = check_order(p)

    @property
    def cluster_eps(self) -> float:
        return self._cluster_eps

    @cluster_eps.setter
    def cluster_eps(self, cluster_eps: float) -> None:
        self._cluster_eps: float = check_eps("cluster_eps", cluster_eps)

    def fit(self, x: pd.DataFrame) -> None:
        """
        Order the rows and compute the reachability distances.

        :param x: The data, one sample per row, numbers only.
        :type x: pandas.DataFrame

        :returns: none. ``self.ordering_`` is the order in which the rows are visited, ``self.reachability_`` and
                  ``self.core_distances_`` hold one value for each row (infinity when it is not defined, for example the
                  first row of every valley has no reachability). ``self.labels_`` is the cut at ``cluster_eps`` (-1 is noise).
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame.
        :raises ValueError: If the data is empty, not numeric or has missing values, or has fewer rows than ``min_samples``.
        :raises ValueError: If cluster_eps is bigger than max_eps.
        """
        data: np.ndarray = validate_features(x)
        rows_n: int = data.shape[0]
        if rows_n < self.min_samples:
            raise ValueError("x must have at least min_samples rows.")
        if self.cluster_eps > self.max_eps:
            raise ValueError("cluster_eps must not be bigger than max_eps.")

        distances: np.ndarray = pairwise_distances(data, metric=self.metric, p=self.p)
        core = np.sort(distances, axis=1)[:, self.min_samples - 1]
        core[core > self.max_eps] = np.inf                              # not a core point: its core distance is not defined

        reachability = np.full(rows_n, np.inf)
        processed = np.zeros(rows_n, dtype=bool)
        ordering = np.empty(rows_n, dtype=int)
        for position in range(rows_n):
            waiting = np.flatnonzero(~processed)
            point = waiting[np.argmin(reachability[waiting])]          # the row with the smallest reachability (the first row if none)
            processed[point] = True
            ordering[position] = point
            if np.isfinite(core[point]):
                neighbors = np.flatnonzero((distances[point] <= self.max_eps) & ~processed)
                new_reachability = np.maximum(core[point], distances[point, neighbors])
                better = new_reachability < reachability[neighbors]     # keep the smallest value found
                reachability[neighbors[better]] = new_reachability[better]

        self.ordering_: np.ndarray = ordering
        self.reachability_: np.ndarray = reachability
        self.core_distances_: np.ndarray = core
        self.labels_: np.ndarray = self.extract_dbscan(self.cluster_eps)

    def extract_dbscan(self, eps: float) -> np.ndarray:
        """
        Cut the reachability plot at the height ``eps``: the clusters that DBSCAN would find with this ``eps``.

        :param eps: Height of the cut, at most ``max_eps``.
        :type eps: float

        :returns: The cluster of each row (0, 1, ... in the order of the plot, -1 for noise).
        :rtype: numpy.ndarray

        :raises ValueError: If the model has not been fitted, or eps is not bigger than zero or is bigger than max_eps.
        """
        if not hasattr(self, "ordering_"):
            raise ValueError("Model has not been fitted yet.")
        eps = check_eps("eps", eps)
        if eps > self.max_eps:
            raise ValueError("eps must not be bigger than max_eps.")
        far = self.reachability_ > eps                                  # not reachable from the previous row at this height
        near_core = self.core_distances_ <= eps
        labels = np.zeros(len(self.ordering_), dtype=int)
        # a new cluster starts at every row that is far from the previous ones but is a core point itself
        labels[self.ordering_] = np.cumsum(far[self.ordering_] & near_core[self.ordering_]) - 1
        labels[far & ~near_core] = -1
        return labels
