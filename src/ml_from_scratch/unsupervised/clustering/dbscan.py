import numpy as np
import pandas as pd

from ml_from_scratch.distances import functions
from ml_from_scratch.distances.functions import pairwise_distances
from ml_from_scratch.supervised.ensemble._utils import check_positive_int
from ml_from_scratch.unsupervised.clustering._utils import check_eps, check_metric, check_order, validate_features


def k_distances(x: pd.DataFrame, k: int, metric: str = "euclidean", p: float = 2) -> np.ndarray:
    """
    The values of the k-distance plot, to choose ``eps`` of DBSCAN: for every row the distance to its k-th nearest neighbor,
    sorted from the smallest to the biggest. The row itself is the first neighbor (distance 0), so use ``k = min_samples``.
    Look for the elbow of the curve: the distance where it starts to go up fast is a good ``eps``.

    :param x: The data, one sample per row, numbers only.
    :type x: pandas.DataFrame

    :param k: Which neighbor, between 1 and the number of rows.
    :type k: int

    :param metric: The distance, see ``pairwise_distances``.
    :type metric: str

    :param p: Order of the Minkowski distance.
    :type p: float

    :returns: One distance for each row, sorted.
    :rtype: numpy.ndarray

    :raises ValueError: If the data is not valid, or k is bigger than the number of rows.
    """
    data: np.ndarray = validate_features(x)
    k = check_positive_int("k", k)
    if k > data.shape[0]:
        raise ValueError("k must not be bigger than the number of rows.")
    distances: np.ndarray = pairwise_distances(data, metric=check_metric(metric), p=check_order(p))
    return np.sort(np.sort(distances, axis=1)[:, k - 1])


class DBSCAN:
    """
    DBSCAN: clusters are the dense regions of the data, separated by regions with few points. A row is a core point if at
    least ``min_samples`` rows (itself included) are within ``eps`` of it. A cluster grows from a core point to all the
    rows reachable through chains of core points. A row that is near a core point but is not a core point is a border point,
    and every other row is noise (label -1).

    The number of clusters is not given, the clusters can have any shape, and the noise is found. It does not work well when
    the clusters have very different densities (see OPTICS). Scale the features first.
    """
    def __init__(self, eps: float = 0.5, min_samples: int = 5, metric: str = "euclidean", p: float = 2,
                 approach: str = "python") -> None:
        """
        :param eps: Radius of the neighborhood. Too small: most rows are noise. Too big: the clusters merge.
        :param min_samples: Rows (the row itself included) needed in the neighborhood to be a core point.
        :param metric: Distance between the rows, see ``pairwise_distances``.
        :param p: Order of the Minkowski distance (only used when metric is ``"minkowski"``).
        :param approach: ``"python"`` (a loop over the pairs of rows) or ``"numpy"`` (the table of all the distances).
        """
        self.eps: float = eps
        self.min_samples: int = min_samples
        self.metric: str = metric
        self.p: float = p
        self.approach: str = approach

    @property
    def eps(self) -> float:
        return self._eps

    @eps.setter
    def eps(self, eps: float) -> None:
        self._eps: float = check_eps("eps", eps)

    @property
    def min_samples(self) -> int:
        return self._min_samples

    @min_samples.setter
    def min_samples(self, min_samples: int) -> None:
        self._min_samples: int = check_positive_int("min_samples", min_samples)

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
    def approach(self) -> str:
        return self._approach

    @approach.setter
    def approach(self, approach: str) -> None:
        if not isinstance(approach, str):
            raise TypeError("You need to enter string value as approach.")
        if approach not in ["python", "numpy"]:
            raise ValueError('approach must be "python" or "numpy".')
        self._approach: str = approach

    def _neighborhoods(self, data: np.ndarray) -> list[np.ndarray]:
        """For every row, the rows within ``eps`` of it (the row itself included)."""
        if self.approach == "numpy":
            distances = pairwise_distances(data, metric=self.metric, p=self.p)
            return [np.flatnonzero(row <= self.eps) for row in distances]

        def distance(a: np.ndarray, b: np.ndarray) -> float:
            if self.metric == "minkowski":
                return functions.minkowski_distance(a, b, self.p)
            return {"euclidean": functions.euclidean_distance, "manhattan": functions.manhattan_distance,
                    "chebyshev": functions.chebyshev_distance, "cosine": functions.cosine_distance}[self.metric](a, b)

        return [np.array([j for j, other in enumerate(data) if distance(row, other) <= self.eps]) for row in data]

    def fit(self, x: pd.DataFrame) -> None:
        """
        Find the clusters and the noise.

        :param x: The data, one sample per row, numbers only.
        :type x: pandas.DataFrame

        :returns: none. ``self.labels_`` is the cluster of each row (0, 1, ... in the order they are found, -1 for noise),
                  ``self.core_sample_indices_`` the positions of the core points, ``self.n_clusters_`` the number of
                  clusters and ``self.n_noise_`` the number of noise rows.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame.
        :raises ValueError: If the data is empty, not numeric or has missing values.
        """
        data: np.ndarray = validate_features(x)
        neighborhoods = self._neighborhoods(data)
        is_core = np.array([len(neighbors) >= self.min_samples for neighbors in neighborhoods])

        labels = np.full(data.shape[0], -1, dtype=int)
        cluster: int = 0
        for start in range(data.shape[0]):
            if labels[start] != -1 or not is_core[start]:
                continue                                              # already in a cluster, or not a core point
            stack = [start]
            while stack:
                point = stack.pop()
                if labels[point] != -1:
                    continue
                labels[point] = cluster                               # a border point is taken by the first cluster that reaches it
                if is_core[point]:                                    # only the core points extend the cluster
                    stack.extend(q for q in neighborhoods[point] if labels[q] == -1)
            cluster += 1

        self.labels_: np.ndarray = labels
        self.core_sample_indices_: np.ndarray = np.flatnonzero(is_core)
        self.n_clusters_: int = cluster
        self.n_noise_: int = int(np.sum(labels == -1))
