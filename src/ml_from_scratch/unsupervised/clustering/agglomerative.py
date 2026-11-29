import numpy as np
import pandas as pd

from ml_from_scratch.distances.functions import pairwise_distances
from ml_from_scratch.supervised.ensemble._utils import check_not_negative, check_positive_int
from ml_from_scratch.unsupervised.clustering._utils import check_metric, check_order, validate_features

LINKAGES = ["single", "complete", "average", "ward", "centroid"]


class AgglomerativeClustering:
    """
    Agglomerative (bottom-up) hierarchical clustering. Every row starts alone in its own cluster, then the two closest
    clusters are merged, again and again, until one cluster is left. The history of the merges is the dendrogram, and
    cutting it gives any number of clusters, so the number of clusters does not have to be known before the fit.

    The distance between two clusters is given by the ``linkage``: ``"single"`` (closest pair of points), ``"complete"``
    (farthest pair), ``"average"`` (mean of all the pairs), ``"ward"`` (the increase of the within-cluster sum of squares
    n1 n2 / (n1 + n2) * ||mu1 - mu2||^2) or ``"centroid"`` (distance between the centroids).

    The distances between the clusters are updated with the Lance-Williams formulas, so the data is never visited again.
    The cost is about n^3, so use it for small and medium datasets (a few thousand rows at most).
    """
    def __init__(self, n_clusters: int | None = 2, linkage: str = "ward", metric: str = "euclidean", p: float = 2,
                 distance_threshold: float | None = None) -> None:
        """
        :param n_clusters: Number of clusters to keep. Give ``None`` if you use ``distance_threshold``.
        :param linkage: ``"single"``, ``"complete"``, ``"average"``, ``"ward"`` or ``"centroid"``.
        :param metric: Distance between the rows, see ``pairwise_distances``. ``"ward"`` and ``"centroid"`` need ``"euclidean"``.
        :param p: Order of the Minkowski distance (only used when metric is ``"minkowski"``).
        :param distance_threshold: Instead of n_clusters: stop merging when the distance of the next merge is this value
                                   or more (the distances of ``merges_``, for ``"ward"`` the increase of the sum of squares).
        """
        self.n_clusters = n_clusters
        self.linkage: str = linkage
        self.metric: str = metric
        self.p: float = p
        self.distance_threshold = distance_threshold

    @property
    def n_clusters(self) -> int | None:
        return self._n_clusters

    @n_clusters.setter
    def n_clusters(self, n_clusters: int | None) -> None:
        self._n_clusters: int | None = None if n_clusters is None else check_positive_int("n_clusters", n_clusters)

    @property
    def linkage(self) -> str:
        return self._linkage

    @linkage.setter
    def linkage(self, linkage: str) -> None:
        if not isinstance(linkage, str):
            raise TypeError("You need to enter string value as linkage.")
        if linkage not in LINKAGES:
            raise ValueError(f"linkage must be one of {LINKAGES}.")
        self._linkage: str = linkage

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
    def distance_threshold(self) -> float | None:
        return self._distance_threshold

    @distance_threshold.setter
    def distance_threshold(self, distance_threshold: float | None) -> None:
        self._distance_threshold: float | None = None if distance_threshold is None else check_not_negative("distance_threshold", distance_threshold)

    def fit(self, x: pd.DataFrame) -> None:
        """
        Build the whole hierarchy and cut it.

        :param x: The data, one sample per row, numbers only.
        :type x: pandas.DataFrame

        :returns: none. ``self.merges_`` has one row per merge: [cluster a, cluster b, distance, size of the new cluster].
                  The rows are numbered 0 to n-1, and the cluster created by merge number ``s`` is numbered ``n + s``.
                  ``self.labels_`` is the cluster of each row after the cut, and ``self.n_clusters_`` their number.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame.
        :raises ValueError: If the data is empty, not numeric, has missing values or fewer than 2 rows.
        :raises ValueError: If n_clusters and distance_threshold are both given or both None, or n_clusters is bigger than the number of rows.
        :raises ValueError: If linkage is ``"ward"`` or ``"centroid"`` and metric is not ``"euclidean"``.
        """
        data: np.ndarray = validate_features(x)
        rows_n: int = data.shape[0]
        if rows_n < 2:
            raise ValueError("x must have at least 2 rows.")
        if (self.n_clusters is None) == (self.distance_threshold is None):
            raise ValueError("Give n_clusters or distance_threshold, and only one of them.")
        if self.n_clusters is not None and self.n_clusters > rows_n:
            raise ValueError("n_clusters must not be bigger than the number of rows.")
        if self.linkage in ["ward", "centroid"] and self.metric != "euclidean":
            raise ValueError('The linkages "ward" and "centroid" need the euclidean distance.')

        distances: np.ndarray = pairwise_distances(data, metric=self.metric, p=self.p)
        # the working table: ward and centroid use squared distances (ward with the factor 1/2, so that two single rows
        # are at distance n1 n2 / (n1 + n2) ||mu1 - mu2||^2 = ||x - y||^2 / 2), the others the distances themselves
        table: np.ndarray = {"ward": 0.5 * distances ** 2, "centroid": distances ** 2}.get(self.linkage, distances).copy()
        np.fill_diagonal(table, np.inf)

        sizes = np.ones(rows_n)
        names = np.arange(rows_n)                                    # number of the cluster that lives in each slot of the table
        merges = np.empty((rows_n - 1, 4))
        for step in range(rows_n - 1):
            i, j = divmod(int(np.argmin(table)), rows_n)             # the closest pair, i < j (on a tie the first in the table)
            n_i, n_j, gap = sizes[i], sizes[j], table[i, j]
            merges[step] = [names[i], names[j], np.sqrt(gap) if self.linkage == "centroid" else gap, n_i + n_j]

            others = np.flatnonzero(np.isfinite(table[i]) & np.isfinite(table[j]))
            others = others[(others != i) & (others != j)]
            d_i, d_j, n_k = table[i, others], table[j, others], sizes[others]
            if self.linkage == "single":
                updated = np.minimum(d_i, d_j)
            elif self.linkage == "complete":
                updated = np.maximum(d_i, d_j)
            elif self.linkage == "average":
                updated = (n_i * d_i + n_j * d_j) / (n_i + n_j)
            elif self.linkage == "ward":
                updated = ((n_i + n_k) * d_i + (n_j + n_k) * d_j - n_k * gap) / (n_i + n_j + n_k)
            else:                                                    # centroid
                updated = (n_i * d_i + n_j * d_j) / (n_i + n_j) - n_i * n_j * gap / (n_i + n_j) ** 2

            table[i, others] = table[others, i] = updated            # the merged cluster lives in slot i
            table[j, :] = table[:, j] = np.inf                       # slot j is empty now
            sizes[i], names[i] = n_i + n_j, rows_n + step

        self.merges_: np.ndarray = merges
        if self.n_clusters is not None:
            merges_done: int = rows_n - self.n_clusters
        else:
            below = merges[:, 2] < self.distance_threshold
            merges_done = int(np.argmin(below)) if not below.all() else rows_n - 1       # stop at the first merge that is too far
        self.labels_: np.ndarray = self._cut(merges_done)
        self.n_clusters_: int = int(self.labels_.max()) + 1

    def _cut(self, merges_done: int) -> np.ndarray:
        """The clusters after the first ``merges_done`` merges. They are numbered by the smallest row they contain."""
        rows_n: int = self.merges_.shape[0] + 1
        groups: dict[int, list[int]] = {i: [i] for i in range(rows_n)}
        for step in range(merges_done):
            a, b = int(self.merges_[step, 0]), int(self.merges_[step, 1])
            groups[rows_n + step] = groups.pop(a) + groups.pop(b)
        labels = np.empty(rows_n, dtype=int)
        for number, members in enumerate(sorted(groups.values(), key=min)):
            labels[members] = number
        return labels

    def cut(self, n_clusters: int) -> np.ndarray:
        """
        Cut the dendrogram again, without a new fit.

        :param n_clusters: Number of clusters wanted, between 1 and the number of rows.
        :type n_clusters: int

        :returns: The cluster of each row.
        :rtype: numpy.ndarray

        :raises ValueError: If the model has not been fitted, or n_clusters is not between 1 and the number of rows.
        """
        if not hasattr(self, "merges_"):
            raise ValueError("Model has not been fitted yet.")
        rows_n: int = self.merges_.shape[0] + 1
        n_clusters = check_positive_int("n_clusters", n_clusters)
        if n_clusters > rows_n:
            raise ValueError("n_clusters must not be bigger than the number of rows.")
        return self._cut(rows_n - n_clusters)

    def linkage_matrix(self) -> np.ndarray:
        """
        The merges in the format of ``scipy.cluster.hierarchy.linkage`` (to draw a dendrogram): the same as ``merges_``,
        but the height of the merges of ``"ward"`` is sqrt(2 * increase of the sum of squares).

        :returns: Array of shape (n - 1, 4).
        :rtype: numpy.ndarray

        :raises ValueError: If the model has not been fitted.
        """
        if not hasattr(self, "merges_"):
            raise ValueError("Model has not been fitted yet.")
        matrix = self.merges_.copy()
        if self.linkage == "ward":
            matrix[:, 2] = np.sqrt(2 * matrix[:, 2])
        return matrix
