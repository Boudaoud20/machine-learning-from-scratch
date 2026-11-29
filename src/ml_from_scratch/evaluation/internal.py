import numpy as np

from ml_from_scratch.distances.functions import pairwise_distances


def _check(x: np.ndarray, labels: np.ndarray, minimum_clusters: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return x as a 2D float array, the labels, and the sorted cluster numbers."""
    data: np.ndarray = np.asarray(x, dtype=float)
    groups: np.ndarray = np.asarray(labels)
    if data.ndim != 2 or groups.ndim != 1:
        raise ValueError("x must be a 2D array and labels a 1D array.")
    if data.shape[0] != groups.shape[0]:
        raise ValueError("x and labels must contain the same number of samples.")
    if data.shape[0] == 0:
        raise ValueError("Input arrays must not be empty.")
    clusters: np.ndarray = np.unique(groups)
    if len(clusters) < minimum_clusters:
        raise ValueError(f"At least {minimum_clusters} clusters are needed.")
    return data, groups, clusters


def inertia(x: np.ndarray, labels: np.ndarray) -> float:
    """
    Inertia (WCSS): the sum of the squared distances of the points to the centroid (the mean) of their cluster.
    Lower is more compact, but it always goes down when there are more clusters (use the elbow method).

    :param x: Samples, shape (n, features).
    :type x: np.ndarray

    :param labels: The cluster of each sample.
    :type labels: np.ndarray

    :return: The inertia.
    :rtype: float

    :raises ValueError: If the arrays have wrong shapes or are empty.
    """
    data, groups, clusters = _check(x, labels)
    return float(sum(((data[groups == c] - data[groups == c].mean(axis=0)) ** 2).sum() for c in clusters))


def silhouette_samples(x: np.ndarray, labels: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """
    Silhouette coefficient of every point: s = (b - a) / max(a, b), where a is the mean distance to the other points of
    its own cluster and b the smallest mean distance to the points of another cluster. A point alone in its cluster gets 0.

    :param x: Samples, shape (n, features).
    :type x: np.ndarray

    :param labels: The cluster of each sample.
    :type labels: np.ndarray

    :param metric: The distance, see ``pairwise_distances``.
    :type metric: str

    :return: One value between -1 and 1 for each sample.
    :rtype: np.ndarray

    :raises ValueError: If there are fewer than 2 clusters, or the arrays have wrong shapes.
    """
    data, groups, clusters = _check(x, labels, minimum_clusters=2)
    distances: np.ndarray = pairwise_distances(data, metric=metric)
    means = np.stack([distances[:, groups == c].mean(axis=1) for c in clusters], axis=1)    # mean distance to every cluster
    sizes = np.array([np.sum(groups == c) for c in clusters])
    own = np.searchsorted(clusters, groups)
    rows = np.arange(len(groups))
    a = means[rows, own] * sizes[own] / np.maximum(sizes[own] - 1, 1)        # the point itself is in the mean with distance 0
    others = means.copy()
    others[rows, own] = np.inf
    b = others.min(axis=1)
    values = (b - a) / np.maximum(a, b)
    values[sizes[own] == 1] = 0.0
    return np.nan_to_num(values)                                             # a = b = 0 (identical points) gives 0


def silhouette_score(x: np.ndarray, labels: np.ndarray, metric: str = "euclidean") -> float:
    """
    Mean silhouette coefficient of all the points. Near 1: compact and separated clusters. Near 0: clusters that
    overlap. Negative: points in the wrong cluster. Maximize it to choose the number of clusters.

    :param x: Samples, shape (n, features).
    :type x: np.ndarray

    :param labels: The cluster of each sample.
    :type labels: np.ndarray

    :param metric: The distance, see ``pairwise_distances``.
    :type metric: str

    :return: The score, between -1 and 1.
    :rtype: float

    :raises ValueError: If there are fewer than 2 clusters, or the arrays have wrong shapes.
    """
    return float(silhouette_samples(x, labels, metric).mean())


def davies_bouldin_index(x: np.ndarray, labels: np.ndarray) -> float:
    """
    Davies-Bouldin index: for every cluster the worst ratio R_ij = (S_i + S_j) / M_ij, where S_i is the mean distance of
    the points to their centroid and M_ij the distance between the two centroids. The index is the mean of these worst
    ratios. Lower is better (compact clusters, far from each other).

    :param x: Samples, shape (n, features).
    :type x: np.ndarray

    :param labels: The cluster of each sample.
    :type labels: np.ndarray

    :return: The index, 0 or more.
    :rtype: float

    :raises ValueError: If there are fewer than 2 clusters, or the arrays have wrong shapes.
    """
    data, groups, clusters = _check(x, labels, minimum_clusters=2)
    centroids = np.stack([data[groups == c].mean(axis=0) for c in clusters])
    spread = np.array([np.linalg.norm(data[groups == c] - centroids[k], axis=1).mean() for k, c in enumerate(clusters)])
    separation = pairwise_distances(centroids)
    np.fill_diagonal(separation, np.inf)                                     # a cluster is not compared with itself
    ratios = (spread[:, None] + spread[None, :]) / separation
    return float(ratios.max(axis=1).mean())


def calinski_harabasz_index(x: np.ndarray, labels: np.ndarray) -> float:
    """
    Calinski-Harabasz index (variance ratio): CH = (SS_B / (k - 1)) / (SS_W / (n - k)), the dispersion between the
    clusters over the dispersion inside them. Higher is better.

    :param x: Samples, shape (n, features).
    :type x: np.ndarray

    :param labels: The cluster of each sample.
    :type labels: np.ndarray

    :return: The index. 1 when every point is its own cluster is not defined, see the error below.
    :rtype: float

    :raises ValueError: If there are fewer than 2 clusters, as many clusters as samples, or the arrays have wrong shapes.
    """
    data, groups, clusters = _check(x, labels, minimum_clusters=2)
    n, k = len(data), len(clusters)
    if k >= n:
        raise ValueError("The number of clusters must be smaller than the number of samples.")
    global_centroid = data.mean(axis=0)
    between = sum(np.sum(groups == c) * np.sum((data[groups == c].mean(axis=0) - global_centroid) ** 2) for c in clusters)
    within = inertia(data, groups)
    if within == 0:
        return 1.0                                                           # every cluster is a single point (or identical points)
    return float(between * (n - k) / (within * (k - 1)))
