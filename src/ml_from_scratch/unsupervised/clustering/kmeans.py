import numpy as np
import pandas as pd

from ml_from_scratch.supervised.ensemble._utils import check_positive_int, check_seed
from ml_from_scratch.unsupervised.clustering._utils import validate_features


class KMeans:
    """
    K-Means: partition the rows in ``n_clusters`` groups. Every row belongs to the cluster with the nearest centroid
    (Euclidean distance), and the centroid is the mean of its rows. The two steps are repeated until the clusters do not
    change any more (or ``max_iter`` is reached). It minimizes the inertia, the sum of the squared distances to the centroids.

    The result depends on the first centroids, so the algorithm runs ``n_init`` times and keeps the run with the lowest inertia.
    Scale the features first. The clusters are best when they are round and of similar size.
    """
    def __init__(self, n_clusters: int = 3, init: str = "k-means++", n_init: int = 10, max_iter: int = 300,
                 random_state: int = 29, approach: str = "python") -> None:
        """
        :param n_clusters: Number of clusters k.
        :param init: How the first centroids are chosen: ``"random_sample"`` (k random rows of the data),
                     ``"random_points"`` (k random points in the box of the feature space) or ``"k-means++"``
                     (rows chosen with a probability proportional to the squared distance to the nearest centroid already chosen).
        :param n_init: Number of runs with different first centroids. Run number ``i`` uses the seed ``random_state + i``.
        :param max_iter: Maximum number of assignment / update steps of one run.
        :param random_state: Seed of the first centroids.
        :param approach: ``"python"`` (plain loops over the rows) or ``"numpy"`` (arrays).
        """
        self.n_clusters: int = n_clusters
        self.init: str = init
        self.n_init: int = n_init
        self.max_iter: int = max_iter
        self.random_state: int = random_state
        self.approach: str = approach

    @property
    def n_clusters(self) -> int:
        return self._n_clusters

    @n_clusters.setter
    def n_clusters(self, n_clusters: int) -> None:
        self._n_clusters: int = check_positive_int("n_clusters", n_clusters)

    @property
    def init(self) -> str:
        return self._init

    @init.setter
    def init(self, init: str) -> None:
        if not isinstance(init, str):
            raise TypeError("You need to enter string value as init.")
        if init not in ["random_sample", "random_points", "k-means++"]:
            raise ValueError('init must be "random_sample", "random_points" or "k-means++".')
        self._init: str = init

    @property
    def n_init(self) -> int:
        return self._n_init

    @n_init.setter
    def n_init(self, n_init: int) -> None:
        self._n_init: int = check_positive_int("n_init", n_init)

    @property
    def max_iter(self) -> int:
        return self._max_iter

    @max_iter.setter
    def max_iter(self, max_iter: int) -> None:
        self._max_iter: int = check_positive_int("max_iter", max_iter)

    @property
    def random_state(self) -> int:
        return self._random_state

    @random_state.setter
    def random_state(self, random_state: int) -> None:
        self._random_state: int = check_seed(random_state)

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

    def fit(self, x: pd.DataFrame) -> None:
        """
        Find the clusters.

        :param x: The data, one sample per row, numbers only.
        :type x: pandas.DataFrame

        :returns: none. The result is stored in ``self.cluster_centers_`` (shape (k, features)), ``self.labels_`` (the
                  cluster of each row), ``self.inertia_`` and ``self.n_iter_`` (steps of the best run).
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame.
        :raises ValueError: If the data is empty, not numeric or has missing values, or has fewer rows than ``n_clusters``.
        """
        data: np.ndarray = validate_features(x)
        if data.shape[0] < self.n_clusters:
            raise ValueError("x must have at least n_clusters rows.")

        best = None
        for run in range(self.n_init):
            rng = np.random.default_rng(self.random_state + run)         # own seed for every run
            centers, labels, n_iter = self._run(data, self._first_centers(data, rng))
            inertia: float = float(np.sum((data - centers[labels]) ** 2))
            if best is None or inertia < best[0]:                        # strict: on a tie the first run is kept
                best = (inertia, centers, labels, n_iter)

        self.inertia_, self.cluster_centers_, self.labels_, self.n_iter_ = best

    def _first_centers(self, data: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """The k centroids to start from, with the method chosen by ``init``."""
        rows_n, k = data.shape[0], self.n_clusters
        if self.init == "random_sample":
            return data[rng.choice(rows_n, size=k, replace=False)].copy()
        if self.init == "random_points":
            return rng.uniform(data.min(axis=0), data.max(axis=0), size=(k, data.shape[1]))

        centers = np.empty((k, data.shape[1]))
        centers[0] = data[rng.integers(rows_n)]                          # the first one is chosen uniformly
        nearest = ((data - centers[0]) ** 2).sum(axis=1)                 # D(x)^2 to the nearest centroid chosen
        for i in range(1, k):
            total = nearest.sum()
            # P(x) = D(x)^2 / sum D(x)^2 (if all the rows are on a centroid already, every row has the same chance)
            row = rng.choice(rows_n, p=nearest / total) if total > 0 else rng.integers(rows_n)
            centers[i] = data[row]
            nearest = np.minimum(nearest, ((data - centers[i]) ** 2).sum(axis=1))
        return centers

    def _run(self, data: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        """One run: assign the rows, update the centroids, until the assignment does not change."""
        labels = None
        n_iter: int = 0
        for n_iter in range(1, self.max_iter + 1):
            new_labels = self._assign(data, centers)
            if labels is not None and np.array_equal(new_labels, labels):
                n_iter -= 1                                              # the last assignment changed nothing
                break
            labels = new_labels
            centers = self._update(data, labels, centers)
        return centers, self._assign(data, centers), n_iter              # labels that match the final centroids

    def _assign(self, data: np.ndarray, centers: np.ndarray) -> np.ndarray:
        """The number of the nearest centroid of every row (on a tie the smallest number)."""
        if self.approach == "python":
            labels = np.empty(data.shape[0], dtype=int)
            for i, row in enumerate(data):
                best_distance: float = np.inf
                for c, center in enumerate(centers):
                    distance: float = np.sum((row - center) ** 2)        # the root is not needed to find the nearest
                    if distance < best_distance:
                        best_distance, labels[i] = distance, c
            return labels
        return ((data[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)

    def _update(self, data: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> np.ndarray:
        """The new centroids: the mean of the rows of each cluster. An empty cluster takes the row farthest from its centroid."""
        k = self.n_clusters
        if self.approach == "python":
            sums, counts = np.zeros_like(centers), np.zeros(k)
            for row, label in zip(data, labels):
                sums[label] += row
                counts[label] += 1
            new_centers = centers.copy()
            for c in range(k):
                if counts[c] > 0:
                    new_centers[c] = sums[c] / counts[c]
        else:
            new_centers = centers.copy()
            for c in range(k):
                if np.any(labels == c):
                    new_centers[c] = data[labels == c].mean(axis=0)

        counts = np.bincount(labels, minlength=k)
        for c in np.flatnonzero(counts == 0):
            gaps = ((data - new_centers[labels]) ** 2).sum(axis=1)
            gaps[counts[labels] == 1] = -1                               # never take the only row of another cluster
            new_centers[c] = data[gaps.argmax()]
        return new_centers

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """
        The cluster of new rows: the one of the nearest centroid.

        :param x: The rows, with the same columns as in ``fit``.
        :type x: pandas.DataFrame

        :returns: The cluster number of each row.
        :rtype: numpy.ndarray

        :raises TypeError: If ``x`` is not a DataFrame.
        :raises ValueError: If the model has not been fitted, or the number of features is not the same as in ``fit``.
        """
        if not hasattr(self, "cluster_centers_"):
            raise ValueError("Model has not been fitted yet.")
        data: np.ndarray = validate_features(x)
        if data.shape[1] != self.cluster_centers_.shape[1]:
            raise ValueError("Input features do not match the features of the centroids.")
        return self._assign(data, self.cluster_centers_)
