import numpy as np
import pandas as pd

from ml_from_scratch.supervised.ensemble._utils import check_positive_int, check_seed
from ml_from_scratch.unsupervised.clustering._utils import validate_features
from ml_from_scratch.unsupervised.clustering.kmeans import KMeans


class DivisiveClustering:
    """
    Divisive (top-down) hierarchical clustering, in the style of DIANA. All the rows start in one cluster. Then, again
    and again, the most heterogeneous cluster (the one with the biggest sum of squared distances to its centroid) is split
    in two with K-Means (k = 2), until there are ``n_clusters`` clusters.

    The first splits show the big divisions of the data. A split is never undone, so a bad split stays.
    """
    def __init__(self, n_clusters: int = 2, n_init: int = 5, random_state: int = 29) -> None:
        """
        :param n_clusters: Number of clusters wanted.
        :param n_init: Number of K-Means runs for every split.
        :param random_state: Seed. Split number ``i`` uses the seed ``random_state + i``.
        """
        self.n_clusters: int = n_clusters
        self.n_init: int = n_init
        self.random_state: int = random_state

    @property
    def n_clusters(self) -> int:
        return self._n_clusters

    @n_clusters.setter
    def n_clusters(self, n_clusters: int) -> None:
        self._n_clusters: int = check_positive_int("n_clusters", n_clusters)

    @property
    def n_init(self) -> int:
        return self._n_init

    @n_init.setter
    def n_init(self, n_init: int) -> None:
        self._n_init: int = check_positive_int("n_init", n_init)

    @property
    def random_state(self) -> int:
        return self._random_state

    @random_state.setter
    def random_state(self, random_state: int) -> None:
        self._random_state: int = check_seed(random_state)

    def fit(self, x: pd.DataFrame) -> None:
        """
        Split the data until there are ``n_clusters`` clusters.

        :param x: The data, one sample per row, numbers only.
        :type x: pandas.DataFrame

        :returns: none. ``self.labels_`` is the cluster of each row and ``self.splits_`` the history: one tuple
                  (number of the cluster that was split, its sum of squares before the split) for every split.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame.
        :raises ValueError: If the data is empty, not numeric or has missing values, or has fewer rows than ``n_clusters``.
        :raises ValueError: If the rows are too similar to be split in ``n_clusters`` different clusters.
        """
        data: np.ndarray = validate_features(x)
        if data.shape[0] < self.n_clusters:
            raise ValueError("x must have at least n_clusters rows.")

        labels = np.zeros(data.shape[0], dtype=int)
        self.splits_: list[tuple[int, float]] = []
        blocked: set[int] = set()                                     # clusters that K-Means could not split (identical rows)
        while labels.max() + 1 < self.n_clusters:
            current: int = labels.max() + 1
            spread = np.array([((data[labels == c] - data[labels == c].mean(axis=0)) ** 2).sum() for c in range(current)])
            sizes = np.bincount(labels, minlength=current)
            spread[(sizes < 2) | np.isin(np.arange(current), list(blocked))] = -1      # these can not be split
            if spread.max() < 0:
                raise ValueError("The rows are too similar to make n_clusters different clusters.")
            chosen: int = int(spread.argmax())                        # the most heterogeneous cluster (on a tie the smallest number)

            members = np.flatnonzero(labels == chosen)
            halves = KMeans(n_clusters=2, n_init=self.n_init, random_state=self.random_state + len(self.splits_), approach="numpy")
            halves.fit(pd.DataFrame(data[members]))
            if len(np.unique(halves.labels_)) < 2:
                blocked.add(chosen)
                continue
            labels[members[halves.labels_ == 1]] = current            # the second half gets the next number
            self.splits_.append((chosen, float(spread[chosen])))

        self.labels_: np.ndarray = labels
