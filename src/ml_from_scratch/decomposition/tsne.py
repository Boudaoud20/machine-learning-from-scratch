import numpy as np
import pandas as pd

from ml_from_scratch.decomposition._utils import check_components, to_frame
from ml_from_scratch.distances.functions import pairwise_distances
from ml_from_scratch.supervised.ensemble._utils import check_positive_float, check_positive_int, check_seed
from ml_from_scratch.unsupervised.clustering._utils import validate_features


class TSNE:
    """
    t-distributed Stochastic Neighbor Embedding: a non-linear method to draw high dimensional data in 2 or 3 dimensions,
    keeping the NEIGHBORHOODS (close points stay close). The distances between far clusters and the sizes of the clusters mean nothing.

    The similarity of two points is a Gaussian in the high dimensional space (its width is set by the perplexity, roughly the number
    of neighbors) and a Student t with one degree of freedom in the low dimensional space (its heavy tails stop the points from crowding).
    The embedding minimizes the KL divergence between both with gradient descent (momentum, adaptive gains and early exaggeration).
    This is the exact version, it needs the (rows x rows) matrices, so it is meant for a few thousand rows at most.
    It has no ``transform`` for new rows: the embedding is only for the rows of the fit.
    """
    def __init__(self, n_components: int = 2, perplexity: float = 30.0, learning_rate: float = 200.0, n_iter: int = 1000,
                 early_exaggeration: float = 12.0, init: str = "pca", random_state: int = 29) -> None:
        """
        :param n_components: Dimension of the embedding (2 or 3 to draw it).
        :param perplexity: Roughly the number of close neighbors of every point. Must be smaller than the number of rows. Usually 5 to 50.
        :param learning_rate: Step of the gradient descent. Too small: the points stay in a ball. Too big: the picture is a ring.
        :param n_iter: Number of iterations (the first 250 use the early exaggeration), at least 251.
        :param early_exaggeration: Multiplier of the similarities in the first 250 iterations, it makes the clusters separate.
        :param init: "pca" (the first components of the data, stable) or "random" (small random values).
        :param random_state: Seed of the random initialization.
        """
        self.n_components = n_components
        self.perplexity = perplexity
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.early_exaggeration = early_exaggeration
        self.init = init
        self.random_state = random_state

    @property
    def n_components(self) -> int:
        return self._n_components

    @n_components.setter
    def n_components(self, n_components: int) -> None:
        self._n_components: int = check_positive_int("n_components", n_components)

    @property
    def perplexity(self) -> float:
        return self._perplexity

    @perplexity.setter
    def perplexity(self, perplexity: float) -> None:
        self._perplexity: float = check_positive_float("perplexity", perplexity)

    @property
    def learning_rate(self) -> float:
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, learning_rate: float) -> None:
        self._learning_rate: float = check_positive_float("learning_rate", learning_rate)

    @property
    def n_iter(self) -> int:
        return self._n_iter

    @n_iter.setter
    def n_iter(self, n_iter: int) -> None:
        n_iter = check_positive_int("n_iter", n_iter)
        if n_iter <= self._EXAGGERATION_ITERATIONS:
            raise ValueError(f"n_iter must be bigger than {self._EXAGGERATION_ITERATIONS}.")
        self._n_iter: int = n_iter

    @property
    def early_exaggeration(self) -> float:
        return self._early_exaggeration

    @early_exaggeration.setter
    def early_exaggeration(self, early_exaggeration: float) -> None:
        self._early_exaggeration: float = check_positive_float("early_exaggeration", early_exaggeration)

    @property
    def init(self) -> str:
        return self._init

    @init.setter
    def init(self, init: str) -> None:
        if not isinstance(init, str):
            raise TypeError("init must be a string.")
        if init not in ("pca", "random"):
            raise ValueError("init must be 'pca' or 'random'.")
        self._init: str = init

    @property
    def random_state(self) -> int:
        return self._random_state

    @random_state.setter
    def random_state(self, random_state: int) -> None:
        self._random_state: int = check_seed(random_state)

    _EXAGGERATION_ITERATIONS: int = 250

    @staticmethod
    def conditional_probabilities(squared_distances: np.ndarray, perplexity: float, steps: int = 100) -> np.ndarray:
        """
        The Gaussian similarities p(j|i) of every point i, the width of every Gaussian found with a binary search so that
        the perplexity of the row (2 ** entropy) is the one asked. The diagonal is 0 and every row sums to 1.
        """
        n: int = len(squared_distances)
        target: float = np.log(perplexity)                                  # the entropy, in nats
        beta = np.ones(n)                                                   # beta = 1 / (2 sigma^2)
        low = np.full(n, -np.inf)
        high = np.full(n, np.inf)
        off_diagonal = ~np.eye(n, dtype=bool)
        for _ in range(steps):
            # the smallest distance is subtracted from the row so that the exponentials do not become all 0
            smallest = np.where(off_diagonal, squared_distances, np.inf).min(axis=1, keepdims=True)
            shifted = np.where(off_diagonal, squared_distances - smallest, 0.0)
            weights = np.exp(-shifted * beta[:, None]) * off_diagonal
            total = weights.sum(axis=1)
            probabilities = weights / total[:, None]
            entropy = -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-300)), axis=1)
            too_wide = entropy > target                                     # entropy too big: the Gaussian is too wide, beta grows
            low = np.where(too_wide, beta, low)
            high = np.where(too_wide, high, beta)
            beta = np.where(too_wide,
                            np.where(np.isinf(high), beta * 2, (beta + high) / 2),
                            np.where(np.isinf(low), beta / 2, (beta + low) / 2))
            if np.max(np.abs(entropy - target)) < 1e-5:
                break
        return probabilities

    def fit(self, x: pd.DataFrame) -> None:
        """
        Compute the embedding.

        :param x: The data, one sample per row, numbers only (scale the features first).
        :type x: pandas.DataFrame

        :returns: none. ``self.embedding_`` (shape (rows, n_components)), ``self.kl_divergence_`` (the final value of the cost),
                  ``self.kl_history_`` (the cost every 50 iterations) and ``self.perplexity_used_`` are stored.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame.
        :raises ValueError: If the data is empty, not numeric or has missing values, or the perplexity is not smaller than the number of rows.
        """
        data: np.ndarray = validate_features(x)
        rows_n: int = len(data)
        if self.perplexity >= rows_n:
            raise ValueError("perplexity must be smaller than the number of rows.")

        distances: np.ndarray = pairwise_distances(x) ** 2
        conditional = self.conditional_probabilities(distances, self.perplexity)
        p: np.ndarray = np.maximum((conditional + conditional.T) / (2 * rows_n), 1e-12)   # symmetric joint probabilities, sum 1
        np.fill_diagonal(p, 0.0)

        if self.init == "pca":
            centered = data - data.mean(axis=0)
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            axes = vt[:self.n_components]
            y = centered @ np.vstack([axes, np.zeros((max(0, self.n_components - len(axes)), data.shape[1]))]).T
            y = y / y[:, 0].std() * 1e-4                                    # small start, as the random one
        else:
            y = np.random.default_rng(self.random_state).normal(0, 1e-4, size=(rows_n, self.n_components))

        velocity = np.zeros_like(y)
        gains = np.ones_like(y)
        self.kl_history_: list = []
        for i in range(self.n_iter):
            exaggeration: float = self.early_exaggeration if i < self._EXAGGERATION_ITERATIONS else 1.0
            momentum: float = 0.5 if i < self._EXAGGERATION_ITERATIONS else 0.8
            gradient, kl = self._gradient(p * exaggeration, y, exaggeration)
            same_sign = np.sign(gradient) == np.sign(velocity)               # same direction as the last step: smaller gain
            gains = np.maximum(np.where(same_sign, gains * 0.8, gains + 0.2), 0.01)
            velocity = momentum * velocity - self.learning_rate * gains * gradient
            y = y + velocity
            y = y - y.mean(axis=0)
            if i % 50 == 0 or i == self.n_iter - 1:
                self.kl_history_.append(float(kl))

        _, self.kl_divergence_ = self._gradient(p, y, 1.0)
        self.embedding_: np.ndarray = y
        self.perplexity_used_: float = self.perplexity
        self.index_: pd.Index = x.index

    @staticmethod
    def _gradient(p: np.ndarray, y: np.ndarray, exaggeration: float) -> tuple[np.ndarray, float]:
        """The gradient of the KL divergence and its value, for the joint probabilities p (already exaggerated if needed)."""
        norms = np.sum(y ** 2, axis=1)
        squared = np.maximum(norms[:, None] + norms[None, :] - 2 * y @ y.T, 0.0)    # a small rounding error does not matter here
        t = 1.0 / (1.0 + squared)                                           # Student t, one degree of freedom
        np.fill_diagonal(t, 0.0)
        q = np.maximum(t / t.sum(), 1e-12)
        weights = (p - q) * t
        gradient = 4.0 * (weights.sum(axis=1)[:, None] * y - weights @ y)
        mask = p > 0
        kl = float(np.sum(p[mask] / exaggeration * np.log(p[mask] / exaggeration / q[mask])))
        return gradient, kl

    def fit_transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Fit the model and return the embedding as a DataFrame (columns TSNE1, TSNE2 ... and the index of ``x``)."""
        self.fit(x)
        return to_frame(self.embedding_, "TSNE", self.index_)
