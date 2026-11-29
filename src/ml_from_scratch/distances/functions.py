import numpy as np

METRICS = ["euclidean", "manhattan", "chebyshev", "cosine", "minkowski"]


def _check_vectors(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return both inputs as 1D float arrays with the same length."""
    a: np.ndarray = np.asarray(x, dtype=float)
    b: np.ndarray = np.asarray(y, dtype=float)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("x and y must be one-dimensional vectors.")
    if a.shape != b.shape:
        raise ValueError("x and y must have the same length.")
    if a.size == 0:
        raise ValueError("x and y must not be empty.")
    return a, b


def euclidean_distance(x: np.ndarray, y: np.ndarray) -> float:
    """
    Euclidean distance (L2 norm), the straight line: sqrt(sum (x_i - y_i)^2).

    :param x: First vector.
    :type x: np.ndarray

    :param y: Second vector, same length as x.
    :type y: np.ndarray

    :return: The distance.
    :rtype: float

    :raises ValueError: If the vectors are not one-dimensional, are empty or have different lengths.
    """
    a, b = _check_vectors(x, y)
    return float(np.sqrt(np.sum((a - b) ** 2)))


def manhattan_distance(x: np.ndarray, y: np.ndarray) -> float:
    """
    Manhattan distance (L1 norm, city block): sum |x_i - y_i|.

    :param x: First vector.
    :type x: np.ndarray

    :param y: Second vector, same length as x.
    :type y: np.ndarray

    :return: The distance.
    :rtype: float

    :raises ValueError: If the vectors are not one-dimensional, are empty or have different lengths.
    """
    a, b = _check_vectors(x, y)
    return float(np.sum(np.abs(a - b)))


def chebyshev_distance(x: np.ndarray, y: np.ndarray) -> float:
    """
    Chebyshev distance (L-infinity norm): the biggest difference on one feature, max |x_i - y_i|.

    :param x: First vector.
    :type x: np.ndarray

    :param y: Second vector, same length as x.
    :type y: np.ndarray

    :return: The distance.
    :rtype: float

    :raises ValueError: If the vectors are not one-dimensional, are empty or have different lengths.
    """
    a, b = _check_vectors(x, y)
    return float(np.max(np.abs(a - b)))


def minkowski_distance(x: np.ndarray, y: np.ndarray, p: float = 2) -> float:
    """
    Minkowski distance (sum |x_i - y_i| ** p) ** (1 / p). p = 1 is Manhattan, p = 2 is Euclidean, p = infinity is Chebyshev.

    :param x: First vector.
    :type x: np.ndarray

    :param y: Second vector, same length as x.
    :type y: np.ndarray

    :param p: The order, at least 1 (below 1 it is not a distance any more). ``np.inf`` is allowed.
    :type p: float

    :return: The distance.
    :rtype: float

    :raises TypeError: If p is not a number.
    :raises ValueError: If p is smaller than 1, or the vectors are not one-dimensional, are empty or have different lengths.
    """
    if not isinstance(p, (int, float)) or isinstance(p, bool):
        raise TypeError("p must be a number.")
    if p < 1:
        raise ValueError("p must be at least 1.")
    a, b = _check_vectors(x, y)
    if np.isinf(p):
        return chebyshev_distance(a, b)
    return float(np.sum(np.abs(a - b) ** p) ** (1 / p))


def cosine_similarity(x: np.ndarray, y: np.ndarray) -> float:
    """
    Cosine similarity cos(theta) = x . y / (||x|| ||y||): the angle between the vectors, not their length.
    It is 1 for the same direction, 0 for orthogonal vectors and -1 for opposite vectors.

    :param x: First vector.
    :type x: np.ndarray

    :param y: Second vector, same length as x.
    :type y: np.ndarray

    :return: The similarity, between -1 and 1.
    :rtype: float

    :raises ValueError: If a vector is all zeros (there is no direction), or the vectors are not one-dimensional,
                        are empty or have different lengths.
    """
    a, b = _check_vectors(x, y)
    norms: float = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norms == 0:
        raise ValueError("Cosine similarity is not defined for a vector of zeros.")
    return float(np.clip(np.dot(a, b) / norms, -1.0, 1.0))      # clip: rounding can give 1.0000000000000002


def cosine_distance(x: np.ndarray, y: np.ndarray) -> float:
    """
    Cosine distance 1 - cos(theta). It is 0 for the same direction and 2 for opposite vectors.

    :param x: First vector.
    :type x: np.ndarray

    :param y: Second vector, same length as x.
    :type y: np.ndarray

    :return: The distance, between 0 and 2.
    :rtype: float

    :raises ValueError: If a vector is all zeros, or the vectors are not one-dimensional, are empty or have different lengths.
    """
    return 1.0 - cosine_similarity(x, y)


def pairwise_distances(x: np.ndarray, y: np.ndarray | None = None, metric: str = "euclidean", p: float = 2) -> np.ndarray:
    """
    All the distances between the rows of ``x`` and the rows of ``y`` (or between the rows of ``x`` if ``y`` is None).

    :param x: Samples, shape (n, features).
    :type x: np.ndarray

    :param y: Samples, shape (m, features). ``None`` means the rows of x again (the diagonal is then exactly 0).
    :type y: np.ndarray or None

    :param metric: ``"euclidean"``, ``"manhattan"``, ``"chebyshev"``, ``"cosine"`` or ``"minkowski"``.
    :type metric: str

    :param p: The order of the Minkowski distance (only used by ``"minkowski"``).
    :type p: float

    :return: The table of distances, shape (n, m).
    :rtype: np.ndarray

    :raises TypeError: If metric is not a string.
    :raises ValueError: If metric is not known, the inputs are not 2D or do not have the same number of features,
                        or (cosine) a row is all zeros.
    """
    if not isinstance(metric, str):
        raise TypeError("metric must be a string.")
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}.")
    a: np.ndarray = np.atleast_2d(np.asarray(x, dtype=float))
    b: np.ndarray = a if y is None else np.atleast_2d(np.asarray(y, dtype=float))
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("x and y must be one or two-dimensional arrays.")
    if a.shape[1] != b.shape[1]:
        raise ValueError("x and y must have the same number of features.")

    if metric == "cosine":
        norms_a, norms_b = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        if np.any(norms_a == 0) or np.any(norms_b == 0):
            raise ValueError("Cosine similarity is not defined for a vector of zeros.")
        result = 1.0 - np.clip((a @ b.T) / (norms_a[:, None] * norms_b[None, :]), -1.0, 1.0)
    else:
        order: float = {"euclidean": 2, "manhattan": 1, "chebyshev": np.inf, "minkowski": p}[metric]
        if metric == "minkowski" and (not isinstance(p, (int, float)) or isinstance(p, bool) or p < 1):
            raise ValueError("p must be a number of at least 1.")
        result = np.empty((a.shape[0], b.shape[0]))
        for i, row in enumerate(a):                                 # one row at a time keeps the memory small (no 3D array)
            difference = np.abs(b - row)
            if np.isinf(order):
                result[i] = difference.max(axis=1)
            elif order == 2:
                result[i] = np.sqrt((difference ** 2).sum(axis=1))
            else:
                result[i] = (difference ** order).sum(axis=1) ** (1 / order)

    if y is None:
        np.fill_diagonal(result, 0.0)                               # a point is at distance 0 from itself
    return result
