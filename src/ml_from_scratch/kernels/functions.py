"""The kernels of the SVM course (part 1): a kernel is a similarity K(x, x') = <phi(x), phi(x')> computed without
ever building phi. Every function takes two matrices (one sample per row) and returns the matrix of all the pairwise
similarities, the Gram matrix.

These are only the similarity functions. ``SVMClassifier`` trains a linear SVM in the primal (gradient descent), a
kernel SVM needs the dual problem (SMO), which is not implemented yet.
"""
import numpy as np


def _check_matrices(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return both inputs as 2D float arrays, one sample per row, with the same number of features."""
    a: np.ndarray = np.atleast_2d(np.asarray(x, dtype=float))
    b: np.ndarray = np.atleast_2d(np.asarray(y, dtype=float))
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("x and y must be one or two-dimensional arrays.")
    if a.shape[1] != b.shape[1]:
        raise ValueError("x and y must have the same number of features.")
    return a, b


def linear_kernel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Linear kernel K(x, x') = x . x' (no mapping at all, the plain dot product).

    :param x: Samples, shape (n, p).
    :type x: np.ndarray

    :param y: Samples, shape (m, p).
    :type y: np.ndarray

    :return: The Gram matrix, shape (n, m).
    :rtype: np.ndarray

    :raises ValueError: If the inputs do not have the same number of features.
    """
    a, b = _check_matrices(x, y)
    return a @ b.T


def polynomial_kernel(x: np.ndarray, y: np.ndarray, degree: int = 3, coef0: float = 1.0) -> np.ndarray:
    """
    Polynomial kernel K(x, x') = (x . x' + c) ** d.

    :param x: Samples, shape (n, p).
    :type x: np.ndarray

    :param y: Samples, shape (m, p).
    :type y: np.ndarray

    :param degree: The degree d, a positive integer. d = 2 gives quadratic boundaries.
    :type degree: int

    :param coef0: The constant c, it balances the high and low order terms (called coef0 in scikit-learn).
    :type coef0: float

    :return: The Gram matrix, shape (n, m).
    :rtype: np.ndarray

    :raises TypeError: If degree is not an integer.
    :raises ValueError: If degree is not positive, or the inputs do not have the same number of features.
    """
    if not isinstance(degree, int) or isinstance(degree, bool):
        raise TypeError("degree must be an integer.")
    if degree <= 0:
        raise ValueError("degree must be bigger than zero.")
    a, b = _check_matrices(x, y)
    return (a @ b.T + coef0) ** degree


def rbf_kernel(x: np.ndarray, y: np.ndarray, gamma: float = 0.5) -> np.ndarray:
    """
    Gaussian (RBF) kernel K(x, x') = exp(-gamma * ||x - x'||^2). It is 1 for identical points and goes to 0 when
    the points move apart. Many texts write gamma = 1 / (2 * sigma^2).

    :param x: Samples, shape (n, p).
    :type x: np.ndarray

    :param y: Samples, shape (m, p).
    :type y: np.ndarray

    :param gamma: The spread, positive. Small = smooth boundary, large = very local influence (can over-fit).
    :type gamma: float

    :return: The Gram matrix, shape (n, m).
    :rtype: np.ndarray

    :raises ValueError: If gamma is not positive, or the inputs do not have the same number of features.
    """
    if not isinstance(gamma, (int, float)) or isinstance(gamma, bool):
        raise TypeError("gamma must be a number.")
    if gamma <= 0:
        raise ValueError("gamma must be bigger than zero.")
    a, b = _check_matrices(x, y)
    # ||x - x'||^2 = ||x||^2 + ||x'||^2 - 2 x . x'   (no root needed, and no Python loop over the pairs)
    squared_distances: np.ndarray = (a ** 2).sum(axis=1)[:, None] + (b ** 2).sum(axis=1)[None, :] - 2 * (a @ b.T)
    return np.exp(-gamma * np.maximum(squared_distances, 0.0))      # maximum: rounding can give -1e-16


def sigmoid_kernel(x: np.ndarray, y: np.ndarray, gamma: float = 0.1, coef0: float = 0.0) -> np.ndarray:
    """
    Sigmoid kernel K(x, x') = tanh(gamma * x . x' + c). The output is between -1 and 1.
    It is not a valid (positive semi-definite) kernel for every gamma and c, so it is the least reliable one.

    :param x: Samples, shape (n, p).
    :type x: np.ndarray

    :param y: Samples, shape (m, p).
    :type y: np.ndarray

    :param gamma: The gain (the alpha of the course), called gamma in scikit-learn.
    :type gamma: float

    :param coef0: The shift c.
    :type coef0: float

    :return: The Gram matrix, shape (n, m).
    :rtype: np.ndarray

    :raises ValueError: If the inputs do not have the same number of features.
    """
    a, b = _check_matrices(x, y)
    return np.tanh(gamma * (a @ b.T) + coef0)


def gram_matrix(x: np.ndarray, kernel=linear_kernel) -> np.ndarray:
    """
    The n x n table of all the pairwise similarities K_ij = K(x_i, x_j). It is symmetric, and it is all a kernel SVM
    needs from the data.

    :param x: Training samples, shape (n, p).
    :type x: np.ndarray

    :param kernel: A function kernel(x, y) -> matrix, for example ``rbf_kernel`` or ``lambda a, b: rbf_kernel(a, b, gamma=2)``.
    :type kernel: callable

    :return: The Gram matrix, shape (n, n).
    :rtype: np.ndarray

    :raises TypeError: If kernel is not callable.
    """
    if not callable(kernel):
        raise TypeError("kernel must be a function kernel(x, y) that returns a matrix.")
    return kernel(x, x)
