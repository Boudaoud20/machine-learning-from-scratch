import numpy as np


def _contingency(labels_true: np.ndarray, labels_pred: np.ndarray) -> np.ndarray:
    """The table that counts the samples of every (true class, cluster) pair."""
    true: np.ndarray = np.asarray(labels_true)
    pred: np.ndarray = np.asarray(labels_pred)
    if true.ndim != 1 or pred.ndim != 1:
        raise ValueError("labels_true and labels_pred must be one-dimensional arrays.")
    if true.shape != pred.shape:
        raise ValueError("labels_true and labels_pred must contain the same number of samples.")
    if true.size == 0:
        raise ValueError("Input arrays must not be empty.")
    _, true_codes = np.unique(true, return_inverse=True)
    _, pred_codes = np.unique(pred, return_inverse=True)
    table = np.zeros((true_codes.max() + 1, pred_codes.max() + 1))
    np.add.at(table, (true_codes, pred_codes), 1)
    return table


def _pairs(counts: np.ndarray) -> np.ndarray:
    """Number of pairs that can be made with ``counts`` samples: n (n - 1) / 2."""
    return counts * (counts - 1) / 2


def rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """
    Rand index (TP + TN) / (TP + FP + FN + TN) over all the pairs of samples. A random clustering already gets a high
    value (many pairs are correctly in different clusters), this is why the adjusted version exists.

    :param labels_true: The true class of each sample.
    :type labels_true: np.ndarray

    :param labels_pred: The cluster of each sample.
    :type labels_pred: np.ndarray

    :return: The index, between 0 and 1.
    :rtype: float

    :raises ValueError: If the arrays are not one-dimensional, are empty or have different lengths.
    """
    table = _contingency(labels_true, labels_pred)
    n = table.sum()
    if n < 2:
        return 1.0
    both_same = _pairs(table).sum()                                          # TP: same class and same cluster
    true_same = _pairs(table.sum(axis=1)).sum()                              # TP + FN
    pred_same = _pairs(table.sum(axis=0)).sum()                              # TP + FP
    total = _pairs(n)
    both_different = total - true_same - pred_same + both_same               # TN
    return float((both_same + both_different) / total)


def adjusted_rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """
    Adjusted Rand index ARI = (RI - E[RI]) / (max(RI) - E[RI]): the Rand index corrected for the chance.
    1 for identical clusterings, about 0 for random labels, negative if worse than random.

    :param labels_true: The true class of each sample.
    :type labels_true: np.ndarray

    :param labels_pred: The cluster of each sample.
    :type labels_pred: np.ndarray

    :return: The index, 1 at most.
    :rtype: float

    :raises ValueError: If the arrays are not one-dimensional, are empty or have different lengths.
    """
    table = _contingency(labels_true, labels_pred)
    n = table.sum()
    if n < 2:
        return 1.0
    index = _pairs(table).sum()
    true_sum = _pairs(table.sum(axis=1)).sum()
    pred_sum = _pairs(table.sum(axis=0)).sum()
    expected = true_sum * pred_sum / _pairs(n)
    maximum = (true_sum + pred_sum) / 2
    if maximum == expected:
        return 1.0                                                           # both clusterings are trivial (one cluster, or all alone)
    return float((index - expected) / (maximum - expected))


def entropy(labels: np.ndarray) -> float:
    """
    Entropy H = - sum P(i) log P(i) of a clustering (natural logarithm).

    :param labels: The cluster (or class) of each sample.
    :type labels: np.ndarray

    :return: The entropy, 0 when there is only one cluster.
    :rtype: float

    :raises ValueError: If labels is not a one-dimensional array or is empty.
    """
    values = np.asarray(labels)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("labels must be a one-dimensional array that is not empty.")
    _, counts = np.unique(values, return_counts=True)
    probabilities = counts / counts.sum()
    return float(-np.sum(probabilities * np.log(probabilities)))


def mutual_information(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """
    Mutual information MI = sum P(i, j) log (P(i, j) / (P(i) P(j))) (natural logarithm): how much the cluster tells about the class.
    0 if they are independent. It is not normalized, its maximum depends on the data (see ``normalized_mutual_information``).

    :param labels_true: The true class of each sample.
    :type labels_true: np.ndarray

    :param labels_pred: The cluster of each sample.
    :type labels_pred: np.ndarray

    :return: The mutual information, 0 or more.
    :rtype: float

    :raises ValueError: If the arrays are not one-dimensional, are empty or have different lengths.
    """
    table = _contingency(labels_true, labels_pred)
    joint = table / table.sum()
    rows = joint.sum(axis=1, keepdims=True)
    columns = joint.sum(axis=0, keepdims=True)
    filled = joint > 0                                                       # 0 * log 0 is 0
    return float(np.sum(joint[filled] * np.log(joint[filled] / (rows @ columns)[filled])))


def normalized_mutual_information(labels_true: np.ndarray, labels_pred: np.ndarray, average_method: str = "arithmetic") -> float:
    """
    Normalized mutual information, between 0 (independent) and 1 (the same partition).
    ``"arithmetic"``: 2 MI / (H(U) + H(V)). ``"geometric"``: MI / sqrt(H(U) H(V)).

    :param labels_true: The true class of each sample.
    :type labels_true: np.ndarray

    :param labels_pred: The cluster of each sample.
    :type labels_pred: np.ndarray

    :param average_method: ``"arithmetic"`` (the default of scikit-learn) or ``"geometric"``.
    :type average_method: str

    :return: The score, between 0 and 1.
    :rtype: float

    :raises ValueError: If average_method is not known, or the arrays are not one-dimensional, are empty or have different lengths.
    """
    if average_method not in ["arithmetic", "geometric"]:
        raise ValueError('average_method must be "arithmetic" or "geometric".')
    information = mutual_information(labels_true, labels_pred)
    h_true, h_pred = entropy(labels_true), entropy(labels_pred)
    if h_true == 0 and h_pred == 0:
        return 1.0                                                           # one cluster against one class
    normalizer = (h_true + h_pred) / 2 if average_method == "arithmetic" else np.sqrt(h_true * h_pred)
    if normalizer == 0:
        return 0.0
    return float(information / normalizer)
