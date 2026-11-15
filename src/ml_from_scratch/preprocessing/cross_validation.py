import numpy as np


def k_fold_indices(n_samples: int, n_splits: int = 5, shuffle: bool = True, random_state: int | None = 29) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Split the row numbers ``0 .. n_samples - 1`` into ``n_splits`` folds.

    Every fold is used once as the validation part, while the other folds are the training part.

    :param n_samples: Number of rows of the dataset.
    :type n_samples: int

    :param n_splits: Number of folds.
    :type n_splits: int

    :param shuffle: Shuffle the row numbers before cutting them into folds.
    :type shuffle: bool

    :param random_state: Seed of the shuffle.
    :type random_state: int | None

    :returns: A list of ``(train_rows, validation_rows)`` pairs, one pair per fold.
    :rtype: list[tuple[numpy.ndarray, numpy.ndarray]]

    :raises TypeError: If ``n_samples`` or ``n_splits`` is not an integer.
    :raises ValueError: If ``n_splits`` is smaller than 2 or bigger than ``n_samples``.
    """
    if not isinstance(n_samples, int) or isinstance(n_samples, bool):
        raise TypeError("n_samples must be an integer.")
    if not isinstance(n_splits, int) or isinstance(n_splits, bool):
        raise TypeError("n_splits must be an integer.")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if n_splits > n_samples:
        raise ValueError("n_splits must not be bigger than the number of samples.")

    rows = np.arange(n_samples)
    if shuffle:
        np.random.default_rng(random_state).shuffle(rows)

    folds = np.array_split(rows, n_splits)           # the first folds get one extra row when it does not divide
    splits = []
    for i, validation_rows in enumerate(folds):
        train_rows = np.concatenate([fold for j, fold in enumerate(folds) if j != i])
        splits.append((np.sort(train_rows), np.sort(validation_rows)))
    return splits
