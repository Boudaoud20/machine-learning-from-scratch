import numpy as np
import pandas as pd


class DecisionStump:
    """
    A decision tree with only one split (a stump), the weak learner of AdaBoost.

    A numeric feature is cut at a threshold, a categorical feature gets one branch per category.
    Every branch predicts its heaviest class. The split with the smallest weighted error wins.
    """

    def fit(self, x: pd.DataFrame, y: pd.Series, sample_weight: np.ndarray | None = None) -> None:
        """
        Fit the stump to the training data.

        :param x: Training features, with one sample per row. Numeric and categorical columns can be mixed.
        :type x: pandas.DataFrame

        :param y: Class label for each row in ``x``.
        :type y: pandas.Series

        :param sample_weight: Importance of each row (AdaBoost changes it at every round). Equal weights by default.
        :type sample_weight: numpy.ndarray or None

        :returns: none. The split is stored in ``feature_``, ``kind_`` and the branch attributes.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the data is empty, the row counts or indices do not match, missing values are found,
                            or the weights are wrong.
        """
        if not isinstance(x, pd.DataFrame):
            raise TypeError("x must be a pandas DataFrame.")
        if not isinstance(y, pd.Series):
            raise TypeError("y must be a pandas Series.")
        if x.empty:
            raise ValueError("x must not be empty.")
        if len(x) != len(y):
            raise ValueError("x and y must contain the same number of samples (rows).")
        if y.isna().any() or x.isna().any().any():
            raise ValueError("x and y must not contain missing values.")

        n_samples = len(y)
        if sample_weight is None:
            weights = np.full(n_samples, 1.0 / n_samples)
        else:
            weights = np.asarray(sample_weight, dtype=float)
            if weights.shape != (n_samples,):
                raise ValueError("sample_weight must have one weight per row.")
            if (weights < 0).any() or weights.sum() <= 0:
                raise ValueError("sample_weight must not be negative and must not be all zero.")

        self.classes_, target = np.unique(y.to_numpy(), return_inverse=True)
        target = target.reshape(-1)
        n_classes = len(self.classes_)
        total_weight = weights.sum()
        self.default_class_ = self.classes_[np.bincount(target, weights=weights, minlength=n_classes).argmax()]

        best_error = np.inf
        for name in x.columns:
            column = x[name]
            if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
                found = self._best_numeric_cut(column.to_numpy(dtype=float), target, weights, n_classes)
                kind = "numeric"
            else:
                found = self._best_categorical_split(column, target, weights, n_classes)
                kind = "categorical"
            if found is not None and found[0] < best_error - 1e-15:       # the first feature wins a tie
                best_error, self.feature_, self.kind_, details = found[0], name, kind, found[1:]

        if best_error == np.inf:
            # all columns are constant, predict the heaviest class
            self.feature_, self.kind_ = x.columns[0], "constant"
            self.error_ = float(total_weight - np.bincount(target, weights=weights, minlength=n_classes).max()) / total_weight
            return

        self.error_ :float = best_error / total_weight          # weighted error of the stump on the training data
        if self.kind_ == "numeric":
            self.threshold_, left, right = details
            self.left_class_, self.right_class_ = self.classes_[left], self.classes_[right]
        else:
            self.branches_ = {category: self.classes_[index] for category, index in details[0].items()}


    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """
        Predict the class label for each row in ``x``.

        :param x: Samples to classify. The feature used by the stump must be present.
        :type x: pandas.DataFrame

        :returns: Predicted labels, in the same row order as ``x``.
        :rtype: numpy.ndarray

        :raises TypeError: If ``x`` is not a pandas DataFrame.
        :raises ValueError: If the model has not been fitted, the feature is missing, or ``x`` contains missing values.
        """
        if not isinstance(x, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if not hasattr(self, "kind_"):
            raise ValueError("The model must be fitted before prediction.")
        if self.feature_ not in x.columns:
            raise ValueError(f"Missing required features: {[self.feature_]}")
        if x[self.feature_].isna().any():
            raise ValueError("X must not contain missing values.")

        values = x[self.feature_].to_numpy()
        if self.kind_ == "numeric":
            return np.where(values <= self.threshold_, self.left_class_, self.right_class_)
        if self.kind_ == "categorical":
            # unseen category gets the heaviest class
            return np.asarray([self.branches_.get(value, self.default_class_) for value in values])
        return np.full(len(x), self.default_class_)


    @staticmethod
    def _best_numeric_cut(values: np.ndarray, target: np.ndarray, weights: np.ndarray, n_classes: int):
        """
        Try every cut between two neighbour values of a numeric column.

        :returns: (weighted error, threshold, left class index, right class index) or None if the column is constant.
        """
        order = np.argsort(values, kind="stable")
        sorted_values = values[order]
        weighted = np.zeros((len(values), n_classes))
        weighted[np.arange(len(values)), target[order]] = weights[order]
        left_counts = np.cumsum(weighted, axis=0)                 # class weights of the first i + 1 samples
        cuts = np.flatnonzero(sorted_values[:-1] < sorted_values[1:])
        if cuts.size == 0:
            return None

        left = left_counts[cuts]
        right = left_counts[-1] - left
        error = (left.sum(axis=1) - left.max(axis=1)) + (right.sum(axis=1) - right.max(axis=1))
        error = np.maximum(error, 0.0)                            # rounding can give -1e-16
        i = int(error.argmin())
        threshold = (sorted_values[cuts[i]] + sorted_values[cuts[i] + 1]) / 2
        if threshold >= sorted_values[cuts[i] + 1]:
            threshold = sorted_values[cuts[i]]
        return float(error[i]), float(threshold), int(left[i].argmax()), int(right[i].argmax())


    @staticmethod
    def _best_categorical_split(column: pd.Series, target: np.ndarray, weights: np.ndarray, n_classes: int):
        """
        One branch per category, every branch predicts its heaviest class.

        :returns: (weighted error, {category: class index}) or None if the column has only one category.
        """
        codes, categories = pd.factorize(column)
        if len(categories) < 2:
            return None
        table = np.bincount(codes * n_classes + target, weights=weights, minlength=len(categories) * n_classes)
        table = table.reshape(len(categories), n_classes)         # weight of every (category, class) pair
        error = max(weights.sum() - table.max(axis=1).sum(), 0.0)  # rounding can give -1e-16
        return float(error), {category: int(table[i].argmax()) for i, category in enumerate(categories)}
