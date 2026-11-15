import numpy as np
import pandas as pd

from ml_from_scratch.supervised.classification.decision_stump import DecisionStump
from ml_from_scratch.supervised.ensemble._utils import (
    accepts_sample_weight, check_factory, check_positive_int, check_seed, validate_training_data,
)


class AdaBoostClassifier:
    """
    AdaBoost for two classes, like the algorithm of the course.

        1. all the rows start with the same weight 1/m
        2. for t = 1 ... T:
             train a weak model with the weights
             e = weight of the rows that it gets wrong (stop if e >= 0.5)
             alpha = 1/2 * ln((1 - e) / e)
             weight of a row = weight * exp(-alpha * y * h(x)), then divide all the weights by their sum
        3. the prediction is the sign of the sum of alpha * h(x)

    If the fit of the weak model has a sample_weight argument it gets the weights. If not, the training rows are
    drawn with a probability equal to their weight.
    """
    def __init__(self, make_model=None, n_estimators: int = 50, random_state: int = 29) -> None:
        """
        :param make_model: A function without arguments that returns a NEW weak model. A decision stump by default.
        :param n_estimators: Maximum number of rounds T.
        :param random_state: Seed of the weighted sampling (only used when the weak model cannot take weights).
        """
        self.make_model = make_model if make_model is not None else DecisionStump
        check_factory("make_model", self.make_model)
        self.n_estimators : int= n_estimators
        self.random_state : int= random_state

    @property
    def n_estimators(self)->int:
        return self._n_estimators

    @n_estimators.setter
    def n_estimators(self, n_estimators:int)->None:
        self._n_estimators :int = check_positive_int("n_estimators", n_estimators)

    @property
    def random_state(self)->int:
        return self._random_state

    @random_state.setter
    def random_state(self, random_state:int)->None:
        self._random_state :int = check_seed(random_state)


    def fit(self, x: pd.DataFrame, y: pd.Series) -> None:
        """
        Train the weak models, one after the other.

        :param x: Training features, with one sample per row.
        :type x: pandas.DataFrame

        :param y: Class label of each row in ``x`` (exactly two different classes).
        :type y: pandas.Series

        :returns: none. The models are stored in ``self.estimators_`` and their weights alpha in ``self.alphas_``.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the data is invalid, there are not exactly two classes, or the first weak
                            model is already worse than random guessing.
        """
        validate_training_data(x, y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("AdaBoostClassifier needs exactly two classes.")

        rows_n: int = len(x)
        target = np.where(y.to_numpy() == self.classes_[1], 1, -1)      # classes to +1 / -1
        weights = np.full(rows_n, 1 / rows_n)                           # equal weights
        rng = np.random.default_rng(self.random_state)
        self.estimators_, self.alphas_ = [], []

        for _ in range(self.n_estimators):
            model = self.make_model()
            if accepts_sample_weight(model):
                model.fit(x, y, sample_weight=weights)
            else:
                rows = rng.choice(rows_n, size=rows_n, p=weights)        # heavy rows are drawn more often
                model.fit(x.iloc[rows].reset_index(drop=True), y.iloc[rows].reset_index(drop=True))

            predictions = self._to_sign(model.predict(x))
            error = weights[predictions != target].sum()
            if error >= 0.5:
                break                                                    # not better than a coin
            error = max(error, 1e-10)                                    # error 0 would divide by zero
            alpha = 0.5 * np.log((1 - error) / error)

            self.estimators_.append(model)
            self.alphas_.append(alpha)
            weights = weights * np.exp(-alpha * target * predictions)    # wrong rows get heavier
            weights = weights / weights.sum()                            # sum to 1
            if error <= 1e-10:
                break                                                    # perfect model, stop

        if not self.estimators_:
            raise ValueError("The weak model is not better than random guessing, AdaBoost cannot learn from it.")


    def decision_function(self, x: pd.DataFrame) -> np.ndarray:
        """
        The weighted sum ``H(x) = sum(alpha_t * h_t(x))`` of the votes (+1 or -1) of the models.

        :param x: Samples to score.
        :type x: pandas.DataFrame

        :returns: One score per row. Positive means the second class (``classes_[1]``).
        :rtype: numpy.ndarray

        :raises TypeError: If ``x`` is not a pandas DataFrame.
        :raises ValueError: If the model has not been fitted.
        """
        if not isinstance(x, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if not hasattr(self, "estimators_"):
            raise ValueError("The model must be fitted before prediction.")
        score = np.zeros(len(x))
        for model, alpha in zip(self.estimators_, self.alphas_):
            score += alpha * self._to_sign(model.predict(x))
        return score


    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """
        Predict the class label for each row in ``x``.

        :param x: Samples to classify.
        :type x: pandas.DataFrame

        :returns: ``classes_[1]`` where the weighted sum is zero or positive, ``classes_[0]`` where it is negative.
        :rtype: numpy.ndarray

        :raises TypeError: If ``x`` is not a pandas DataFrame.
        :raises ValueError: If the model has not been fitted.
        """
        return np.where(self.decision_function(x) >= 0, self.classes_[1], self.classes_[0])


    def _to_sign(self, labels) -> np.ndarray:
        return np.where(np.asarray(labels) == self.classes_[1], 1, -1)
