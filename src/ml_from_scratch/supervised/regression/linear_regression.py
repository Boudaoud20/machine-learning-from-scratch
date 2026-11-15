import numpy as np
import pandas as pd
from numpy.typing import NDArray
from ml_from_scratch.c_backend.gradient_descent import gd_fit

class LinearRegression:
    FloatArray = NDArray[np.float64]

    def __init__(self,learning_rate:float = 0.04,iteration_count:int=1000, random_state:int|None=None,
                 approach:str="python", n_threads:int=1) ->None:
        self.learning_rate:float = learning_rate
        self.iteration_count: int= iteration_count
        self.random_state = random_state
        self.approach = approach
        self.n_threads = n_threads
        self.weights: np.ndarray  = np.array([])
        self.bias: float | None = None

    @property
    def learning_rate(self) -> float:
        return self._learning_rate
    
    @learning_rate.setter
    def learning_rate(self, value: float) -> None:
        if not isinstance(value, (float, int)):
            raise TypeError("Learning rate must be a float or int.")
        if value <= 0:
            raise ValueError("Learning rate must be positive.")
        self._learning_rate = value

    @property
    def iteration_count(self) -> int:
        return self._iteration_count

    @iteration_count.setter
    def iteration_count(self, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("Iteration count must be an integer.")
        
        if value <= 0:
            raise ValueError("Iteration count must be a positive integer.")
        self._iteration_count = value


    @property
    def random_state(self) -> int | None:
        return self._random_state

    @random_state.setter
    def random_state(self, value: int | None) -> None:
        if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
            raise TypeError("random_state must be an integer or None.")
        if value is not None and value < 0:
            raise ValueError("random_state must be a non-negative integer.")
        self._random_state = value

    @property
    def approach(self) -> str:
        return self._approach

    @approach.setter
    def approach(self, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError("approach must be a string.")
        if value not in ("python", "numpy", "c"):
            raise ValueError('approach must be "python", "numpy" or "c".')
        self._approach = value

    @property
    def n_threads(self) -> int:
        return self._n_threads

    @n_threads.setter
    def n_threads(self, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("n_threads must be an integer.")
        if value < 1:
            raise ValueError("n_threads must be at least 1.")
        self._n_threads = value


    def fit(self, x: pd.DataFrame, y_true: pd.Series) -> None:
        """

        """
        if x.ndim != 2:
            raise ValueError(
            "Input must be a two-dimensional array."
        )
        arr: np.ndarray= x.to_numpy(dtype=float)
        y_arr: np.ndarray= y_true.to_numpy(dtype=float)

        if arr.shape[0] != y_true.shape[0]:
            raise ValueError("X and y_true must contain the same number of samples.")

        if arr.shape[0] == 0:
            raise ValueError("Training data must not be empty.")
        
        features_count:int = arr.shape[1]
        rnd = np.random.default_rng(self.random_state)
        
        weights: list[float] = [rnd.random() for _ in range(features_count)]  
        bias:float = rnd.random()
        self.weights = np.array(weights)
        self.bias = bias  

        
        if self.approach == "python":
            for _ in range(self.iteration_count):
                y_pred: list[float]= []
                for row in arr:
                    y = np.dot(row,self.weights) + self.bias
                    y_pred.append(y)
                self._gradient_descent(x=arr,y_pred=np.array(y_pred), y_true= y_arr)
        else:
            self._fit_fast(arr, y_arr)

    def _fit_fast(self, x: np.ndarray, y_true: np.ndarray) -> None:
        """
        Train without a Python loop over the rows.

        approach "numpy": one matrix product per iteration.
        approach "c": the whole gradient descent runs in C with OpenMP (n_threads threads).
        """
        if self.approach == "c":
            self.weights, self.bias = gd_fit(x, y_true, self.weights, self.bias, self.learning_rate,
                                             self.iteration_count, self.n_threads, logistic=False)
            return
        for _ in range(self.iteration_count):
            y_pred = x @ self.weights + self.bias
            self._gradient_descent(x=x, y_pred=y_pred, y_true=y_true)

    def predict(self, x: FloatArray) -> np.ndarray:
        """
        This method predicts the target values for the given input features using the learned weights and bias.

        :param X: A numpy array of shape (n_samples, n_features) representing the input features.
        :return: A numpy array, containing the predicted target values.

        :raises ValueError: If the model has not been fitted yet or if the input features do not match the number of weights.
        :raises Tyy.shapepeError: If the input is not a numpy array.

        :returns: A numpy array of predicted target values.
        :rtype: np.ndarray
        """
        if isinstance(x, pd.DataFrame):
            x = x.to_numpy(dtype=float)                  # the trees take a DataFrame, so these models accept one too
        if self.weights.size == 0 or self.bias == None:
            raise ValueError("Model has not been fitted yet.")
        features_n = 1 if len(x.shape) == 1 else x.shape[1]
        if features_n != len(self.weights):
            raise ValueError("Input features do not match the number of weights.")
        
        return np.dot(x, self.weights) + self.bias

    def _gradient_descent(self, x: np.ndarray, y_pred: np.ndarray, y_true: np.ndarray) -> None:
        """
        This method performs a single step of gradient descent to update the model's weights based on the predicted and true values.

        :param y_pred: A numpy array of predicted target values.
        :type y_pred: np.ndarray

        :param y_true: A numpy array of true target values.
        :type y_true: np.ndarray

        :raises ValueError: If the shapes of y_pred and y_true do not match.

        :returns: none
        :rtype: None
        """
        if y_pred.shape != y_true.shape:
            raise ValueError("Predicted and true values must have the same shape.")
        
        if len(self.weights) ==0 or self.bias is None:
            raise ValueError("Model parameters have not been initialized.")
        
        row_count: int = y_true.shape[0]

        errors: np.ndarray = y_pred - y_true

        gradient_weights:LinearRegression.FloatArray = (2 / row_count) * (x.T @ errors)
        gradient_bias:float = (2 / row_count) * np.sum(errors)

        self.weights -= self.learning_rate * gradient_weights
        self.bias -= self.learning_rate * gradient_bias