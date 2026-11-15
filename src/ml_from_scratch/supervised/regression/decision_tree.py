import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ctypes
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from ml_from_scratch.supervised.feature_sampling import check_max_features, count_features


_LIBRARY = None


def _load_library() -> ctypes.CDLL:
    """
    Load the C library once (c_backend/src/dt.so, made by c_backend/build.sh).

    The path comes from this file, so it works on every machine. The variable ML_FROM_SCRATCH_DT_LIB can point to another build.
    """
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY

    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    default = Path(__file__).resolve().parents[2] / "c_backend" / "src" / f"dt{suffix}"
    path = Path(os.environ.get("ML_FROM_SCRATCH_DT_LIB", default))
    if not path.exists():
        raise FileNotFoundError(f"{path} was not found. Build it first: sh src/ml_from_scratch/c_backend/build.sh")

    lib = ctypes.CDLL(str(path))
    int_p = ctypes.POINTER(ctypes.c_int)

    # first version: one call per (node, feature)
    lib.entropy.argtypes = [int_p, ctypes.c_int, ctypes.c_int]
    lib.entropy.restype = ctypes.c_double
    lib.information_gain.argtypes = [int_p, int_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double]
    lib.information_gain.restype = ctypes.c_double

    # batched version: one call per node, OpenMP over the features
    i32_1d = np.ctypeslib.ndpointer(np.int32, ndim=1, flags="C_CONTIGUOUS")
    i32_2d = np.ctypeslib.ndpointer(np.int32, ndim=2, flags="C_CONTIGUOUS")
    f64_1d = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
    lib.info_gain_batch.argtypes = [i32_2d, ctypes.c_int, i32_1d, i32_1d, ctypes.c_int, i32_1d, ctypes.c_int,
                                    i32_1d, ctypes.c_int, ctypes.c_int, ctypes.c_int64, f64_1d]
    lib.info_gain_batch.restype = None
    lib.get_parallel_seconds.argtypes = []
    lib.get_parallel_seconds.restype = ctypes.c_double
    lib.reset_parallel_seconds.argtypes = []
    lib.reset_parallel_seconds.restype = None

    _LIBRARY = lib
    return lib


def encode_dataset(x: pd.DataFrame, y: pd.Series) -> SimpleNamespace:
    """
    Turn the data into small integers, one time. Every feature value gets a code (red -> 0, blue -> 1 ...) and so does every class.
    A forest encodes the data once and all its trees share the result.

    :param x: Training features (categorical values).
    :type x: pandas.DataFrame

    :param y: Class label for each row in ``x``.
    :type y: pandas.Series

    :returns: An object with X (codes), y (class codes), n_values, n_classes, classes (sorted labels), categories and names.
    :rtype: types.SimpleNamespace
    """
    categories, columns = [], []
    for name in x.columns:
        codes, uniques = pd.factorize(x[name])
        columns.append(codes.astype(np.int32))
        categories.append(uniques)

    classes, y_codes = np.unique(y.to_numpy(), return_inverse=True)   # sorted classes: ties -> smallest label
    return SimpleNamespace(
        X=np.ascontiguousarray(np.column_stack(columns), dtype=np.int32),
        y=np.ascontiguousarray(y_codes.reshape(-1), dtype=np.int32),
        n_values=np.array([len(u) for u in categories], dtype=np.int32),
        n_classes=len(classes),
        classes=classes,
        categories=categories,
        names=list(x.columns),
    )


class DecisionTreeClassifier:
    """
    from sklearn.datasets import fetch_openml
    dataset = fetch_openml(name="car", version=1, as_frame=True)

    this is a dataset where all cells are str values.
    """
    def __init__(self, criterion:str="entropy", max_depth:int = 8, random_state: int=29, approach:str = "c",
                 n_threads:int = 1, parallel_threshold:int = 20000,
                 max_features:int | float | str | None = None, min_samples_split:int = 2) -> None:
        """
        :param approach: ``"python"`` (pandas only), ``"c"`` (C information gain, one call per feature) or
                         ``"c_fast"`` (data encoded once, one C call per node, OpenMP over the features).
        :param n_threads: threads used by ``"c_fast"`` for the loop over features (1 = serial).
        :param parallel_threshold: ``"c_fast"`` goes parallel only if (rows in the node) x (candidate features)
                                   is at least this value; smaller nodes stay serial.
        :param max_features: How many features a split may look at: ``None`` (all), ``"sqrt"``, ``"log2"``, an
                             integer or a fraction. A random subset is drawn at every node (Random Forest).
        :param min_samples_split: A node with fewer rows than this is not split any more.
        """
        self.criterion : str= criterion
        self.max_depth : int= max_depth
        self.random_state : int= random_state
        self.approach : str= approach
        self.n_threads : int = n_threads
        self.parallel_threshold : int = parallel_threshold
        self.max_features = max_features
        self.min_samples_split : int = min_samples_split
        self._lib = None
        self._ensure_library()

    def _ensure_library(self) -> None:
        """Load the C library if the approach needs it (the python approach does not)."""
        if self.approach != "python" and self._lib is None:
            self._lib = _load_library()
            self.entropy_func = self._lib.entropy
            self.information_gain_func = self._lib.information_gain


    @property
    def max_features(self):
        return self._max_features

    @max_features.setter
    def max_features(self, max_features)->None:
        check_max_features(max_features)
        self._max_features = max_features

    @property
    def min_samples_split(self)->int:
        return self._min_samples_split

    @min_samples_split.setter
    def min_samples_split(self, min_samples_split:int)->None:
        if not isinstance(min_samples_split, int) or isinstance(min_samples_split, bool):
            raise TypeError("min_samples_split must be integer value.")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2.")
        self._min_samples_split :int = min_samples_split

    @property
    def n_threads(self)->int:
        return self._n_threads

    @n_threads.setter
    def n_threads(self, n_threads:int)->None:
        if not isinstance(n_threads, int) or isinstance(n_threads, bool):
            raise TypeError("n_threads must be an integer.")
        if n_threads < 1:
            raise ValueError("n_threads must be at least 1.")
        self._n_threads :int = n_threads

    @property
    def parallel_threshold(self)->int:
        return self._parallel_threshold

    @parallel_threshold.setter
    def parallel_threshold(self, parallel_threshold:int)->None:
        if not isinstance(parallel_threshold, int) or isinstance(parallel_threshold, bool):
            raise TypeError("parallel_threshold must be an integer.")
        if parallel_threshold < 0:
            raise ValueError("parallel_threshold must not be negative.")
        self._parallel_threshold :int = parallel_threshold

    @property
    def approach(self)->str:
        return self._approach

    @approach.setter
    def approach(self, approach:str)->None:
        if not isinstance(approach, str):
            raise TypeError("You need to enter string value as approach.")
        if approach not in ["c", "python", "c_fast"]:
            raise ValueError("This approach is not implemented.")
        self._approach :str = approach


    @property
    def criterion(self)->str:
        return self._criterion

    @criterion.setter
    def criterion(self, criterion:str)->None:
        if not isinstance(criterion, str):
            raise TypeError("You need to enter string value as criterion.")
        if criterion not in ["entropy"]: # if i have long time, i will implement gini
            raise ValueError("This criteria is not implemented.")
        self._criterion :str = criterion

    @property
    def max_depth(self)->int:
        return self._max_depth

    @max_depth.setter
    def max_depth(self, max_depth:int)->None:
        if not isinstance(max_depth, int) or isinstance(max_depth, bool):
            raise TypeError(f"{max_depth} must be integer value.")
        if max_depth <= 0:
            raise ValueError("max depth must be big strict then zero.")
        self._max_depth :int = max_depth

    
    @property
    def random_state(self)->int:
        return self._random_state
    
    @random_state.setter
    def random_state(self, random_state:int)->None:

        if not isinstance(random_state, int):
            raise TypeError(f"{random_state} must be integer value.")
        if random_state < 0:
            raise ValueError("Seed must be a non-negative integer.")
        self._random_state :int = random_state

    
    def fit(self, x: pd.DataFrame, y: pd.Series, visual:bool = False) -> None:
        """
        Fit the tree to the training data.

        :param x: Training features, with one sample per row.
        :type x: pandas.DataFrame

        :param y: Class label for each row in ``x``.
        :type y: pandas.Series

        :param visual: Reserved for a future visualization option.
        :type visual: bool

        :returns: none. The fitted tree is stored in ``self.tree_``.
        :rtype: None

        :raises TypeError: If ``x`` is not a DataFrame or ``y`` is not a Series.
        :raises ValueError: If the input data is empty, the row counts or indices do not match, or missing values are found.
        """
        if not isinstance(x, pd.DataFrame):
            raise TypeError("x must be a pandas DataFrame.")

        if not isinstance(y, pd.Series):
            raise TypeError("y must be a pandas Series.")

        if x.empty:
            raise ValueError("x must not be empty.")

        if len(x) != len(y):
            raise ValueError("x and y must contain the same number of samples (rows).")

        if not x.index.equals(y.index):
            raise ValueError("X and y must have matching indixes.")

        if y.isna().any():
            raise ValueError("y must not contain missing values.")
        if x.isna().any().any():
            raise ValueError("x must not contain missing values.")
        
        self.features_ = list(x.columns)
        self.classes_ :list = np.unique(y)

        self.default_class_ = y.mode().iloc[0]
        self._prepare_feature_choice(len(self.features_))
        self._ensure_library()
        if self.approach == "c_fast":
            self.tree_ = self._fit_fast(x, y)
        else:
            self.tree_ = self._build_tree(x=x, y=y, features=self.features_)

        x = x.reset_index(drop=True)
        y = y.reset_index(drop=True)


    def _fit_fast(self, x: pd.DataFrame, y: pd.Series):
        """
        Fast builder: encode the data one time, then use only integer arrays.

        A node is an array of row numbers, so no pandas object is created in the recursion.
        The result is the same dictionary tree as the other approaches.
        """
        data = encode_dataset(x, y)
        rows = np.arange(len(x), dtype=np.int32)
        return self._build_fast(data, rows, list(range(len(self.features_))), 0)

    def fit_encoded(self, data: SimpleNamespace, rows: np.ndarray) -> "DecisionTreeClassifier":
        """
        Fit the tree on some rows of a dataset that was already encoded with encode_dataset.

        A random forest uses this: the data is encoded one time and every tree gets its own bootstrap rows
        (a row can be repeated). Nothing is copied.

        :param data: The result of encode_dataset(x, y).
        :type data: types.SimpleNamespace

        :param rows: Row numbers of the sample (int32), repeated numbers are allowed.
        :type rows: numpy.ndarray

        :returns: The fitted tree.
        :rtype: DecisionTreeClassifier
        """
        rows = np.ascontiguousarray(rows, dtype=np.int32)
        if rows.size == 0:
            raise ValueError("rows must not be empty.")
        self._lib = _load_library()
        self.features_ = list(data.names)
        self.classes_ = data.classes
        counts = np.bincount(data.y[rows], minlength=data.n_classes)
        self.default_class_ = data.classes[int(counts.argmax())]
        self._prepare_feature_choice(len(self.features_))
        self.tree_ = self._build_fast(data, rows, list(range(len(self.features_))), 0)
        return self

    def _prepare_feature_choice(self, n_features: int) -> None:
        """Prepare the random choice of the features (nothing to do if all the features are used)."""
        self._features_per_split = count_features(self.max_features, n_features)
        self._rng = np.random.default_rng(self.random_state)

    def _candidate_features(self, features: list) -> list:
        """Features that a split can look at: all of them or a random part (the order is kept)."""
        k = self._features_per_split
        if k is None or k >= len(features):
            return features
        chosen = self._rng.choice(len(features), size=k, replace=False)
        return [features[i] for i in sorted(chosen)]

    def _build_fast(self, data, rows: np.ndarray, features: list, depth: int):
        """
        Build the subtree of one node (rows = row numbers of the node, features = column numbers).

        :returns: a subtree dictionary or a class label.
        """
        counts = np.bincount(data.y[rows], minlength=data.n_classes)
        majority = data.classes[int(counts.argmax())]
        if np.count_nonzero(counts) == 1 or depth >= self.max_depth or not features or len(rows) < self.min_samples_split:
            return majority                                          # pure node, depth limit, or no feature left

        candidates = np.asarray(self._candidate_features(features), dtype=np.int32)
        gains = np.empty(len(candidates), dtype=np.float64)
        self._lib.info_gain_batch(                                   # ONE call: the gain of every candidate feature
            data.X, data.X.shape[1], data.y, rows, len(rows), candidates, len(candidates),
            data.n_values, data.n_classes, self.n_threads, self.parallel_threshold, gains,
        )
        best = int(gains.argmax())                                   # first maximum, like max() on the dict
        if gains[best] <= 0:
            return majority

        feature = int(candidates[best])
        n_values = int(data.n_values[feature])
        values = data.X[rows, feature]
        sizes = np.bincount(values, minlength=n_values)
        sort_type = np.uint8 if n_values <= 256 else np.uint16 if n_values <= 65536 else np.int32
        grouped = rows[np.argsort(values.astype(sort_type), kind="stable")]   # rows of each category side by side
        ends = np.cumsum(sizes)

        remaining = [f for f in features if f != feature]
        branches = {}
        present = list(np.flatnonzero(sizes))
        try:
            # same order as groupby (sorted values), so every approach makes the same random choices
            # and builds the same tree even with max_features
            present.sort(key=lambda code: data.categories[feature][code])
        except TypeError:
            pass                                                     # values that cannot be sorted keep the code order
        for code in present:
            child_rows = grouped[ends[code] - sizes[code]:ends[code]]
            branches[data.categories[feature][code]] = self._build_fast(data, child_rows, remaining, depth + 1)
        return {"feature": data.names[feature], "branches": branches}


    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict the class label for each row in ``X``.

        :param X: Samples to classify. All training features must be present, and missing values are not allowed.
        :type X: pandas.DataFrame

        :returns: Predicted labels, in the same row order as ``X``.
        :rtype: numpy.ndarray

        :raises TypeError: If ``X`` is not a pandas DataFrame.
        :raises ValueError: If the model has not been fitted, a required feature is missing, or ``X`` contains missing values.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        if not hasattr(self, "tree_"):
            raise ValueError("The model must be fitted before prediction.")

        missing_features = set(self.features_) - set(X.columns)

        if missing_features:
            raise ValueError(
                f"Missing required features: {sorted(missing_features)}"
            )

        if X.isna().any().any():
            raise ValueError("X must not contain missing values.")

        if self.approach == "c_fast":
            return self._predict_fast(X)

        predictions = [
            self._predict_one(sample)
            for _, sample in X.iterrows()
        ]
        return np.asarray(predictions)

    def _predict_fast(self, X: pd.DataFrame) -> np.ndarray:
        """Predict all the rows together, at every node the rows are split by the value of the feature."""
        columns = {name: X[name].to_numpy() for name in self.features_}
        predictions = np.empty(len(X), dtype=object)
        self._predict_rows(self.tree_, columns, np.arange(len(X)), predictions)
        return np.asarray(predictions.tolist())

    def _predict_rows(self, node, columns: dict, rows: np.ndarray, predictions: np.ndarray) -> None:
        if not isinstance(node, dict):
            predictions[rows] = node                                 # leaf: all these rows get its class
            return

        values = columns[node["feature"]][rows]
        known = np.zeros(len(rows), dtype=bool)
        for value, branch in node["branches"].items():
            goes_here = values == value
            known |= goes_here
            if goes_here.any():
                self._predict_rows(branch, columns, rows[goes_here], predictions)
        predictions[rows[~known]] = self.default_class_              # a value that the tree never saw

    def _predict_one(self, sample: pd.Series):
        """
        Follow the tree to predict one sample's class.

        :param sample: A sample indexed by feature name.
        :type sample: pandas.Series
        
        :returns: The predicted class label.
        :rtype: object
        """
        node = self.tree_

        while isinstance(node, dict):
            feature = node["feature"]
            value = sample[feature]

            if value not in node["branches"]:
                return self.default_class_

            node = node["branches"][value]
        return node

    def _build_tree(self,  x: pd.DataFrame, y: pd.Series, features:list, depth:int =0):
        """
        Build the tree for the current subset of the training data.

        :param x: Feature rows for the current node.
        :type x: pandas.DataFrame

        :param y: Target labels for those rows.
        :type y: pandas.Series

        :param features: Features that can still be used for splitting.
        :type features: list[str]

        :param depth: Current depth of the node. The root starts at zero.
        :type depth: int

        :returns: A subtree dictionary or a class label.
        :rtype: dict or object
        """
        if y.nunique() == 1:
            return y.iloc[0] # leaf
        
        if depth >= self.max_depth or not features or len(y) < self.min_samples_split:
            return y.mode().iloc[0] # vote
        
        gains = { # calculating IG for each feature
            feature: self.information_gain(x, y, feature)
            for feature in self._candidate_features(features)
        }

        best_feature = max(gains, key=gains.get) # select big IG values

        if gains[best_feature] <= 0: # IG<= 0
            return y.mode().iloc[0]
        
        tree = {#create a node
            "feature": best_feature,
            "branches": {}
        }

        remaining_features = [
            feature for feature in features
            if feature != best_feature
        ]
        # splitting 
        for value, indexes in x.groupby(best_feature).groups.items():
            x_subset = x.loc[indexes]
            y_subset = y.loc[indexes]

            tree["branches"][value] = self._build_tree(x=x_subset,y=y_subset, features=remaining_features, depth=depth + 1)
        return tree
        
        
        

    def entropy(self, y: pd.Series) -> float:
        """
        Calculate the entropy of the target labels.

        :param y: Target class labels.
        :type y: pandas.Series

        :returns: Entropy of the labels, measured in bits.
        :rtype: float

        :raises ValueError: If ``y`` is empty or contains missing values.
        """
        if y.empty:
            raise ValueError("y must not be empty.")
        if y.isna().any():
            raise ValueError("y must not contain missing values.")
        
        rows_n: int = y.shape[0]
        labels: pd.Series = y.value_counts() # this is a series with index as label and value as count of that label.
        labels = labels[labels > 0] # fix log2(0) error

        if self.approach == "c":
            labels_array = labels.to_numpy(dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int))
            result: float = self.entropy_func(labels_array, len(labels), rows_n)
            return result
        else:
            result:float = 0.0
            for i in range(labels.shape[0]):
                probability = labels.iloc[i] / rows_n # The frequency of specific label divied by total rows.
                result += probability * np.log2(probability)
            return -result



    def information_gain(self,x: pd.DataFrame, y: pd.Series, feature: str) -> float: 
        """
        Calculating ``information gain`` for the selected feature.

        :param x: Feature DataFrame aligned by index with ``y``.
        :type x: pandas.DataFrame

        :param y: Target class labels.
        :type y: pandas.Series

        :param feature: Name of the categorical feature to evaluate.
        :type feature: str

        :returns: Information gain for this feature.
        :rtype: float

        :raises ValueError: If the feature is missing, ``x`` is empty, row counts or indices do not match, or the target or selected feature has missing values.
        """
        if not(feature in x.columns):
            raise ValueError(f"{feature} is not exist.")
        if len(x) != len(y):
            raise ValueError("X and y must contain the same number of samples.")

        if not x.index.equals(y.index):
            raise ValueError("X and y must have matching indxes.")

        if x.empty:
            raise ValueError("X must not be empty.")

        if y.isna().any():
            raise ValueError("y must not contain missing values.")

        if x[feature].isna().any():
            raise ValueError(f"Feature '{feature}' must not contain missing values.")
        
        
        if self.approach == "c":
        
            """ 
            A dense integer code assigns each category a compact ID:
            red → 0, blue → 1, green → 2. It uses one integer per value, 
            but those numbers are just labels—not an order or measure.
            """

            # Encode the feature categories as integers.
            feature_codes, feature_categories = pd.factorize(
                x[feature],
                sort=False
            )

            # Encode target classes as integers.
            target_codes, target_classes = pd.factorize(
                y,
                sort=False
            )

            # Convert to contiguous int32 NumPy arrays.
            feature_array = np.ascontiguousarray(
                feature_codes,
                dtype=np.int32
            )

            target_array = np.ascontiguousarray(
                target_codes,
                dtype=np.int32
            )

            # Get dimensions.
            n_samples = len(y)
            n_categories = len(feature_categories)
            n_classes = len(target_classes)

            # Calculate target entropy using C.
            target_entropy = self.entropy(y)

            # Get pointers to the NumPy arrays.
            feature_ptr = feature_array.ctypes.data_as(
                ctypes.POINTER(ctypes.c_int)
            )

            target_ptr = target_array.ctypes.data_as(
                ctypes.POINTER(ctypes.c_int)
            )

            # Calculate information gain using C/OpenMP.
            gain = self.information_gain_func(
                feature_ptr,
                target_ptr,
                n_samples,
                n_categories,
                n_classes,
                target_entropy
            )
        else:
            rows_n: int = y.shape[0]
            weighted_entropy: float = 0.0

            for _, indexes in x.groupby(feature).groups.items():

                # grouby groups the DataFrame by the unique values.

                # groups is a dictionary where the keys are the unique values of the feature, 
                # and the values are the indexes of the rows that have that value.

                # items() returns (feaure_value, indexes) pairs.

                y_subset: pd.Series = y.loc[indexes]
                weight: float = len(y_subset) / rows_n
                subset_entropy: float = self.entropy(y_subset)
                weighted_entropy += weight * subset_entropy

            gain:float = self.entropy(y) -weighted_entropy
        return gain


class DecisionTreeRegressor:
    """A CART regression tree that minimizes the squared error at each split."""

    def __init__(
        self,
        max_depth: int = 8,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        random_state: int = 29,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    @property
    def max_depth(self) -> int:
        return self._max_depth

    @max_depth.setter
    def max_depth(self, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("max_depth must be an integer.")
        if value < 1:
            raise ValueError("max_depth must be at least 1.")
        self._max_depth = value

    @property
    def min_samples_split(self) -> int:
        return self._min_samples_split

    @min_samples_split.setter
    def min_samples_split(self, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("min_samples_split must be an integer.")
        if value < 2:
            raise ValueError("min_samples_split must be at least 2.")
        self._min_samples_split = value

    @property
    def min_samples_leaf(self) -> int:
        return self._min_samples_leaf

    @min_samples_leaf.setter
    def min_samples_leaf(self, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("min_samples_leaf must be an integer.")
        if value < 1:
            raise ValueError("min_samples_leaf must be at least 1.")
        self._min_samples_leaf = value

    @property
    def max_features(self):
        return self._max_features

    @max_features.setter
    def max_features(self, value) -> None:
        check_max_features(value)
        self._max_features = value

    @property
    def random_state(self) -> int:
        return self._random_state

    @random_state.setter
    def random_state(self, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("random_state must be an integer.")
        if value < 0:
            raise ValueError("random_state must be non-negative.")
        self._random_state = value

    def fit(self, x: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> None:
        """Fit the tree to numeric features and a numeric target."""
        if isinstance(x, pd.DataFrame):
            if isinstance(y, pd.Series) and not x.index.equals(y.index):
                raise ValueError("X and y must have matching indexes.")
            if x.isna().any().any():
                raise ValueError("x must not contain missing values.")
            self.feature_names_in_ = list(x.columns)
            x_array = x.to_numpy(dtype=float)
        else:
            self.feature_names_in_ = None
            x_array = np.asarray(x, dtype=float)

        y_array = np.asarray(y, dtype=float)
        if x_array.ndim != 2 or x_array.shape[0] == 0 or x_array.shape[1] == 0:
            raise ValueError("x must be a non-empty two-dimensional array.")
        if y_array.ndim != 1 or y_array.size != x_array.shape[0]:
            raise ValueError("y must be one-dimensional and have one value per row in x.")
        if not np.isfinite(x_array).all() or not np.isfinite(y_array).all():
            raise ValueError("x and y must contain only finite values.")

        self.n_features_in_ = x_array.shape[1]
        self._x = np.ascontiguousarray(x_array)
        self._y = y_array
        self._features_per_split = count_features(self.max_features, self.n_features_in_)
        self._rng = np.random.default_rng(self.random_state)
        self.feature_, self.threshold_, self.left_, self.right_, self.value_ = [], [], [], [], []
        self._build(np.arange(len(y_array)), 0)
        self.feature_ = np.asarray(self.feature_, dtype=np.int64)
        self.threshold_ = np.asarray(self.threshold_, dtype=float)
        self.left_ = np.asarray(self.left_, dtype=np.int64)
        self.right_ = np.asarray(self.right_, dtype=np.int64)
        self.value_ = np.asarray(self.value_, dtype=float)

    def _candidate_features(self) -> np.ndarray:
        if self._features_per_split is None or self._features_per_split >= self.n_features_in_:
            return np.arange(self.n_features_in_)
        chosen = self._rng.choice(self.n_features_in_, size=self._features_per_split, replace=False)
        return np.sort(chosen)

    def _best_split(self, rows: np.ndarray):
        target = self._y[rows]
        centered = target - target.mean()
        parent_error = float(np.dot(centered, centered))
        best_gain, best_feature, best_threshold = 0.0, -1, 0.0

        for feature in self._candidate_features():
            order = np.argsort(self._x[rows, feature], kind="stable")
            values = self._x[rows[order], feature]
            positions = np.flatnonzero(values[:-1] < values[1:]) + 1
            positions = positions[
                (positions >= self.min_samples_leaf) &
                (positions <= len(rows) - self.min_samples_leaf)
            ]
            if positions.size == 0:
                continue

            sorted_target = centered[order]
            cumulative = np.cumsum(sorted_target)
            cumulative_sq = np.cumsum(sorted_target * sorted_target)
            left_sum = cumulative[positions - 1]
            right_sum = cumulative[-1] - left_sum
            left_sq = cumulative_sq[positions - 1]
            right_sq = cumulative_sq[-1] - left_sq
            left_error = left_sq - left_sum * left_sum / positions
            right_n = len(rows) - positions
            right_error = right_sq - right_sum * right_sum / right_n
            gains = parent_error - np.maximum(left_error, 0) - np.maximum(right_error, 0)

            split = int(np.argmax(gains))
            if gains[split] > best_gain:
                position = positions[split]
                low = values[position - 1]
                high = values[position]
                best_gain = float(gains[split])
                best_feature = int(feature)
                best_threshold = float(low + (high - low) / 2)

        if best_feature < 0:
            return None

        return best_feature, best_threshold

    def _build(self, rows: np.ndarray, depth: int) -> int:
        node = len(self.value_)
        self.feature_.append(-1)
        self.threshold_.append(0.0)
        self.left_.append(-1)
        self.right_.append(-1)
        self.value_.append(float(self._y[rows].mean()))

        if depth >= self.max_depth or len(rows) < self.min_samples_split:
            return node

        split = self._best_split(rows)
        if split is None:
            return node
        feature, threshold = split
        left_rows = rows[self._x[rows, feature] <= threshold]
        right_rows = rows[self._x[rows, feature] > threshold]
        if len(left_rows) < self.min_samples_leaf or len(right_rows) < self.min_samples_leaf:
            return node

        self.feature_[node] = feature
        self.threshold_[node] = threshold
        self.left_[node] = self._build(left_rows, depth + 1)
        self.right_[node] = self._build(right_rows, depth + 1)
        return node

    def _prediction_array(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not hasattr(self, "feature_"):
            raise ValueError("The model must be fitted before prediction.")
        if isinstance(x, pd.DataFrame):
            if self.feature_names_in_ is not None and list(x.columns) != self.feature_names_in_:
                raise ValueError("Prediction features must match the training features in name and order.")
            if x.isna().any().any():
                raise ValueError("x must not contain missing values.")
            x_array = x.to_numpy(dtype=float)
        else:
            x_array = np.asarray(x, dtype=float)
        if x_array.ndim != 2 or x_array.shape[1] != self.n_features_in_:
            raise ValueError(f"x must be a two-dimensional array with {self.n_features_in_} features.")
        if not np.isfinite(x_array).all():
            raise ValueError("x must contain only finite values.")
        return x_array

    def apply(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return the leaf-node index reached by each input row."""
        x_array = self._prediction_array(x)
        node = np.zeros(len(x_array), dtype=np.int64)
        while True:
            active = np.flatnonzero(self.feature_[node] >= 0)
            if active.size == 0:
                return node
            at = node[active]
            feature = self.feature_[at]
            go_left = x_array[active, feature] <= self.threshold_[at]
            node[active] = np.where(go_left, self.left_[at], self.right_[at])

    def predict(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict the numeric target for each input row."""
        return self.value_[self.apply(x)]