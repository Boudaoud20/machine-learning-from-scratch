import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class DecisionTreeClassifier:
    """
    from sklearn.datasets import fetch_openml
    dataset = fetch_openml(name="car", version=1, as_frame=True)

    this is a dataset where all cells are str values.
    """
    def __init__(self, criterion:str="entropy", max_depth:int = 8, random_state: int=29):
        self.criterion : str= criterion
        self.max_depth : int= max_depth
        self.random_state : int= random_state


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
        self.tree_ = self._build_tree(x=x, y=y, features=self.features_)

        x = x.reset_index(drop=True)
        y = y.reset_index(drop=True)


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

        predictions = [
            self._predict_one(sample)
            for _, sample in X.iterrows()
        ]
        return np.asarray(predictions)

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
        
        if depth >= self.max_depth or not features:
            return y.mode().iloc[0] # vote
        
        gains = { # calculating IG for each feature
            feature: information_gain(x, y, feature)
            for feature in features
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
        
        
        

def entropy(y: pd.Series) -> float:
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
    labels: pd.Series = y.value_counts()
    labels = labels[labels > 0] # fix log2(0) error

    result:float = 0.0
    for i in range(labels.shape[0]):
        probability = labels.iloc[i] / rows_n
        result += probability * np.log2(probability)
    return -result



def information_gain(x: pd.DataFrame, y: pd.Series, feature: str) -> float:
    """
    Measure how useful a categorical feature is for splitting the data.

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
    
    rows_n: int = y.shape[0]
    weighted_entropy: float = 0.0

    for _, indexes in x.groupby(feature).groups.items():
        y_subset: pd.Series = y.loc[indexes]
        weight: float = len(y_subset) / rows_n
        subset_entropy: float = entropy(y_subset)
        weighted_entropy += weight * subset_entropy

    gain:float = entropy(y) -weighted_entropy
    return gain