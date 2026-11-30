# machine-learning-from-scratch

Classic machine-learning algorithms written from scratch with NumPy and pandas, with optional C kernels (OpenMP)
for the slow parts. The goal is to understand every line: linear models, decision trees, ensembles and boosting,
preprocessing, and a grid search that works with any model of the library.

- **Readable code.** Every model has validated parameters, the same `fit(x, y)` / `predict(x)` interface, and docstrings.
- **Fast when you need it.** Most models have an `approach` parameter: a plain Python loop, NumPy, Python threads,
  or a C kernel parallelized with OpenMP (`n_threads`).
- **One grid search for everything.** `GridSearch` tunes any model that has `fit` and `predict`, and runs the
  trainings at the same time.

## Contents

- [What is inside](#what-is-inside)
- [Requirements and setup](#requirements-and-setup)
- [Quick start](#quick-start)
- [Choosing how a model runs: `approach` and `n_threads`](#choosing-how-a-model-runs-approach-and-n_threads)
- [Grid search](#grid-search)
- [The C backend](#the-c-backend)
- [Tests and benchmarks](#tests-and-benchmarks)
- [Notebooks](#notebooks)
- [Project layout](#project-layout)
- [Conventions](#conventions)
- [Limitations](#limitations)
- [License](#license)

## What is inside

| Area | Classes and functions |
|---|---|
| Linear models | `LinearRegression`, `LogisticRegression` (gradient descent), `LassoRegression` (coordinate descent, exact zeros) |
| SVM | `SVMClassifier` (linear, hinge loss, batch / stochastic / mini-batch), `OneVsRestClassifier`, `OneVsOneClassifier`, kernel functions |
| Trees | `DecisionTreeClassifier` (entropy), `DecisionTreeRegressor` (CART, squared error), `DecisionStump` |
| Clustering | `KMeans` (random sample, random points or k-means++), `AgglomerativeClustering` (single, complete, average, ward, centroid), `DivisiveClustering`, `DBSCAN`, `OPTICS`, `k_distances` |
| Distances | `euclidean_distance`, `manhattan_distance`, `chebyshev_distance`, `minkowski_distance`, `cosine_similarity`, `cosine_distance`, `pairwise_distances` |
| Clustering metrics | `inertia`, `silhouette_score`, `davies_bouldin_index`, `calinski_harabasz_index`, `adjusted_rand_index`, `mutual_information`, `normalized_mutual_information` |
| Feature selection | filter: `VarianceThreshold`, `CorrelationSelector`, `Chi2Selector`; wrapper: `ForwardSelection`, `BackwardElimination`, `RFE`, `ExhaustiveSelection`; embedded: `SelectFromModel`, `permutation_importance` |
| Feature extraction | `PCA`, `LinearDiscriminantAnalysis`, `TSNE`, `FastICA`, `FactorAnalysis` |
| Ensembles | `BaggingClassifier/Regressor`, `RandomForestClassifier/Regressor`, `VotingClassifier/Regressor`, `StackingClassifier/Regressor`, `AdaBoostClassifier` |
| Boosting | `GradientBoostingClassifier/Regressor`, `XGBoostClassifier/Regressor`, `LightGBMClassifier/Regressor` |
| Preprocessing | `split`, `shuffle`, `k_fold_indices`, `StandardScaler`, `OrdinalEncoder`, `OneHotEncoder`, `drop_missing`, `fill_missing`, `missing_summary` |
| Losses | `mse`, `rmse`, `mae`, `bce`, `hinge` |
| Regularization | `l1_penalty`, `l2_penalty`, `elastic_net_penalty` and their gradients |
| Optimization | `GridSearch` (K-fold cross validation, any model) |
| C backend | OpenMP kernels for the trees, gradient descent, the ensemble loops, XGBoost splits and grid search |

## Requirements and setup

- Python 3.10 or newer
- `numpy`, `pandas`, `matplotlib`
- `pytest` (only to run the tests)
- `scikit-learn`, `xgboost`, `lightgbm` (optional: only for the comparison tests and benchmarks)
- `gcc` with OpenMP (only for the C kernels, see [The C backend](#the-c-backend))

Install the project dependencies, then run your code from the project root and put `src` on the Python path:

```bash
python -m pip install -r requirements.txt
export PYTHONPATH=src                                  # or: sys.path.insert(0, "src") in your script
sh src/ml_from_scratch/c_backend/build.sh              # optional: builds the C kernels
```

Without the C kernels everything works with `approach="python"`, `"numpy"` or `"threads"`. Asking for `"c"` without
building them raises a `FileNotFoundError` that tells you to run `build.sh`.

## Quick start

All the examples below were run as written. Models take a pandas `DataFrame` for `x` and a `Series` for `y`.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
x = pd.DataFrame(rng.normal(size=(600, 3)), columns=["a", "b", "c"])
y_reg = pd.Series(2 * x["a"] - x["b"] + 0.1 * rng.normal(size=600))      # a number to predict
y_clf = pd.Series(((x["a"] + x["b"]) > 0).astype(int))                   # a class, 0 or 1
```

**Linear and logistic regression**

```python
from ml_from_scratch.losses.regression import mse
from ml_from_scratch.supervised.classification.logistic_regression import LogisticRegression
from ml_from_scratch.supervised.regression.linear_regression import LinearRegression

model = LinearRegression(learning_rate=0.05, iteration_count=500, approach="numpy")
model.fit(x, y_reg)
print(mse(y_reg.to_numpy(), model.predict(x)))

classifier = LogisticRegression(learning_rate=0.1, iteration_count=300, approach="c", n_threads=2)
classifier.fit(x, y_clf)
print((classifier.predict(x) == y_clf.to_numpy()).mean())
```

**Decision tree on categories**

```python
from ml_from_scratch.supervised.classification.decision_tree import DecisionTreeClassifier

colors = pd.DataFrame({"color": rng.choice(["red", "green", "blue"], 300), "size": rng.choice(["S", "M", "L"], 300)})
label = pd.Series((colors["color"] == "red").astype(int))
tree = DecisionTreeClassifier(max_depth=3)
tree.fit(colors, label)
print(tree.predict(colors))
```

**Support Vector Machine**

`SVMClassifier` is a linear soft-margin SVM for two classes, trained by gradient descent on the hinge loss
J = (lambda / 2) ||w||^2 + mean max(0, 1 - y f(x)). `batch_size` chooses the update: `None` (batch), `1` (stochastic) or a
group like `32` (mini-batch). Scale the features first. `predict(x, return_score=True)` gives the decision value
f(x) = w . x + b. The labels can be anything, the smaller one is the negative class.

```python
from ml_from_scratch.supervised.classification.svm import SVMClassifier
from ml_from_scratch.supervised.ensemble.multiclass import OneVsOneClassifier, OneVsRestClassifier

svm = SVMClassifier(learning_rate=0.1, lambda_=0.01, epochs=30, batch_size=32, approach="numpy")
svm.fit(x, y_clf)
print((svm.predict(x) == y_clf.to_numpy()).mean(), svm.loss_history_[-1])    # accuracy, J after the last epoch

y_three = pd.Series(np.digitize(x["a"], [-0.5, 0.5]))                        # 3 classes: K models (OvR) or K(K-1)/2 (OvO)
ovr = OneVsRestClassifier(lambda: SVMClassifier(approach="numpy"), approach="threads", n_threads=3)
ovo = OneVsOneClassifier(lambda: SVMClassifier(approach="numpy"))
ovr.fit(x, y_three)
ovo.fit(x, y_three)
print(len(ovr.estimators_), len(ovo.estimators_))                            # 3 and 3
```

The kernels of the course (`linear_kernel`, `polynomial_kernel`, `rbf_kernel`, `sigmoid_kernel`, `gram_matrix` in
`ml_from_scratch.kernels.functions`) take two matrices and return the matrix of similarities.

**Clustering**

The clustering models take a `DataFrame` and no target: `fit(x)` stores `labels_` (the cluster of every row). Scale the
features first. `KMeans` also has `predict` and `cluster_centers_`. The metrics take arrays (`x` and the labels).

```python
from ml_from_scratch.evaluation.external import adjusted_rand_index
from ml_from_scratch.evaluation.internal import silhouette_score
from ml_from_scratch.unsupervised.clustering.agglomerative import AgglomerativeClustering
from ml_from_scratch.unsupervised.clustering.dbscan import DBSCAN, k_distances
from ml_from_scratch.unsupervised.clustering.kmeans import KMeans
from ml_from_scratch.unsupervised.clustering.optics import OPTICS

kmeans = KMeans(n_clusters=3, init="k-means++", n_init=10, approach="numpy")
kmeans.fit(x)
print(kmeans.inertia_, silhouette_score(x.to_numpy(), kmeans.labels_), adjusted_rand_index(y_three, kmeans.labels_))

tree = AgglomerativeClustering(n_clusters=3, linkage="ward")   # the dendrogram is tree.merges_, tree.cut(k) cuts it again
tree.fit(x)

density = DBSCAN(eps=0.5, min_samples=5, approach="numpy")      # label -1 is noise
density.fit(x)
print(density.n_clusters_, density.n_noise_, k_distances(x, k=5)[-3:])   # k_distances: the plot that helps to choose eps

reachability = OPTICS(min_samples=5, cluster_eps=0.5)           # one fit, then any cut of the reachability plot
reachability.fit(x)
print(len(set(reachability.extract_dbscan(0.8))))
```

The distances (`pairwise_distances(x, y, metric="manhattan")`, `euclidean_distance`, ...) and the metrics work on arrays and
can be used on their own.

**Dimensionality reduction**

The selectors keep some of the original columns (`transform` returns a `DataFrame`). The extractors build new columns
(`PC1`, `LD1`, `IC1`, `F1`, `TSNE1` ...). Scale the features first (PCA, the Lasso and the weight based importances follow the variance).

```python
from ml_from_scratch.decomposition.lda import LinearDiscriminantAnalysis
from ml_from_scratch.decomposition.pca import PCA
from ml_from_scratch.decomposition.tsne import TSNE
from ml_from_scratch.feature_selection.embedded import SelectFromModel
from ml_from_scratch.feature_selection.filters import CorrelationSelector
from ml_from_scratch.feature_selection.wrappers import ForwardSelection
from ml_from_scratch.supervised.classification.logistic_regression import LogisticRegression
from ml_from_scratch.supervised.regression.lasso import LassoRegression

scaled = (x - x.mean()) / x.std(ddof=0)

pca = PCA(n_components=0.95)                      # an integer = that many components, a float = the share of the variance
z = pca.fit_transform(scaled)
print(pca.n_components_, pca.explained_variance_ratio_.round(3))
print(pca.inverse_transform(z).shape)             # back to the original space (an approximation)

lda = LinearDiscriminantAnalysis()                # supervised: at most classes - 1 axes
print(lda.fit_transform(scaled, y_clf).shape)

print(CorrelationSelector(k=2).fit_transform(scaled, y_reg).columns.tolist())          # filter
print(SelectFromModel(lambda: LassoRegression(lambda_=0.3)).fit_transform(scaled, y_reg).columns.tolist())   # embedded

forward = ForwardSelection(lambda: LogisticRegression(approach="numpy"), n_features=2)  # wrapper: cross validation score
forward.fit(scaled, y_clf)
print(forward.selected_features_, forward.order_, round(forward.best_score_, 3))

print(TSNE(perplexity=20, n_iter=300).fit_transform(scaled.iloc[:100]).shape)   # for looking at the data, no transform for new rows
```

**Boosting, with probabilities**

`predict` gives the class. `predict(x, return_score=True)` gives the probability of class 1 (use it for AUC and other
ranking metrics).

```python
from ml_from_scratch.supervised.ensemble.light_gradient_boosting import LightGBMClassifier

booster = LightGBMClassifier(n_estimators=50, learning_rate=0.1, num_leaves=15, max_depth=5, min_child_samples=20)
booster.fit(x, y_clf)
labels = booster.predict(x)
probabilities = booster.predict(x, return_score=True)
```

**Ensembles trained at the same time**

Ensembles that need several models take a function without arguments that returns a **new** model each time it is
called (a factory), so that every model of the ensemble is independent.

```python
from ml_from_scratch.supervised.ensemble.bagging import BaggingRegressor
from ml_from_scratch.supervised.ensemble.random_forest import RandomForestRegressor
from ml_from_scratch.supervised.regression.decision_tree import DecisionTreeRegressor

forest = RandomForestRegressor(n_estimators=20, max_depth=6, approach="threads", n_threads=4)
forest.fit(x, y_reg)

bagging = BaggingRegressor(lambda: DecisionTreeRegressor(max_depth=4), n_estimators=10,
                           approach="threads", n_threads=2)
bagging.fit(x, y_reg)
print(bagging.predict(x).shape)
```

**Preprocessing**

`StandardScaler` works **in place** and takes the *positions* of the columns to scale.

```python
from ml_from_scratch.preprocessing.cross_validation import k_fold_indices
from ml_from_scratch.preprocessing.data_splitting import split
from ml_from_scratch.preprocessing.scaling import StandardScaler

data = x.copy()
data["target"] = y_reg
train, validation, test = split(data, 0.7, 0.15, 0.15)

scaler = StandardScaler(columns=[0, 1, 2])
scaler.fit(train)
scaler.transform(train)                     # train is changed, nothing is returned
scaler.transform(validation)

folds = k_fold_indices(len(x), n_splits=5)  # a list of (train rows, validation rows)
```

## Choosing how a model runs: `approach` and `n_threads`

| Model | `approach` | What `n_threads` does |
|---|---|---|
| `LinearRegression`, `LogisticRegression` | `"python"`, `"numpy"`, `"c"` | OpenMP over the samples (`"c"`) |
| `DecisionTreeClassifier` | `"python"`, `"c"`, `"c_fast"` (default `"c"`) | OpenMP over the features |
| `SVMClassifier` | `"python"`, `"numpy"` | not used |
| `KMeans`, `DBSCAN` | `"python"`, `"numpy"` | not used |
| `AgglomerativeClustering`, `DivisiveClustering`, `OPTICS` | none | none |
| `LassoRegression`, the selectors, `PCA`, `LinearDiscriminantAnalysis`, `TSNE`, `FastICA`, `FactorAnalysis` | none (NumPy) | not used |
| `OneVsRestClassifier`, `OneVsOneClassifier` | `"python"`, `"threads"`, `"c"` | binary models trained at the same time |
| `RandomForest*`, `Bagging*`, `Voting*`, `Stacking*` | `"python"`, `"threads"`, `"c"` | models trained at the same time (Python threads, or an OpenMP loop) |
| `XGBoost*` | `"python"`, `"c"` | OpenMP over the features in the split search |
| `GridSearch` | `"python"`, `"threads"`, `"c"` | candidates and folds trained at the same time |
| `DecisionTreeRegressor`, `GradientBoosting*`, `LightGBM*`, `AdaBoostClassifier` | none | none |

`RandomForestClassifier` also has `tree_approach` (`"python"`, `"c"`, `"c_fast"`) for the trees inside the forest.
The models are seeded, so `n_threads` is meant to change the time and not the predictions.

## Grid search

`GridSearch` tries every combination of a parameter grid with K-fold cross validation, keeps the best one, and trains
it again on all the data. It works with any model that has `fit(x, y)` and `predict(x)`, so it also works with a
model you write yourself.

```python
from ml_from_scratch.optimization.grid_search import GridSearch, accuracy

search = GridSearch(LinearRegression,                                    # a class is a valid "make_model"
                    {"learning_rate": [0.001, 0.01, 0.05], "iteration_count": [100, 500]},
                    scoring=mse,                                         # scoring(y_true, y_pred) -> float
                    n_splits=5, approach="threads", n_threads=4)
search.fit(x, y_reg)

print(search.best_params_, search.best_score_)
print(search.results_)                                                   # one row per candidate, with the rank
predictions = search.predict(x)                                          # the best model, trained on all the data
```

- `make_model` receives the parameters as keyword arguments and returns a **new** model. A class does this by itself.
  For an ensemble, wrap the factory: `lambda **p: BaggingRegressor(lambda: DecisionTreeRegressor(max_depth=4), **p)`.
- `scoring` is any `scoring(y_true, y_pred)`. Use `greater_is_better=True` for scores like `accuracy`, and the default
  `False` for errors like `mse`.
- Fold `i` gives the seed `random_state + i` to every candidate (unless `random_state` is itself in the grid), so the
  candidates are compared in the same conditions.
- After `fit`: `best_params_`, `best_score_`, `best_index_`, `results_` (a DataFrame with `mean_score`, `std_score` and
  `rank`), `fold_scores_`, `best_estimator_` (with `refit=True`) and `fast_path_`.

**A fast path in C.** With `approach="c"`, a `LinearRegression` or `LogisticRegression` scored with `mse`, `rmse`,
`mae` or `accuracy` runs the whole search (train, predict and score of every candidate and fold) in one C call with
OpenMP. Any other model or metric uses the generic loop, and `fast_path_` tells you which one ran.

```python
fast = GridSearch(LogisticRegression, {"learning_rate": [0.01, 0.1], "iteration_count": [100, 300]},
                  scoring=accuracy, greater_is_better=True, approach="c", n_threads=4)
fast.fit(x, y_clf)
print(fast.fast_path_)       # True
```

**Metrics that need probabilities.** The score is computed from `predict`, which gives labels. For AUC and similar
metrics, give the model a `predict` that returns probabilities:

```python
class LightGBMProbability(LightGBMClassifier):
    def predict(self, x):
        return super().predict(x, return_score=True)

# search = GridSearch(LightGBMProbability, {"num_leaves": [4, 8]}, scoring=my_auc, greater_is_better=True)
```

**Staged searches.** A grid is the product of its lists, so a grid over many parameters grows very fast
(5 parameters with 4 values each is 1,024 candidates). A common approach is to search 2 parameters at a time and
carry the best values to the next search.

## The C backend

The C sources are in `src/ml_from_scratch/c_backend/kernel/`, and the Python wrappers (ctypes) are in `c_backend/`.

```bash
sh src/ml_from_scratch/c_backend/build.sh
```

This builds five libraries in `c_backend/src/`:

| Library | Used by | Environment variable to use another build |
|---|---|---|
| `dt.so` | `DecisionTreeClassifier` | `ML_FROM_SCRATCH_DT_LIB` |
| `gd.so` | `LinearRegression`, `LogisticRegression` | `ML_FROM_SCRATCH_GD_LIB` |
| `par.so` | the OpenMP loop of the ensembles and of `GridSearch` | `ML_FROM_SCRATCH_PAR_LIB` |
| `boost.so` | the split search of `XGBoost*` | `ML_FROM_SCRATCH_BOOST_LIB` |
| `gs.so` | the C fast path of `GridSearch` | `ML_FROM_SCRATCH_GS_LIB` |

On Linux the build needs `gcc` with OpenMP. The first lines of `build.sh` explain macOS (`libomp`) and Windows (MinGW-w64).
The libraries have the extension of your system (`.so`, `.dylib`, `.dll`).

## Tests and benchmarks

```bash
python -m pytest tests -q
```

Build the C kernels first: the tests of the C approaches are skipped when a kernel is missing. The tests and benchmarks
that compare with scikit-learn, xgboost or lightgbm are skipped when those packages are not installed.

The benchmarks compare the approaches of the library (and scikit-learn, and xgboost / lightgbm if they are installed),
and show 1 thread against `p` threads with Amdahl's law. Run them from the project root:

```bash
python benchmarks/part_by_part.py              # decision tree: python -> c -> c_fast, then OpenMP
python benchmarks/gd_part_by_part.py           # linear and logistic regression: python -> numpy -> c, then OpenMP
python benchmarks/ensembles_part_by_part.py    # ensembles against other libraries, and 1 thread against p threads
python benchmarks/profile_fit.py --rows 500000 # where the time of a tree fit goes
```

Results depend on your machine, so none are listed here. Each script has options (rows, threads), see its first lines.

## Notebooks

Thirteen notebooks in `src/ml_from_scratch/notebooks/` put the models of the library next to scikit-learn (and next to
xgboost and lightgbm for boosting), on the same rows. They show the error, how many iterations or how much depth is
needed, the training time, and 1 thread against `p` threads. They are saved with their outputs.

| Notebook | What it compares |
|---|---|
| `regression/linear_regression.ipynb` | `LinearRegression` against scikit-learn on California housing |
| `classification/logistic_regression.ipynb` | `LogisticRegression` against scikit-learn on breast cancer |
| `classification/decision_tree.ipynb` | the ID3 `DecisionTreeClassifier` against scikit-learn |
| `ensemble/bagging_and_random_forest.ipynb` | bagging and random forest, on a classification and a regression dataset |
| `ensemble/boosting.ipynb` | AdaBoost, gradient boosting, XGBoost and LightGBM against scikit-learn, xgboost and lightgbm |
| `ensemble/voting_and_stacking.ipynb` | voting and stacking against scikit-learn |
| `classification/svm.ipynb` | `SVMClassifier`, one-vs-rest and one-vs-one against scikit-learn |
| `clustering/kmeans.ipynb` | `KMeans` (the three initializations) against scikit-learn, and the internal and external metrics |
| `clustering/hierarchical.ipynb` | agglomerative (five linkages, the merge heights) and divisive clustering against scipy and scikit-learn |
| `clustering/density.ipynb` | `DBSCAN` and `OPTICS` against scikit-learn |
| `dimensionality_reduction/feature_selection.ipynb` | the filter, wrapper and embedded selectors and `LassoRegression` against scikit-learn |
| `dimensionality_reduction/pca_and_lda.ipynb` | `PCA` and `LinearDiscriminantAnalysis` against scikit-learn on wine and digits |
| `dimensionality_reduction/tsne_ica_factor_analysis.ipynb` | `TSNE`, `FastICA` and `FactorAnalysis` against scikit-learn |

To run them you need `jupyter`, `scikit-learn` (it brings `threadpoolctl`), `xgboost` and `lightgbm`, and the C kernels
built (see above). The notebooks do not change the Python path, so start Jupyter from the project root like this:

```bash
PYTHONPATH=src jupyter lab
```

The California housing and the OpenML datasets are downloaded by scikit-learn the first time and then kept in its
cache, so the first run needs an internet connection. The datasets of the notebooks about SVM, clustering and
dimensionality reduction (breast cancer, wine, digits, diabetes, and generated data) come with scikit-learn. These notebooks
run the models on one thread, so they have no 1 thread against `p` threads part.

## Project layout

```
.
├── benchmarks/                  speed and quality benchmarks
├── tests/                       pytest tests
└── src/ml_from_scratch/
    ├── c_backend/               C kernels (kernel/), ctypes wrappers, build.sh
    ├── kernels/                 linear, polynomial, RBF and sigmoid kernels, Gram matrix
    ├── decomposition/           PCA, LDA, t-SNE, FastICA, Factor Analysis
    ├── distances/               euclidean, manhattan, chebyshev, minkowski, cosine, pairwise distances
    ├── evaluation/              clustering metrics (internal and external)
    ├── feature_selection/       filters, wrappers, SelectFromModel, permutation importance
    ├── losses/                  mse, rmse, mae, bce, hinge
    ├── notebooks/               comparison notebooks (classification, regression, ensemble, clustering, dimensionality_reduction)
    ├── optimization/            GridSearch
    ├── preprocessing/           splitting, shuffling, folds, scaling, encoding, missing values
    ├── regularization/          L1, L2, elastic net
    ├── unsupervised/
    │   └── clustering/          K-Means, agglomerative, divisive, DBSCAN, OPTICS
    └── supervised/
        ├── classification/      decision tree, decision stump, logistic regression, SVM
        ├── regression/          decision tree, linear regression, Lasso
        └── ensemble/            bagging, random forest, voting, stacking, one-vs-rest / one-vs-one, AdaBoost, gradient boosting, XGBoost, LightGBM
```

## Conventions

- Parameters are validated when they are set, and wrong values raise `TypeError` or `ValueError` with a clear message.
- `fit(x, y)` takes a `DataFrame` and a `Series` with the same index and returns nothing. Results of a fit end with an
  underscore (`best_params_`, `results_`).
- `random_state` makes a model reproducible. Ensembles give every model of the ensemble its own seed.
- Classifiers for two classes (boosting, logistic regression, AdaBoost) predict 0 or 1. `SVMClassifier` predicts the original labels.

## Limitations

- The decision trees use the **entropy** criterion only (no Gini).
- `DecisionTreeClassifier` and `RandomForestClassifier` are designed for categorical features: every distinct value gets
  an integer code. They accept numeric columns too, but then every distinct number is its own category. For continuous
  features, the boosting models and the regression trees, which cut on thresholds, are the better fit.
- `BinaryEncoder` is not implemented yet.
- Clustering: Gaussian mixtures and fuzzy C-means are not implemented. `KMeans` always uses the Euclidean distance. The
  hierarchical methods and OPTICS build the table of all the distances, so they are for small and medium datasets. There
  is no C kernel for the clustering.
- `SVMClassifier` is linear and trained in the primal. A kernel SVM (dual problem, SMO) is not implemented: the kernel
  functions are there, but nothing trains with them yet. `SVMClassifier` has no C kernel yet.
- Dimensionality reduction: UMAP is not implemented. `TSNE` is the exact version (it builds the rows x rows matrices, so it
  is for a few thousand rows) and has no `transform` for new rows. `PCA` uses the eigenvectors of the covariance matrix
  (not an SVD of the data). `FastICA` has the symmetric algorithm with the `tanh` function only. `Chi2Selector` is for
  categorical features. The wrappers train a model for every subset and every fold, so they are slow, and
  `ExhaustiveSelection` refuses more than 15 columns. The Lasso needs features on the same scale, and has no C kernel.
- `GridSearch` is the only optimizer in `optimization/` (no random search).
- There is no installer: set `PYTHONPATH=src` as shown above.

## License

MIT, see [LICENSE](LICENSE).
