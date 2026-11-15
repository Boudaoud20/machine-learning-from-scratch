"""Tests of GridSearch. Run from the project root:  python -m pytest tests -q
(build the C libraries first:  sh src/ml_from_scratch/c_backend/build.sh)

The training loops (python / threads / c) must give the same results, because every fold has its own seed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_from_scratch.c_backend import grid_search as c_grid_search  # noqa: E402
from ml_from_scratch.c_backend import parallel_loop  # noqa: E402
from ml_from_scratch.losses.regression import mae, mse, rmse  # noqa: E402
from ml_from_scratch.optimization.grid_search import GridSearch, accuracy  # noqa: E402
from ml_from_scratch.preprocessing.cross_validation import k_fold_indices  # noqa: E402
from ml_from_scratch.supervised.classification.logistic_regression import LogisticRegression  # noqa: E402
from ml_from_scratch.supervised.ensemble.bagging import BaggingRegressor  # noqa: E402
from ml_from_scratch.supervised.ensemble.random_forest import RandomForestRegressor  # noqa: E402
from ml_from_scratch.supervised.regression.decision_tree import DecisionTreeRegressor  # noqa: E402
from ml_from_scratch.supervised.regression.linear_regression import LinearRegression  # noqa: E402

try:
    parallel_loop.load_library()
    LIBRARY_OK = True
except FileNotFoundError:
    LIBRARY_OK = False

try:
    c_grid_search.load_library()
    KERNEL_OK = True
except FileNotFoundError:
    KERNEL_OK = False

needs_library = pytest.mark.skipif(not LIBRARY_OK, reason="C library not built (run c_backend/build.sh)")
needs_kernel = pytest.mark.skipif(not KERNEL_OK, reason="gs.so not built (run c_backend/build.sh)")
LOOPS = [("python", 1), ("threads", 3), pytest.param("c", 4, marks=needs_library)]
GRID = {"learning_rate": [1e-6, 0.01, 0.05], "iteration_count": [50, 200]}


# ----------------------------------------------------------------------------------------------------- data
def linear_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    return x, pd.Series(2 * x.a - x.b + 0.5 * x.c + 0.1 * rng.normal(size=n))


def class_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    return x, pd.Series(((x.a + x.b + 0.2 * rng.normal(size=n)) > 0).astype(int))


def search(**kwargs):
    settings = dict(make_model=lambda **p: LinearRegression(approach="numpy", **p), param_grid=GRID, scoring=mse)
    settings.update(kwargs)
    return GridSearch(**settings)


# ----------------------------------------------------------------------------------------------------- results
def test_results_have_one_row_per_combination():
    x, y = linear_data()
    gs = search()
    gs.fit(x, y)
    assert len(gs.results_) == 6                                         # 3 x 2 combinations
    assert {"learning_rate", "iteration_count", "mean_score", "std_score", "rank"} <= set(gs.results_.columns)
    assert gs.fold_scores_.shape == (6, 5)
    assert sorted(gs.results_["rank"]) == list(range(1, 7))


def test_best_candidate_is_the_lowest_error():
    x, y = linear_data()
    gs = search()
    gs.fit(x, y)
    assert gs.best_score_ == gs.results_["mean_score"].min()
    assert gs.results_.loc[gs.best_index_, "rank"] == 1
    assert gs.best_params_["learning_rate"] == 0.05                      # 1e-6 barely moves, the others learn
    assert gs.best_params_["iteration_count"] == 200


def test_mean_score_matches_a_manual_cross_validation():
    x, y = linear_data()
    gs = search(param_grid={"learning_rate": [0.05]}, n_splits=4)
    gs.fit(x, y)
    errors = []
    for fold, (train, valid) in enumerate(k_fold_indices(len(x), 4, shuffle=True, random_state=29)):
        model = LinearRegression(approach="numpy", learning_rate=0.05, random_state=29 + fold)
        model.fit(x.iloc[train].reset_index(drop=True), y.iloc[train].reset_index(drop=True))
        errors.append(mse(y.iloc[valid].to_numpy(), model.predict(x.iloc[valid].reset_index(drop=True))))
    assert np.isclose(gs.best_score_, np.mean(errors))


def test_greater_is_better_picks_the_highest_score():
    x, y = class_data()
    gs = GridSearch(LogisticRegression, {"learning_rate": [1e-6, 0.1], "iteration_count": [200]},
                    scoring=accuracy, greater_is_better=True)
    gs.fit(x, y)
    assert gs.best_score_ == gs.results_["mean_score"].max()
    assert gs.best_params_["learning_rate"] == 0.1
    assert accuracy(y.to_numpy(), gs.predict(x)) > 0.9


# ----------------------------------------------------------------------------------------------------- any algorithm
def test_works_with_a_tree():
    x, y = linear_data()
    gs = GridSearch(lambda **p: DecisionTreeRegressor(**p), {"max_depth": [1, 4], "min_samples_split": [2, 20]}, mse)
    gs.fit(x, y)
    assert len(gs.results_) == 4
    assert gs.predict(x).shape == (len(x),)


def test_works_with_an_ensemble_of_a_factory():
    x, y = linear_data()
    gs = GridSearch(lambda **p: BaggingRegressor(lambda: DecisionTreeRegressor(max_depth=3), **p),
                    {"n_estimators": [3, 8]}, mse, n_splits=3)
    gs.fit(x, y)
    assert gs.best_params_["n_estimators"] in (3, 8)
    assert gs.predict(x).shape == (len(x),)


def test_random_state_can_be_searched():
    x, y = linear_data()
    gs = GridSearch(RandomForestRegressor, {"n_estimators": [4], "random_state": [1, 2]}, mse, n_splits=3)
    gs.fit(x, y)
    assert gs.best_estimator_.random_state == gs.best_params_["random_state"]   # the search did not overwrite it


# ----------------------------------------------------------------------------------------------------- loops
@pytest.mark.parametrize("approach,threads", LOOPS)
def test_loops_give_the_same_results(approach, threads):
    x, y = linear_data()
    reference = search()
    reference.fit(x, y)
    other = search(approach=approach, n_threads=threads)
    other.fit(x, y)
    assert np.allclose(other.fold_scores_, reference.fold_scores_)
    assert other.best_params_ == reference.best_params_


@pytest.mark.parametrize("approach,threads", LOOPS)
def test_error_of_a_task_is_raised(approach, threads):
    x, y = linear_data()
    gs = search(param_grid={"not_a_parameter": [1, 2]}, approach=approach, n_threads=threads)
    with pytest.raises(TypeError):
        gs.fit(x, y)


# ----------------------------------------------------------------------------------------------------- C kernel
@needs_kernel
@pytest.mark.parametrize("scoring", [mse, rmse, mae])
@pytest.mark.parametrize("threads", [1, 2, 3, 8])
def test_c_kernel_matches_the_generic_loop_for_linear_regression(scoring, threads):
    x, y = linear_data()
    reference = search(scoring=scoring)
    reference.fit(x, y)
    fast = search(scoring=scoring, approach="c", n_threads=threads)
    fast.fit(x, y)
    assert fast.fast_path_ and not reference.fast_path_
    assert np.allclose(fast.fold_scores_, reference.fold_scores_, rtol=1e-6)
    assert fast.best_params_ == reference.best_params_
    assert np.allclose(fast.predict(x), reference.predict(x))             # the refit is the same model


@needs_kernel
@pytest.mark.parametrize("threads", [1, 4])
def test_c_kernel_matches_the_generic_loop_for_logistic_regression(threads):
    x, y = class_data()
    grid = {"learning_rate": [1e-6, 0.1, 0.5], "iteration_count": [30, 150]}
    kwargs = dict(scoring=accuracy, greater_is_better=True)
    reference = GridSearch(lambda **p: LogisticRegression(approach="numpy", **p), grid, **kwargs)
    reference.fit(x, y)
    fast = GridSearch(LogisticRegression, grid, approach="c", n_threads=threads, **kwargs)
    fast.fit(x, y)
    assert fast.fast_path_
    assert np.allclose(fast.fold_scores_, reference.fold_scores_, atol=1e-12)
    assert fast.best_params_ == reference.best_params_


@needs_kernel
def test_c_kernel_uses_the_parameters_that_are_not_searched():
    x, y = linear_data()
    kwargs = dict(param_grid={"iteration_count": [20, 80]}, scoring=mse)
    reference = GridSearch(lambda **p: LinearRegression(approach="numpy", learning_rate=0.03, **p), **kwargs)
    reference.fit(x, y)
    fast = GridSearch(lambda **p: LinearRegression(learning_rate=0.03, **p), approach="c", **kwargs)
    fast.fit(x, y)
    assert fast.fast_path_
    assert np.allclose(fast.fold_scores_, reference.fold_scores_, rtol=1e-6)


@needs_kernel
def test_c_kernel_searches_the_random_state_too():
    x, y = linear_data()
    kwargs = dict(param_grid={"random_state": [1, 2, 3]}, scoring=mse, n_splits=3)
    reference = search(**kwargs)
    reference.fit(x, y)
    fast = search(approach="c", **kwargs)
    fast.fit(x, y)
    assert fast.fast_path_
    assert np.allclose(fast.fold_scores_, reference.fold_scores_, rtol=1e-6)


@needs_kernel
def test_c_kernel_is_not_used_for_other_models_or_metrics():
    x, y = linear_data()
    tree = GridSearch(DecisionTreeRegressor, {"max_depth": [1, 3]}, mse, approach="c", n_threads=2)
    tree.fit(x, y)
    assert not tree.fast_path_                                             # not a linear model: the generic loop
    custom = search(scoring=lambda y_true, y_pred: float(np.max(np.abs(y_true - y_pred))), approach="c")
    custom.fit(x, y)
    assert not custom.fast_path_                                           # unknown metric: the generic loop
    assert len(custom.results_) == 6


@needs_kernel
def test_c_kernel_keeps_the_parameter_checks_of_the_model():
    x, y = linear_data()
    gs = search(param_grid={"learning_rate": [-1.0]}, approach="c")
    with pytest.raises(ValueError):
        gs.fit(x, y)                                                       # the model checks its own parameters


# ----------------------------------------------------------------------------------------------------- refit and predict
def test_predict_uses_the_best_model_trained_on_all_the_data():
    x, y = linear_data()
    gs = search()
    gs.fit(x, y)
    expected = LinearRegression(approach="numpy", random_state=29, **gs.best_params_)
    expected.fit(x, y)
    assert np.allclose(gs.predict(x), expected.predict(x))


def test_predict_needs_refit():
    x, y = linear_data()
    gs = search(refit=False)
    with pytest.raises(ValueError):
        gs.predict(x)                                                    # not fitted
    gs.fit(x, y)
    assert not hasattr(gs, "best_estimator_")
    with pytest.raises(ValueError):
        gs.predict(x)                                                    # fitted without refit


# ----------------------------------------------------------------------------------------------------- validation
def test_bad_arguments_are_rejected():
    with pytest.raises(TypeError):
        search(make_model=5)
    with pytest.raises(TypeError):
        search(param_grid={})
    with pytest.raises(TypeError):
        search(param_grid={"learning_rate": 0.1})
    with pytest.raises(TypeError):
        search(param_grid={"learning_rate": []})
    with pytest.raises(TypeError):
        search(scoring="mse")
    with pytest.raises(ValueError):
        search(n_splits=1)
    with pytest.raises(ValueError):
        search(approach="gpu")
    with pytest.raises(TypeError):
        search(greater_is_better=1)


def test_bad_data_is_rejected():
    x, y = linear_data(n=4)
    with pytest.raises(TypeError):
        search().fit(x.to_numpy(), y)
    with pytest.raises(ValueError):
        search(n_splits=10).fit(x, y)
