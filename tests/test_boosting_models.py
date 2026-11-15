"""Tests of XGBoost and LightGBM. Run from the project root:  python -m pytest tests -q
(build the C libraries first:  sh src/ml_from_scratch/c_backend/build.sh)

If the real xgboost and lightgbm packages are installed, the models are also compared with them.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_from_scratch.c_backend import boosting_kernel  # noqa: E402
from ml_from_scratch.supervised.ensemble.extreme_gradient_boosting import XGBoostClassifier, XGBoostRegressor  # noqa: E402
from ml_from_scratch.supervised.ensemble.light_gradient_boosting import LightGBMClassifier, LightGBMRegressor  # noqa: E402

try:
    boosting_kernel.load_library()
    LIBRARY_OK = True
except FileNotFoundError:
    LIBRARY_OK = False

needs_library = pytest.mark.skipif(not LIBRARY_OK, reason="C libraries not built (run c_backend/build.sh)")


def regression_data(n=800, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(n, 5)), columns=list("abcde"))
    y = pd.Series(np.sin(x.a) * 3 + x.b ** 2 + 0.5 * x.c * x.d + 0.3 * rng.normal(size=n))
    return x, y


def cancer_data():
    datasets = pytest.importorskip("sklearn.datasets")
    d = datasets.load_breast_cancer(as_frame=True)
    return d.data.iloc[:400], d.target.iloc[:400], d.data.iloc[400:], d.target.iloc[400:]


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


# ------------------------------------------------------------------------------------------------- XGBoost
def small_step_data():
    """Four rows, the target jumps from 0 to 10 between x=2 and x=3. By hand: start = 5, g = 5 - y = [5, 5, -5, -5],
    h = 1. The cut between 2 and 3 gives GL = 10, HL = 2, GR = -10, HR = 2 and a gain of 100/2 + 100/2 = 100 (lambda = 0)."""
    return pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]}), pd.Series([0.0, 0.0, 10.0, 10.0])


def test_xgboost_gain_and_leaf_weights_by_hand():
    x, y = small_step_data()
    model = XGBoostRegressor(n_estimators=1, max_depth=1, learning_rate=1.0, reg_lambda=0.0)
    model.fit(x, y)
    tree = model.estimators_[0]
    assert tree.threshold_[0] == 2.5
    assert np.allclose(tree.value_[1:], [-5.0, 5.0])                      # -G / (H + lambda) of the two leaves
    assert np.allclose(model.predict(x), y)


def test_xgboost_gamma_removes_a_split_that_gains_less():
    x, y = small_step_data()
    split = XGBoostRegressor(n_estimators=1, max_depth=1, learning_rate=1.0, reg_lambda=0.0, gamma=99.0)
    split.fit(x, y)
    assert split.estimators_[0].n_leaves == 2                             # gain 100 > gamma 99
    no_split = XGBoostRegressor(n_estimators=1, max_depth=1, learning_rate=1.0, reg_lambda=0.0, gamma=101.0)
    no_split.fit(x, y)
    assert no_split.estimators_[0].n_leaves == 1                          # gain 100 < gamma 101


def test_xgboost_gamma_prunes_from_the_bottom():
    """A weak split above a strong split must stay, because it is needed to reach the strong one."""
    x = pd.DataFrame({"a": np.arange(8.0)})
    y = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0])              # a single outlier: the first cuts gain little
    model = XGBoostRegressor(n_estimators=1, max_depth=3, learning_rate=1.0, reg_lambda=0.0, gamma=5.0)
    model.fit(x, y)
    assert model.estimators_[0].n_leaves >= 2


def test_xgboost_lambda_makes_the_leaves_smaller():
    x, y = small_step_data()
    free = XGBoostRegressor(n_estimators=1, max_depth=1, learning_rate=1.0, reg_lambda=0.0)
    penalised = XGBoostRegressor(n_estimators=1, max_depth=1, learning_rate=1.0, reg_lambda=10.0)
    free.fit(x, y)
    penalised.fit(x, y)
    assert np.all(np.abs(penalised.estimators_[0].value_[1:]) < np.abs(free.estimators_[0].value_[1:]))
    assert np.allclose(penalised.estimators_[0].value_[1:], [-10 / (2 + 10), 10 / (2 + 10)])


def test_xgboost_min_child_weight_blocks_small_children():
    x, y = small_step_data()
    model = XGBoostRegressor(n_estimators=1, max_depth=3, min_child_weight=3.0)
    model.fit(x, y)
    assert model.estimators_[0].n_leaves == 1                             # both children would have h = 2 < 3


def test_xgboost_learns_and_improves_with_more_rounds():
    x, y = regression_data(900)
    few = XGBoostRegressor(n_estimators=3, learning_rate=0.1, max_depth=3)
    many = XGBoostRegressor(n_estimators=60, learning_rate=0.1, max_depth=3)
    for model in (few, many):
        model.fit(x.iloc[:700], y.iloc[:700])
    error = lambda m: rmse(y.iloc[700:], m.predict(x.iloc[700:]))
    assert error(many) < error(few) and error(many) < 0.5 * rmse(y.iloc[700:], np.full(200, y.iloc[:700].mean()))


@needs_library
@pytest.mark.parametrize("threads", [1, 2, 4])
def test_xgboost_c_matches_python_for_any_number_of_threads(threads):
    x, y = regression_data(500)
    reference = XGBoostRegressor(n_estimators=15, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=2)
    reference.fit(x, y)
    parallel = XGBoostRegressor(n_estimators=15, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=2,
                                approach="c", n_threads=threads, parallel_threshold=0)
    parallel.fit(x, y)
    assert np.allclose(parallel.predict(x), reference.predict(x), atol=1e-9)


@needs_library
def test_xgboost_threads_do_not_change_the_result_at_all():
    x, y = regression_data(500)
    one = XGBoostRegressor(n_estimators=10, approach="c", n_threads=1, parallel_threshold=0)
    four = XGBoostRegressor(n_estimators=10, approach="c", n_threads=4, parallel_threshold=0)
    one.fit(x, y)
    four.fit(x, y)
    assert np.array_equal(one.predict(x), four.predict(x))               # every feature is searched on its own


def test_xgboost_sampling_is_reproducible_and_depends_on_the_seed():
    x, y = regression_data(400)
    make = lambda seed: XGBoostRegressor(n_estimators=10, subsample=0.7, colsample_bytree=0.6, random_state=seed)
    a, b, c = make(1), make(1), make(2)
    for model in (a, b, c):
        model.fit(x, y)
    assert np.array_equal(a.predict(x), b.predict(x))
    assert not np.array_equal(a.predict(x), c.predict(x))


def test_xgboost_classifier_learns():
    x_train, y_train, x_test, y_test = cancer_data()
    model = XGBoostClassifier(n_estimators=40, max_depth=3, learning_rate=0.2)
    model.fit(x_train, y_train)
    assert (model.predict(x_test) == y_test.to_numpy()).mean() > 0.93
    probability = model.predict(x_test, return_score=True)
    assert probability.min() >= 0 and probability.max() <= 1


def test_xgboost_matches_the_real_library():
    xgb = pytest.importorskip("xgboost")
    x, y = regression_data(700)
    for params in (dict(max_depth=3, reg_lambda=5.0, learning_rate=0.1), dict(max_depth=4, gamma=2.0, min_child_weight=5)):
        mine = XGBoostRegressor(n_estimators=20, **params)
        mine.fit(x.iloc[:500], y.iloc[:500])
        settings = {**dict(max_depth=6, learning_rate=0.3, reg_lambda=1.0, gamma=0.0, min_child_weight=1), **params}
        reference = xgb.XGBRegressor(n_estimators=20, tree_method="exact", base_score=float(y.iloc[:500].mean()), **settings)
        reference.fit(x.iloc[:500], y.iloc[:500])
        assert np.abs(mine.predict(x.iloc[500:]) - reference.predict(x.iloc[500:])).max() < 1e-3


# ------------------------------------------------------------------------------------------------- LightGBM
def test_lightgbm_bins_follow_the_edges():
    x, _ = regression_data(500)
    model = LightGBMRegressor(max_bin=16)
    data = model._prepare_data(x.to_numpy())
    for j in range(x.shape[1]):
        assert data.n_bins[j] <= 16
        for b in range(len(data.edges[j])):
            assert np.array_equal(data.codes[:, j] <= b, x.to_numpy()[:, j] <= data.edges[j][b])


def test_lightgbm_one_bin_per_value_when_there_are_few_values():
    x = pd.DataFrame({"a": [1.0, 2.0, 2.0, 3.0, 3.0, 3.0]})
    data = LightGBMRegressor(max_bin=255)._prepare_data(x.to_numpy())
    assert list(data.edges[0]) == [1.5, 2.5] and list(data.codes[:, 0]) == [0, 1, 1, 2, 2, 2]


def test_lightgbm_histogram_subtraction_gives_the_histogram_of_the_other_child():
    x, y = regression_data(400)
    model = LightGBMRegressor(max_bin=32)
    data = model._prepare_data(x.to_numpy())
    rng = np.random.default_rng(3)
    g, h = rng.normal(size=400), rng.random(400) + 0.1
    features = np.arange(5, dtype=np.int32)
    rows = np.arange(400, dtype=np.int32)
    left, right = rows[rows % 3 == 0], rows[rows % 3 != 0]
    parent = model._histogram(data, g, h, rows, features)
    small = model._histogram(data, g, h, left, features)
    other = model._histogram(data, g, h, right, features)
    for whole, part, expected in zip(parent, small, other):
        assert np.allclose(whole - part, expected)


def test_lightgbm_never_has_more_leaves_than_num_leaves():
    x, y = regression_data(600)
    model = LightGBMRegressor(n_estimators=10, num_leaves=6, min_child_samples=5)
    model.fit(x, y)
    leaves = [tree.n_leaves for tree in model.estimators_]
    assert max(leaves) == 6 and min(leaves) >= 2


def test_lightgbm_grows_leaf_wise_not_level_wise():
    """The left part of the data is constant, so only the right part can be split. A tree with 4 leaves that is
    grown leaf by leaf must keep splitting on the right side: the root, then the right child, then again the right
    side. This is a thin and deep tree (depth 3). A balanced tree with 4 leaves has depth 2.
    (max_bin is big enough for one bin per value, so the cuts are exact.)"""
    a = np.arange(400.0)
    y = np.select([a < 350, a < 375, a < 390], [0.0, 1000.0, 1010.0], default=1030.0)
    model = LightGBMRegressor(n_estimators=1, num_leaves=4, min_child_samples=2, max_bin=512)
    model.fit(pd.DataFrame({"a": a}), pd.Series(y))
    tree = model.estimators_[0]
    assert tree.n_leaves == 4 and tree.depth == 3
    assert tree.threshold_[0] == 349.5                                      # the biggest jump is cut first


def test_lightgbm_respects_max_depth_and_min_child_samples():
    x, y = regression_data(500)
    model = LightGBMRegressor(n_estimators=5, num_leaves=64, max_depth=3, min_child_samples=30)
    model.fit(x, y)
    x_arr = x.to_numpy()
    for tree in model.estimators_:
        assert tree.depth <= 3
        _, counts = np.unique(tree.apply(x_arr), return_counts=True)
        assert counts.min() >= 30


def test_lightgbm_learns_and_improves_with_more_rounds():
    x, y = regression_data(900)
    few = LightGBMRegressor(n_estimators=3, learning_rate=0.1, num_leaves=8, min_child_samples=10)
    many = LightGBMRegressor(n_estimators=80, learning_rate=0.1, num_leaves=8, min_child_samples=10)
    for model in (few, many):
        model.fit(x.iloc[:700], y.iloc[:700])
    error = lambda m: rmse(y.iloc[700:], m.predict(x.iloc[700:]))
    assert error(many) < error(few) and error(many) < 0.5 * rmse(y.iloc[700:], np.full(200, y.iloc[:700].mean()))


def test_lightgbm_sampling_is_reproducible():
    x, y = regression_data(400)
    make = lambda: LightGBMRegressor(n_estimators=10, subsample=0.7, colsample_bytree=0.6, random_state=5, num_leaves=8)
    a, b = make(), make()
    a.fit(x, y)
    b.fit(x, y)
    assert np.array_equal(a.predict(x), b.predict(x))


def test_lightgbm_classifier_learns():
    x_train, y_train, x_test, y_test = cancer_data()
    model = LightGBMClassifier(n_estimators=40, num_leaves=8, min_child_samples=10)
    model.fit(x_train, y_train)
    assert (model.predict(x_test) == y_test.to_numpy()).mean() > 0.93
    probability = model.predict(x_test, return_score=True)
    assert probability.min() >= 0 and probability.max() <= 1


def test_lightgbm_is_close_to_the_real_library():
    lgb = pytest.importorskip("lightgbm")
    x, y = regression_data(900)
    mine = LightGBMRegressor(n_estimators=60, num_leaves=15, min_child_samples=20)
    mine.fit(x.iloc[:700], y.iloc[:700])
    reference = lgb.LGBMRegressor(n_estimators=60, num_leaves=15, min_child_samples=20, min_child_weight=1e-3, verbose=-1, n_jobs=1)
    reference.fit(x.iloc[:700], y.iloc[:700])
    ours = rmse(y.iloc[700:], mine.predict(x.iloc[700:]))
    theirs = rmse(y.iloc[700:], reference.predict(x.iloc[700:]))
    assert abs(ours - theirs) < 0.05 * theirs                               # within 5 %: the bins are not exactly the same


# ------------------------------------------------------------------------------------------------- parameters
@pytest.mark.parametrize("model_class", [XGBoostRegressor, XGBoostClassifier, LightGBMRegressor, LightGBMClassifier])
def test_invalid_common_parameters_are_rejected(model_class):
    with pytest.raises(ValueError):
        model_class(n_estimators=0)
    with pytest.raises(ValueError):
        model_class(learning_rate=0)
    with pytest.raises(ValueError):
        model_class(reg_lambda=-1)
    with pytest.raises(ValueError):
        model_class(subsample=1.5)
    with pytest.raises(ValueError):
        model_class(colsample_bytree=0)
    with pytest.raises(TypeError):
        model_class(random_state="seed")


def test_invalid_specific_parameters_are_rejected():
    with pytest.raises(ValueError):
        XGBoostRegressor(max_depth=0)
    with pytest.raises(ValueError):
        XGBoostRegressor(gamma=-1)
    with pytest.raises(ValueError):
        XGBoostRegressor(approach="gpu")
    with pytest.raises(ValueError):
        LightGBMRegressor(num_leaves=1)
    with pytest.raises(ValueError):
        LightGBMRegressor(max_bin=1)
    with pytest.raises(ValueError):
        LightGBMRegressor(min_child_samples=0)


@pytest.mark.parametrize("model_class", [XGBoostClassifier, LightGBMClassifier])
def test_classifiers_need_two_classes(model_class):
    x = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError):
        model_class().fit(x, pd.Series([0, 1, 2, 1]))


@pytest.mark.parametrize("model_class", [XGBoostRegressor, LightGBMRegressor])
def test_prediction_needs_a_fitted_model_and_the_right_features(model_class):
    x, y = regression_data(100)
    model = model_class(n_estimators=3)
    with pytest.raises(ValueError):
        model.predict(x)
    model.fit(x, y)
    with pytest.raises(ValueError):
        model.predict(x.iloc[:, :3])
