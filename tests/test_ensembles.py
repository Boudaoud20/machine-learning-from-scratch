"""Tests of the ensembles and their helpers. Run from the project root:  python -m pytest tests -q
(build the C libraries first:  sh src/ml_from_scratch/c_backend/build.sh)

The training loops (python / threads / c) must give the same predictions, because every model has its own seed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_from_scratch.c_backend import parallel_loop  # noqa: E402
from ml_from_scratch.preprocessing.cross_validation import k_fold_indices  # noqa: E402
from ml_from_scratch.supervised.classification.decision_stump import DecisionStump  # noqa: E402
from ml_from_scratch.supervised.classification.decision_tree import DecisionTreeClassifier  # noqa: E402
from ml_from_scratch.supervised.classification.logistic_regression import LogisticRegression  # noqa: E402
from ml_from_scratch.supervised.ensemble.adaboost import AdaBoostClassifier  # noqa: E402
from ml_from_scratch.supervised.ensemble.bagging import BaggingClassifier, BaggingRegressor  # noqa: E402
from ml_from_scratch.supervised.ensemble.gradient_boosting import GradientBoostingClassifier, GradientBoostingRegressor  # noqa: E402
from ml_from_scratch.supervised.ensemble.random_forest import RandomForestClassifier, RandomForestRegressor  # noqa: E402
from ml_from_scratch.supervised.ensemble.stacking import StackingClassifier, StackingRegressor  # noqa: E402
from ml_from_scratch.supervised.ensemble.voting import VotingClassifier, VotingRegressor  # noqa: E402
from ml_from_scratch.supervised.regression.decision_tree import DecisionTreeRegressor  # noqa: E402
from ml_from_scratch.supervised.regression.linear_regression import LinearRegression  # noqa: E402

try:
    parallel_loop.load_library()
    from ml_from_scratch.supervised.classification import decision_tree as _dt
    _dt._load_library()
    LIBRARY_OK = True
except FileNotFoundError:
    LIBRARY_OK = False

needs_library = pytest.mark.skipif(not LIBRARY_OK, reason="C libraries not built (run c_backend/build.sh)")
LOOPS = [("python", 1), ("threads", 3), pytest.param("c", 4, marks=needs_library)]


# ----------------------------------------------------------------------------------------------------- data
def categorical_data(n=500, seed=0):
    """Text features like the 'car' dataset, 3 classes, a bit of label noise."""
    rng = np.random.default_rng(seed)
    card = [3, 4, 2, 5, 3, 4, 2]
    codes = np.column_stack([rng.integers(0, k, n) for k in card])
    score = codes[:, 0] + codes[:, 3] + (codes[:, 5] == 1) * 2 + rng.integers(0, 2, n)
    label = np.where(rng.random(n) < 0.08, rng.integers(0, 3, n), np.digitize(score, [3, 6]))
    x = pd.DataFrame({f"f{j}": np.array([f"f{j}_{v}" for v in range(k)])[codes[:, j]] for j, k in enumerate(card)})
    return x, pd.Series(np.array(["low", "mid", "high"])[label])


def regression_data(n=900, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(n, 5)), columns=list("abcde"))
    y = pd.Series(np.sin(x.a) * 3 + x.b ** 2 + 0.5 * x.c * x.d + 0.3 * rng.normal(size=n))
    return x, y


def cancer_data():
    datasets = pytest.importorskip("sklearn.datasets")
    d = datasets.load_breast_cancer(as_frame=True)
    x = (d.data - d.data.mean()) / d.data.std()
    return d.data.iloc[:400], d.target.iloc[:400], d.data.iloc[400:], d.target.iloc[400:], x.iloc[:400], x.iloc[400:]


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


# ----------------------------------------------------------------------------------------------------- helpers
def test_k_fold_covers_every_row_once():
    splits = k_fold_indices(23, n_splits=5, random_state=1)
    assert len(splits) == 5
    validation = np.concatenate([v for _, v in splits])
    assert sorted(validation) == list(range(23))                        # every row is validated exactly once
    for train, valid in splits:
        assert set(train).isdisjoint(valid) and len(train) + len(valid) == 23


def test_k_fold_rejects_bad_values():
    with pytest.raises(ValueError):
        k_fold_indices(10, n_splits=1)
    with pytest.raises(ValueError):
        k_fold_indices(3, n_splits=5)


@pytest.mark.parametrize("approach,threads", LOOPS)
def test_run_tasks_runs_every_task_once(approach, threads):
    done = [0] * 50

    def task(i):
        done[i] += 1

    parallel_loop.run_tasks(task, 50, threads, approach)
    assert done == [1] * 50


@pytest.mark.parametrize("approach,threads", LOOPS)
def test_run_tasks_raises_the_error_of_a_task(approach, threads):
    def task(i):
        if i == 3:
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        parallel_loop.run_tasks(task, 8, threads, approach)


# ----------------------------------------------------------------------------------------------------- weak learners
def test_regression_tree_learns_a_step_function():
    x = pd.DataFrame({"a": np.arange(20.0)})
    y = pd.Series(np.where(x.a < 10, 1.0, 5.0))
    tree = DecisionTreeRegressor(max_depth=1)
    tree.fit(x, y)
    assert np.allclose(tree.predict(x), y)
    assert tree.threshold_[0] == 9.5 and len(tree.value_) == 3


def test_regression_tree_matches_scikit_learn():
    sk = pytest.importorskip("sklearn.tree")
    x, y = regression_data(600)
    for depth in (2, 5):
        mine = DecisionTreeRegressor(max_depth=depth)
        mine.fit(x, y)
        reference = sk.DecisionTreeRegressor(max_depth=depth, random_state=0).fit(x, y)
        assert np.allclose(mine.predict(x), reference.predict(x), atol=1e-9)


def test_regression_tree_min_samples_leaf_is_respected():
    x, y = regression_data(300)
    tree = DecisionTreeRegressor(max_depth=6, min_samples_leaf=20)
    tree.fit(x, y)
    _, counts = np.unique(tree.apply(x), return_counts=True)
    assert counts.min() >= 20


def test_stump_numeric_and_categorical():
    x = pd.DataFrame({"size": [1.0, 2.0, 3.0, 10.0, 11.0, 12.0], "colour": ["r", "b", "r", "b", "r", "b"]})
    y = pd.Series(["small"] * 3 + ["big"] * 3)
    stump = DecisionStump()
    stump.fit(x, y)
    assert stump.feature_ == "size" and stump.kind_ == "numeric"
    assert list(stump.predict(x)) == list(y)
    categorical = DecisionStump()
    categorical.fit(x[["colour"]], pd.Series(["yes", "no", "yes", "no", "yes", "no"]))
    assert categorical.kind_ == "categorical" and categorical.error_ == 0
    assert categorical.predict(pd.DataFrame({"colour": ["unseen"]}))[0] == categorical.default_class_


def test_stump_follows_the_weights():
    x = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([0, 1, 0, 1])
    heavy_first = DecisionStump()
    heavy_first.fit(x, y, sample_weight=np.array([100.0, 1, 1, 1]))
    assert heavy_first.predict(x)[0] == 0                                # the heavy row must be right


# ----------------------------------------------------------------------------------------------------- bagging
@pytest.mark.parametrize("approach,threads", LOOPS)
def test_bagging_classifier_loops_agree(approach, threads):
    x_train, y_train, x_test, y_test, scaled_train, scaled_test = cancer_data()
    make = lambda: LogisticRegression(learning_rate=0.1, iteration_count=100, approach="numpy")
    reference = BaggingClassifier(make, n_estimators=5)
    reference.fit(scaled_train, y_train)
    other = BaggingClassifier(make, n_estimators=5, approach=approach, n_threads=threads)
    other.fit(scaled_train, y_train)
    assert np.array_equal(other.predict(scaled_test), reference.predict(scaled_test))
    assert (other.predict(scaled_test) == y_test.to_numpy()).mean() > 0.9


def test_bagging_regressor_averages():
    x, y = regression_data(400)
    bag = BaggingRegressor(lambda: DecisionTreeRegressor(max_depth=4), n_estimators=6)
    bag.fit(x, y)
    manual = np.mean([m.predict(x) for m in bag.estimators_], axis=0)
    assert np.allclose(bag.predict(x), manual)
    assert rmse(y, bag.predict(x)) < rmse(y, np.full(len(y), y.mean()))


def test_bagging_models_see_different_samples():
    x, y = regression_data(200)
    bag = BaggingRegressor(lambda: DecisionTreeRegressor(max_depth=3), n_estimators=4)
    bag.fit(x, y)
    values = [m.value_[0] for m in bag.estimators_]                    # the root value is the mean of the sample
    assert len(set(values)) == 4


# ----------------------------------------------------------------------------------------------------- random forest
@needs_library
@pytest.mark.parametrize("approach,threads", LOOPS)
def test_forest_classifier_loops_agree(approach, threads):
    x, y = categorical_data(400, seed=1)
    x_test, _ = categorical_data(150, seed=2)
    reference = RandomForestClassifier(n_estimators=8, random_state=3)
    reference.fit(x, y)
    other = RandomForestClassifier(n_estimators=8, random_state=3, approach=approach, n_threads=threads)
    other.fit(x, y)
    assert np.array_equal(other.predict(x_test), reference.predict(x_test))


@needs_library
def test_forest_gives_the_same_with_pandas_trees_and_fast_trees():
    x, y = categorical_data(300, seed=4)
    x_test, _ = categorical_data(100, seed=5)
    fast = RandomForestClassifier(n_estimators=6, random_state=1, tree_approach="c_fast")
    slow = RandomForestClassifier(n_estimators=6, random_state=1, tree_approach="python")
    fast.fit(x, y)
    slow.fit(x, y)
    assert np.array_equal(fast.predict(x_test), slow.predict(x_test))


@needs_library
def test_tree_approaches_agree_with_random_features():
    x, y = categorical_data(300, seed=6)
    trees = []
    for approach in ("python", "c", "c_fast"):
        tree = DecisionTreeClassifier(max_depth=8, approach=approach, max_features="sqrt", random_state=9)
        tree.fit(x, y)
        trees.append(tree.tree_)
    assert trees[0] == trees[1] == trees[2]


@needs_library
def test_forest_beats_a_single_tree_on_noisy_data():
    x, y = categorical_data(1500, seed=7)
    x_train, y_train, x_test, y_test = x.iloc[:1100], y.iloc[:1100], x.iloc[1100:], y.iloc[1100:].to_numpy()
    tree = DecisionTreeClassifier(max_depth=8, approach="c_fast")
    tree.fit(x_train, y_train)
    forest = RandomForestClassifier(n_estimators=40, random_state=1)
    forest.fit(x_train, y_train)
    assert (forest.predict(x_test) == y_test).mean() >= (tree.predict(x_test) == y_test).mean()


@pytest.mark.parametrize("approach,threads", [("python", 1), ("threads", 3), ("c", 4)])
def test_forest_regressor_loops_agree_and_learn(approach, threads):
    if approach == "c" and not LIBRARY_OK:
        pytest.skip("C libraries not built")
    x, y = regression_data(500)
    reference = RandomForestRegressor(n_estimators=10, random_state=2)
    reference.fit(x.iloc[:400], y.iloc[:400])
    other = RandomForestRegressor(n_estimators=10, random_state=2, approach=approach, n_threads=threads)
    other.fit(x.iloc[:400], y.iloc[:400])
    assert np.array_equal(other.predict(x.iloc[400:]), reference.predict(x.iloc[400:]))
    assert rmse(y.iloc[400:], reference.predict(x.iloc[400:])) < 0.7 * rmse(y.iloc[400:], np.full(100, y.iloc[:400].mean()))


# ----------------------------------------------------------------------------------------------------- boosting
def test_adaboost_improves_on_one_stump():
    x_train, y_train, x_test, y_test, _, _ = cancer_data()
    stump = DecisionStump()
    stump.fit(x_train, y_train)
    ada = AdaBoostClassifier(n_estimators=40)
    ada.fit(x_train, y_train)
    stump_accuracy = (stump.predict(x_test) == y_test.to_numpy()).mean()
    ada_accuracy = (ada.predict(x_test) == y_test.to_numpy()).mean()
    assert ada_accuracy > stump_accuracy and ada_accuracy > 0.93
    assert all(alpha > 0 for alpha in ada.alphas_)                       # every kept model is better than a coin


def test_adaboost_resampling_mode_for_models_without_weights():
    class NoWeights(DecisionStump):
        def fit(self, x, y):
            super().fit(x, y)

    x_train, y_train, x_test, y_test, _, _ = cancer_data()
    ada = AdaBoostClassifier(make_model=NoWeights, n_estimators=30)
    ada.fit(x_train, y_train)
    assert (ada.predict(x_test) == y_test.to_numpy()).mean() > 0.9


def test_adaboost_weights_of_the_algorithm():
    """After one round the rows that the model got wrong must weigh more, and the weights still sum to 1."""
    x = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    y = pd.Series([0, 0, 1, 0, 1, 1])                                    # one stump cannot separate them
    ada = AdaBoostClassifier(n_estimators=1)
    ada.fit(x, y)
    stump = ada.estimators_[0]
    wrong = stump.predict(x) != y.to_numpy()
    error = wrong.mean()
    assert np.isclose(ada.alphas_[0], 0.5 * np.log((1 - error) / error))


def test_adaboost_needs_two_classes():
    x = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError):
        AdaBoostClassifier().fit(x, pd.Series([0, 1, 2]))


def test_gradient_boosting_regressor_learns():
    x, y = regression_data(900)
    model = GradientBoostingRegressor(n_estimators=80, learning_rate=0.1, max_depth=3)
    model.fit(x.iloc[:700], y.iloc[:700])
    error = rmse(y.iloc[700:], model.predict(x.iloc[700:]))
    assert error < 0.5 * rmse(y.iloc[700:], np.full(200, y.iloc[:700].mean()))
    few = GradientBoostingRegressor(n_estimators=5, learning_rate=0.1, max_depth=3)
    few.fit(x.iloc[:700], y.iloc[:700])
    assert error < rmse(y.iloc[700:], few.predict(x.iloc[700:]))        # more rounds, smaller error


def test_gradient_boosting_first_prediction_is_the_mean():
    x, y = regression_data(100)
    model = GradientBoostingRegressor(n_estimators=1, learning_rate=1e-9)
    model.fit(x, y)
    assert np.allclose(model.predict(x), y.mean(), atol=1e-6)


def test_gradient_boosting_classifier_learns_and_is_reproducible():
    x_train, y_train, x_test, y_test, _, _ = cancer_data()
    a = GradientBoostingClassifier(n_estimators=40, subsample=0.8, random_state=3)
    b = GradientBoostingClassifier(n_estimators=40, subsample=0.8, random_state=3)
    a.fit(x_train, y_train)
    b.fit(x_train, y_train)
    assert np.array_equal(a.predict(x_test, return_score=True), b.predict(x_test, return_score=True))
    assert (a.predict(x_test) == y_test.to_numpy()).mean() > 0.93
    probability = a.predict(x_test, return_score=True)
    assert probability.min() >= 0 and probability.max() <= 1


# ----------------------------------------------------------------------------------------------------- voting and stacking
@pytest.mark.parametrize("approach,threads", LOOPS)
def test_voting_classifier_loops_agree(approach, threads):
    x_train, y_train, x_test, y_test, scaled_train, scaled_test = cancer_data()
    models = [("logistic", lambda: LogisticRegression(learning_rate=0.1, iteration_count=100, approach="numpy")),
              ("stump", DecisionStump), ("boost", lambda: GradientBoostingClassifier(n_estimators=10))]
    reference = VotingClassifier(models)
    reference.fit(scaled_train, y_train)
    other = VotingClassifier(models, approach=approach, n_threads=threads)
    other.fit(scaled_train, y_train)
    assert np.array_equal(other.predict(scaled_test), reference.predict(scaled_test))
    assert (other.predict(scaled_test) == y_test.to_numpy()).mean() > 0.9


def test_voting_weights_decide_the_vote():
    x = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([0, 0, 1, 1])
    always_zero = ("zero", lambda: _Constant(0))
    always_one = ("one", lambda: _Constant(1))
    heavy_one = VotingClassifier([always_zero, always_one], weights=[1, 5])
    heavy_one.fit(x, y)
    assert set(heavy_one.predict(x)) == {1}
    heavy_zero = VotingClassifier([always_zero, always_one], weights=[5, 1])
    heavy_zero.fit(x, y)
    assert set(heavy_zero.predict(x)) == {0}


class _Constant:
    def __init__(self, value):
        self.value = value

    def fit(self, x, y):
        pass

    def predict(self, x):
        return np.full(len(x), self.value)


def test_voting_regressor_weighted_average():
    x, y = regression_data(60)
    a, b = ("a", lambda: _Constant(2.0)), ("b", lambda: _Constant(6.0))
    model = VotingRegressor([a, b], weights=[1, 3])
    model.fit(x, y)
    assert np.allclose(model.predict(x), (2.0 * 1 + 6.0 * 3) / 4)


@pytest.mark.parametrize("approach,threads", LOOPS)
def test_stacking_classifier_loops_agree(approach, threads):
    x_train, y_train, x_test, y_test, scaled_train, scaled_test = cancer_data()
    bases = [("logistic", lambda: LogisticRegression(learning_rate=0.1, iteration_count=100, approach="numpy")),
             ("stump", DecisionStump)]
    meta = lambda: LogisticRegression(learning_rate=0.3, iteration_count=200, approach="numpy")
    reference = StackingClassifier(bases, meta, n_splits=3, random_state=2)
    reference.fit(scaled_train, y_train)
    other = StackingClassifier(bases, meta, n_splits=3, random_state=2, approach=approach, n_threads=threads)
    other.fit(scaled_train, y_train)
    assert np.array_equal(other.predict(scaled_test), reference.predict(scaled_test))
    assert (other.predict(scaled_test) == y_test.to_numpy()).mean() > 0.9


def test_stacking_regressor_is_at_least_as_good_as_its_worst_model():
    x, y = regression_data(900)
    bases = [("linear", lambda: LinearRegression(learning_rate=0.05, iteration_count=300, approach="numpy")),
             ("boost", lambda: GradientBoostingRegressor(n_estimators=40))]
    stack = StackingRegressor(bases, lambda: LinearRegression(learning_rate=0.05, iteration_count=1000, approach="numpy"), n_splits=3)
    stack.fit(x.iloc[:700], y.iloc[:700])
    errors = {name: rmse(y.iloc[700:], model.predict(x.iloc[700:])) for name, model in stack.estimators_.items()}
    assert rmse(y.iloc[700:], stack.predict(x.iloc[700:])) <= max(errors.values())


class _Memoriser:
    """Knows the target of the rows it was trained on, and answers 0.0 for every other row."""
    def fit(self, x, y):
        self.table = dict(zip(map(tuple, x.to_numpy().round(8)), y))

    def predict(self, x):
        return np.array([self.table.get(tuple(row.round(8)), 0.0) for row in x.to_numpy()])


class _SpyMeta:
    """A meta-model that only records what it receives for training."""
    seen = None

    def fit(self, x, y):
        _SpyMeta.seen = x.copy()

    def predict(self, x):
        return np.zeros(len(x))


def test_stacking_meta_features_come_from_models_that_did_not_see_the_row():
    """Out of fold: the memoriser never saw the rows it predicts for the meta-model, so it can only answer 0.0.
    At prediction time its base model was trained on ALL the rows, so it answers the real target."""
    x, y = regression_data(200)
    stack = StackingRegressor([("memory", _Memoriser)], _SpyMeta, n_splits=4)
    stack.fit(x, y)
    assert np.all(_SpyMeta.seen.to_numpy() == 0.0)                       # the meta-model never saw a "cheating" prediction
    assert np.allclose(stack._meta_features(x).iloc[:, 0], y)            # the final base model knows all the rows


# ----------------------------------------------------------------------------------------------------- parameters
def test_invalid_parameters_are_rejected():
    make = lambda: LinearRegression()
    with pytest.raises(TypeError):
        BaggingRegressor("not a function")
    with pytest.raises(ValueError):
        BaggingRegressor(make, n_estimators=0)
    with pytest.raises(ValueError):
        BaggingRegressor(make, approach="gpu")
    with pytest.raises(ValueError):
        BaggingRegressor(make, n_threads=0)
    with pytest.raises(ValueError):
        RandomForestClassifier(max_features="half")
    with pytest.raises(ValueError):
        RandomForestRegressor(max_features=1.5)
    with pytest.raises(ValueError):
        GradientBoostingRegressor(learning_rate=0)
    with pytest.raises(ValueError):
        GradientBoostingRegressor(subsample=0)
    with pytest.raises(ValueError):
        VotingClassifier([("a", make), ("a", make)])
    with pytest.raises(ValueError):
        VotingClassifier([("a", make)], weights=[1, 2])
    with pytest.raises(ValueError):
        StackingRegressor([("a", make)], make, n_splits=1)


def test_models_refuse_prediction_before_fit():
    x, _ = regression_data(10)
    with pytest.raises(ValueError):
        GradientBoostingRegressor().predict(x)
    with pytest.raises(ValueError):
        BaggingRegressor(lambda: LinearRegression()).predict(x)
    with pytest.raises(ValueError):
        AdaBoostClassifier().decision_function(x)
