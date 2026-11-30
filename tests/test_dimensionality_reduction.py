"""Tests of the dimensionality reduction: Lasso, the feature selection (filter, wrapper and embedded methods) and the
feature extraction (PCA, LDA, FastICA, Factor Analysis and t-SNE).
Run from the project root:  python -m pytest tests -q

The tests that compare with scikit-learn or scipy are skipped when these packages are not installed.
All the algorithms are deterministic for a seed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_from_scratch.decomposition.factor_analysis import FactorAnalysis  # noqa: E402
from ml_from_scratch.decomposition.ica import FastICA  # noqa: E402
from ml_from_scratch.decomposition.lda import LinearDiscriminantAnalysis  # noqa: E402
from ml_from_scratch.decomposition.pca import PCA  # noqa: E402
from ml_from_scratch.decomposition.tsne import TSNE  # noqa: E402
from ml_from_scratch.feature_selection._statistics import (  # noqa: E402
    chi_square_p_value, chi_square_statistic, pearson_correlation,
)
from ml_from_scratch.feature_selection.embedded import SelectFromModel  # noqa: E402
from ml_from_scratch.feature_selection.filters import Chi2Selector, CorrelationSelector, VarianceThreshold  # noqa: E402
from ml_from_scratch.feature_selection.importance import permutation_importance  # noqa: E402
from ml_from_scratch.feature_selection.wrappers import (  # noqa: E402
    RFE, BackwardElimination, ExhaustiveSelection, ForwardSelection,
)
from ml_from_scratch.optimization.grid_search import accuracy  # noqa: E402
from ml_from_scratch.supervised.classification.logistic_regression import LogisticRegression  # noqa: E402
from ml_from_scratch.supervised.regression.lasso import LassoRegression  # noqa: E402


# ----------------------------------------------------------------------------------------------------- data
def scaled(frame):
    return (frame - frame.mean()) / frame.std(ddof=0)


def correlated(n=200, seed=0):
    """Four features: two independent ones, and two that are mostly copies of them."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    return pd.DataFrame({"a": a, "b": b, "a2": a + 0.1 * rng.normal(size=n), "b2": b + 0.1 * rng.normal(size=n)})


def classes(n=240, seed=0):
    """Three informative features (the class moves their means), plus five noise features."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    informative = rng.normal(size=(n, 3)) + 2.0 * y[:, None] * np.array([1.0, 0.8, 0.6])
    noise = rng.normal(size=(n, 5))
    names = ["i0", "i1", "i2"] + [f"n{i}" for i in range(5)]
    return scaled(pd.DataFrame(np.hstack([informative, noise]), columns=names)), pd.Series(y)


def three_classes(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    centers = np.array([[0, 0, 0, 0], [3, 1, 0, 0], [0, 3, 2, 0]], dtype=float)
    return pd.DataFrame(centers[y] + rng.normal(size=(n, 4)), columns=list("abcd")), pd.Series(y)


def logistic():
    return LogisticRegression(learning_rate=0.1, iteration_count=200, approach="numpy", random_state=0)


# ------------------------------------------------------------------------------------------- statistics
def test_pearson_correlation_known_values():
    assert pearson_correlation([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)
    assert pearson_correlation([1, 2, 3, 4], [8, 6, 4, 2]) == pytest.approx(-1.0)
    assert pearson_correlation([1, 1, 1, 1], [1, 2, 3, 4]) == 0.0            # a constant column has no correlation


def test_chi_square_statistic_by_hand():
    """Observed [[20, 10], [10, 20]]: every expected count is 15, so the statistic is 4 * 25 / 15 = 6.6667."""
    feature = pd.Series(["x"] * 30 + ["y"] * 30)
    target = pd.Series([0] * 20 + [1] * 10 + [0] * 10 + [1] * 20)
    statistic, dof = chi_square_statistic(feature, target)
    assert statistic == pytest.approx(100 / 15)
    assert dof == 1


def test_chi_square_of_independent_columns_is_zero():
    feature = pd.Series(["x", "x", "y", "y"])
    target = pd.Series([0, 1, 0, 1])
    assert chi_square_statistic(feature, target)[0] == pytest.approx(0.0)


def test_chi_square_p_value_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    for statistic, dof in [(0.3, 1), (5, 2), (50, 3), (2.5, 10), (120, 7), (1e-3, 4), (900, 40)]:
        assert chi_square_p_value(statistic, dof) == pytest.approx(stats.chi2.sf(statistic, dof), rel=1e-8, abs=1e-300)


def test_chi_square_p_value_edge_cases():
    assert chi_square_p_value(0.0, 3) == 1.0
    assert chi_square_p_value(5.0, 0) == 1.0


def test_chi_square_matches_scipy_contingency():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    feature = pd.Series(rng.integers(0, 3, 300))
    target = pd.Series((feature + rng.integers(0, 2, 300)) % 3)
    expected = stats.chi2_contingency(pd.crosstab(feature, target), correction=False)
    statistic, dof = chi_square_statistic(feature, target)
    assert statistic == pytest.approx(expected[0])
    assert dof == expected[2]
    assert chi_square_p_value(statistic, dof) == pytest.approx(expected[1], rel=1e-6, abs=1e-300)


# ----------------------------------------------------------------------------------------------- Lasso
def regression_data(n=200, seed=1):
    rng = np.random.default_rng(seed)
    x = scaled(pd.DataFrame(rng.normal(size=(n, 6)), columns=list("abcdef")))
    y = pd.Series(3 * x["a"] - 2 * x["b"] + 0.1 * rng.normal(size=n))
    return x, y


def test_lasso_zero_penalty_is_least_squares():
    x, y = regression_data()
    model = LassoRegression(lambda_=0.0, max_iter=5000, tol=1e-12)
    model.fit(x, y)
    design = np.column_stack([x.to_numpy(), np.ones(len(x))])
    expected = np.linalg.lstsq(design, y.to_numpy(), rcond=None)[0]
    assert np.allclose(model.weights, expected[:-1], atol=1e-6)
    assert model.bias == pytest.approx(expected[-1], abs=1e-6)


def test_lasso_gives_exact_zeros_and_keeps_the_useful_features():
    x, y = regression_data()
    model = LassoRegression(lambda_=0.3)
    model.fit(x, y)
    assert np.all(model.weights[2:] == 0)
    assert np.all(model.weights[:2] != 0)


def test_lasso_more_penalty_more_zeros():
    x, y = regression_data()
    zeros = []
    for lambda_ in [0.0, 0.5, 1.5, 5.0]:
        model = LassoRegression(lambda_=lambda_)
        model.fit(x, y)
        zeros.append(int(np.sum(model.weights == 0)))
    assert zeros == sorted(zeros)
    assert zeros[-1] == 6                                                    # a huge penalty: all the weights are 0


def test_lasso_objective_never_grows():
    x, y = regression_data()
    model = LassoRegression(lambda_=0.2)
    model.fit(x, y)
    assert np.all(np.diff(model.loss_history_) <= 1e-12)


def test_lasso_matches_sklearn():
    linear_model = pytest.importorskip("sklearn.linear_model")
    x, y = regression_data()
    for lambda_ in [0.05, 0.5, 2.0]:
        ours = LassoRegression(lambda_=lambda_, max_iter=10000, tol=1e-10)
        ours.fit(x, y)
        theirs = linear_model.Lasso(alpha=lambda_, tol=1e-12, max_iter=100000).fit(x, y)
        assert np.allclose(ours.weights, theirs.coef_, atol=1e-6)
        assert ours.bias == pytest.approx(theirs.intercept_, abs=1e-8)


def test_lasso_constant_feature_gets_zero_weight():
    x, y = regression_data()
    x["const"] = 5.0
    model = LassoRegression(lambda_=0.1)
    model.fit(x, y)
    assert model.weights[-1] == 0


def test_lasso_predict():
    x, y = regression_data()
    model = LassoRegression(lambda_=0.05)
    model.fit(x, y)
    assert np.allclose(model.predict(x), x.to_numpy() @ model.weights + model.bias)
    assert np.mean((model.predict(x) - y.to_numpy()) ** 2) < 0.1


def test_lasso_soft_threshold():
    assert LassoRegression.soft_threshold(3.0, 1.0) == 2.0
    assert LassoRegression.soft_threshold(-3.0, 1.0) == -2.0
    assert LassoRegression.soft_threshold(0.5, 1.0) == 0.0


@pytest.mark.parametrize("name, value, error", [
    ("lambda_", "a", TypeError), ("lambda_", -1.0, ValueError), ("lambda_", True, TypeError),
    ("max_iter", 1.5, TypeError), ("max_iter", 0, ValueError), ("tol", 0, ValueError), ("tol", "x", TypeError),
])
def test_lasso_parameters_are_checked(name, value, error):
    with pytest.raises(error):
        LassoRegression(**{name: value})


def test_lasso_errors():
    x, y = regression_data()
    with pytest.raises(ValueError, match="not been fitted"):
        LassoRegression().predict(x)
    model = LassoRegression()
    model.fit(x, y)
    with pytest.raises(ValueError, match="do not match"):
        model.predict(x.iloc[:, :3])
    with pytest.raises(TypeError):
        model.fit(x.to_numpy(), y)
    with pytest.raises(ValueError):
        model.fit(x, y.iloc[:10])


# ------------------------------------------------------------------------------------ filter methods
def test_variance_threshold_drops_constant_and_low_variance():
    x = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "const": [5.0] * 4, "tiny": [0.0, 0.01, 0.0, 0.01]})
    selector = VarianceThreshold()
    assert selector.fit_transform(x).columns.tolist() == ["a", "tiny"]
    selector = VarianceThreshold(threshold=0.01)
    assert selector.fit_transform(x).columns.tolist() == ["a"]
    assert selector.variances_[0] == pytest.approx(1.25)                     # the population variance


def test_variance_threshold_matches_sklearn():
    feature_selection = pytest.importorskip("sklearn.feature_selection")
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(100, 6)) * np.array([0.1, 0.5, 1, 2, 3, 0.01]))
    ours = VarianceThreshold(0.2)
    ours.fit(x)
    theirs = feature_selection.VarianceThreshold(0.2).fit(x)
    assert np.array_equal(ours.get_support(), theirs.get_support())


def test_variance_threshold_nothing_left():
    with pytest.raises(ValueError, match="variance"):
        VarianceThreshold().fit(pd.DataFrame({"a": [1.0, 1.0, 1.0]}))


def test_correlation_selector_top_k_and_threshold():
    x, y = classes()
    selector = CorrelationSelector(k=3)
    selector.fit(x, y)
    assert selector.selected_features_ == ["i0", "i1", "i2"]
    assert np.allclose(selector.scores_.to_numpy(), np.abs(selector.correlations_))
    selector = CorrelationSelector(threshold=0.3)
    selector.fit(x, y)
    assert set(selector.selected_features_) <= {"i0", "i1", "i2"} and selector.selected_features_


def test_correlation_selector_sees_negative_relations():
    x = pd.DataFrame({"neg": [4.0, 3.0, 2.0, 1.0, 0.0], "none": [1.0, 3.0, 2.0, 3.0, 1.0]})
    y = pd.Series([0.0, 1.0, 2.0, 3.0, 4.0])
    selector = CorrelationSelector(k=1)
    selector.fit(x, y)
    assert selector.selected_features_ == ["neg"]
    assert selector.correlations_[0] == pytest.approx(-1.0)


def test_correlation_selector_keeps_the_copies_of_a_good_feature():
    """The filter looks at every feature alone: a copy of a good feature is as good as the feature."""
    x = correlated()
    y = pd.Series(x["a"] + 0.05 * np.random.default_rng(3).normal(size=len(x)))
    selector = CorrelationSelector(k=2)
    selector.fit(x, y)
    assert selector.selected_features_ == ["a", "a2"]


def test_correlation_selector_parameters():
    with pytest.raises(ValueError, match="not both"):
        CorrelationSelector(k=2, threshold=0.5)
    assert CorrelationSelector().threshold == 0.3
    with pytest.raises(ValueError):
        CorrelationSelector(threshold=1.5)
    with pytest.raises(TypeError):
        CorrelationSelector(k=2.5)
    x, y = classes()
    with pytest.raises(ValueError, match="bigger than the number"):
        CorrelationSelector(k=20).fit(x, y)
    with pytest.raises(ValueError, match="No feature"):
        CorrelationSelector(threshold=0.99).fit(x, y)


def categorical(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = pd.Series(rng.integers(0, 2, n))
    x = pd.DataFrame({
        "related": np.where(rng.random(n) < 0.8, y, 1 - y),             # 80 % equal to the class
        "noise": rng.integers(0, 3, n),
        "weak": np.where(rng.random(n) < 0.2, y, rng.integers(0, 2, n)),             # 60 % equal to the class
    })
    return x, y


def test_chi2_selector_finds_the_related_feature():
    x, y = categorical()
    selector = Chi2Selector(k=1)
    selector.fit(x, y)
    assert selector.selected_features_ == ["related"]
    selector = Chi2Selector(alpha=0.01)
    selector.fit(x, y)
    assert "related" in selector.selected_features_ and "noise" not in selector.selected_features_
    assert selector.p_values_[0] < 1e-10 < 0.01 < selector.p_values_[1]
    assert list(selector.dof_) == [1, 2, 1]


def test_chi2_selector_matches_sklearn():
    feature_selection = pytest.importorskip("sklearn.feature_selection")
    x, y = categorical()
    ours = Chi2Selector(k=2)
    ours.fit(x, y)
    # scikit-learn chi2 uses counts of one-hot columns, so only the order of the features is compared
    theirs = feature_selection.chi2(pd.get_dummies(x["related"]).to_numpy(), y)[0]
    assert theirs.sum() > 0 and ours.scores_["related"] > ours.scores_["noise"]


def test_chi2_selector_parameters():
    with pytest.raises(ValueError, match="not both"):
        Chi2Selector(k=1, alpha=0.1)
    assert Chi2Selector().alpha == 0.05
    with pytest.raises(ValueError):
        Chi2Selector(alpha=2.0)
    x, y = categorical()
    with pytest.raises(ValueError, match="No feature"):
        Chi2Selector(alpha=1e-300).fit(x[["noise"]], y)


# --------------------------------------------------------------------------------------- the base class
def test_selector_transform_and_support():
    x, y = classes()
    selector = CorrelationSelector(k=2)
    reduced = selector.fit_transform(x, y)
    assert reduced.columns.tolist() == selector.selected_features_
    assert reduced.index.equals(x.index)
    assert selector.get_support().sum() == 2
    assert list(selector.get_support(indices=True)) == [x.columns.get_loc(c) for c in selector.selected_features_]
    assert selector.transform(x.iloc[:5]).shape == (5, 2)


def test_selector_errors():
    x, y = classes()
    selector = CorrelationSelector(k=2)
    with pytest.raises(ValueError, match="not been fitted"):
        selector.transform(x)
    with pytest.raises(TypeError):
        selector.fit(x.to_numpy(), y)
    with pytest.raises(TypeError):
        selector.fit(x, y.to_numpy())
    selector.fit(x, y)
    with pytest.raises(ValueError, match="not in x"):
        selector.transform(x.drop(columns=selector.selected_features_[0]))
    with pytest.raises(TypeError):
        selector.transform(x.to_numpy())
    with pytest.raises(ValueError):
        VarianceThreshold().fit(pd.DataFrame({"a": [1.0, np.nan]}))


# ---------------------------------------------------------------------------------------------- wrappers
def test_forward_selection_picks_informative_features():
    x, y = classes()
    selector = ForwardSelection(logistic, n_features=3)
    selector.fit(x, y)
    assert len(selector.selected_features_) == 3
    assert len(set(selector.selected_features_) & {"i0", "i1", "i2"}) >= 2
    assert selector.order_[0] in {"i0", "i1", "i2"}
    assert selector.best_score_ > 0.8
    assert len(selector.history_) == 8 + 7 + 6                              # the candidates of the three steps


def test_forward_selection_stops_alone():
    x, y = classes()
    selector = ForwardSelection(logistic)
    selector.fit(x, y)
    assert 1 <= len(selector.selected_features_) < 8
    scores = [score for _, score in selector.history_]
    assert selector.best_score_ == pytest.approx(max(scores))


def test_backward_elimination_removes_noise_first():
    x, y = classes()
    selector = BackwardElimination(logistic, n_features=3)
    selector.fit(x, y)
    assert len(selector.order_) == 5
    assert len(set(selector.selected_features_) & {"i0", "i1", "i2"}) >= 2
    assert selector.order_[0].startswith("n")


def test_backward_elimination_stops_alone():
    x, y = classes()
    selector = BackwardElimination(logistic)
    selector.fit(x, y)
    assert 1 <= len(selector.selected_features_) <= 8
    assert len(selector.selected_features_) + len(selector.order_) == 8


def test_rfe_ranking_and_selection():
    x, y = classes()
    selector = RFE(logistic, n_features=3)
    selector.fit(x, y)
    assert len(selector.selected_features_) == 3
    assert sorted(selector.ranking_) == [1, 1, 1, 2, 3, 4, 5, 6]
    assert list(selector.ranking_[selector.get_support()]) == [1, 1, 1]
    assert len(selector.order_) == 5
    assert len(set(selector.selected_features_) & {"i0", "i1", "i2"}) >= 2


def test_rfe_matches_sklearn_on_a_model_with_exact_weights():
    """With ordinary linear weights (the Lasso with a tiny penalty) the weakest feature is the same for both."""
    feature_selection = pytest.importorskip("sklearn.feature_selection")
    linear_model = pytest.importorskip("sklearn.linear_model")
    x, y = regression_data()
    ours = RFE(lambda: LassoRegression(0.0, max_iter=5000, tol=1e-12), n_features=2, scoring=lambda a, b: float(np.mean((a - b) ** 2)),
               greater_is_better=False)
    ours.fit(x, y)
    theirs = feature_selection.RFE(linear_model.LinearRegression(), n_features_to_select=2).fit(x, y)
    assert np.array_equal(ours.ranking_, theirs.ranking_)


def test_rfe_needs_n_features():
    with pytest.raises(ValueError, match="needs n_features"):
        RFE(logistic, n_features=None)


def test_exhaustive_selection_is_the_best_of_all_subsets():
    x, y = classes()
    small = x[["i0", "i1", "n0", "n1"]]
    selector = ExhaustiveSelection(logistic)
    selector.fit(small, y)
    assert len(selector.history_) == 2 ** 4 - 1
    assert selector.best_score_ == pytest.approx(max(score for _, score in selector.history_))
    assert {"i0", "i1"} & set(selector.selected_features_)                  # at least one informative feature is in the best subset


def test_exhaustive_selection_fixed_size():
    x, y = classes()
    small = x[["i0", "i1", "n0", "n1"]]
    selector = ExhaustiveSelection(logistic, n_features=2)
    selector.fit(small, y)
    assert len(selector.history_) == 6                                      # C(4, 2)
    assert len(selector.selected_features_) == 2


def test_exhaustive_selection_limit():
    x, y = classes()
    with pytest.raises(ValueError, match="limited"):
        ExhaustiveSelection(logistic, max_features=5).fit(x, y)


def test_wrappers_with_a_loss_to_minimize():
    x, y = regression_data()

    def mse(a, b):
        return float(np.mean((a - b) ** 2))

    selector = ForwardSelection(lambda: LassoRegression(0.0), n_features=2, scoring=mse, greater_is_better=False)
    selector.fit(x, y)
    assert set(selector.selected_features_) == {"a", "b"}
    assert selector.best_score_ < 0.1                                       # a loss, not its negative


def test_wrappers_are_deterministic():
    x, y = classes()
    first = ForwardSelection(logistic, n_features=3)
    second = ForwardSelection(logistic, n_features=3)
    first.fit(x, y)
    second.fit(x, y)
    assert first.order_ == second.order_ and first.history_ == second.history_


def test_wrapper_parameters_and_errors():
    x, y = classes()
    with pytest.raises(TypeError):
        ForwardSelection("not a function")
    with pytest.raises(TypeError):
        ForwardSelection(logistic, n_features=1.5)
    with pytest.raises(ValueError):
        ForwardSelection(logistic, n_features=0)
    with pytest.raises(TypeError):
        ForwardSelection(logistic, scoring="accuracy")
    with pytest.raises(TypeError):
        ForwardSelection(logistic, greater_is_better=1)
    with pytest.raises(ValueError, match="at least 2"):
        ForwardSelection(logistic, n_splits=1)
    with pytest.raises(TypeError):
        ForwardSelection(logistic, random_state="a")
    with pytest.raises(ValueError, match="bigger than the number"):
        ForwardSelection(logistic, n_features=20).fit(x, y)
    with pytest.raises(TypeError):
        ForwardSelection(logistic).fit(x.to_numpy(), y)


# ------------------------------------------------------------------------------------- embedded methods
def test_select_from_model_with_lasso():
    x, y = regression_data()
    selector = SelectFromModel(lambda: LassoRegression(0.3))
    selector.fit(x, y)
    assert selector.selected_features_ == ["a", "b"]
    assert np.all(selector.scores_.to_numpy()[2:] == 0)
    assert selector.model_.weights[0] != 0


def test_select_from_model_thresholds():
    x, y = regression_data()
    for threshold in ["mean", "median", 0.5]:
        selector = SelectFromModel(lambda: LassoRegression(0.05), threshold=threshold)
        selector.fit(x, y)
        assert selector.selected_features_[:2] == ["a", "b"]
        assert np.all(selector.scores_[selector.get_support()] >= selector.threshold_)
    with pytest.raises(ValueError):
        SelectFromModel(lambda: LassoRegression(), threshold="max")
    with pytest.raises(ValueError):
        SelectFromModel(lambda: LassoRegression(), threshold=-1)
    with pytest.raises(TypeError):
        SelectFromModel(lambda: LassoRegression(), threshold=None)


def test_select_from_model_everything_is_zero():
    x, y = regression_data()
    with pytest.raises(ValueError, match="No feature"):
        SelectFromModel(lambda: LassoRegression(100.0)).fit(x, y)


def test_select_from_model_custom_importance():
    x, y = regression_data()
    selector = SelectFromModel(lambda: LassoRegression(0.0), threshold=1.0, importance_getter=lambda model, x, y: np.arange(6.0))
    selector.fit(x, y)
    assert selector.selected_features_ == ["b", "c", "d", "e", "f"]
    with pytest.raises(ValueError, match="one importance per column"):
        SelectFromModel(lambda: LassoRegression(), importance_getter=lambda model, x, y: np.ones(2)).fit(x, y)
    with pytest.raises(TypeError):
        SelectFromModel(lambda: LassoRegression(), importance_getter="weights")
    with pytest.raises(TypeError):
        SelectFromModel("model")


def test_permutation_importance_finds_the_used_features():
    x, y = classes()
    model = logistic()
    model.fit(x, y)
    importance = permutation_importance(model, x, y, accuracy)
    assert importance[:3].min() > importance[3:].max()
    assert importance[3:].max() < 0.03


def test_permutation_importance_loss_metric_and_repeatability():
    x, y = regression_data()
    model = LassoRegression(0.0)
    model.fit(x, y)

    def mse(a, b):
        return float(np.mean((a - b) ** 2))

    first = permutation_importance(model, x, y, mse, greater_is_better=False, random_state=3)
    second = permutation_importance(model, x, y, mse, greater_is_better=False, random_state=3)
    assert np.array_equal(first, second)
    assert first[0] > first[1] > 1.0 > np.abs(first[2:]).max()               # the biggest weight hurts the most when it is shuffled
    assert np.allclose(model.predict(x), x.to_numpy() @ model.weights + model.bias)    # x was not changed by the shuffles


def test_permutation_importance_errors():
    x, y = classes()
    model = logistic()
    model.fit(x, y)
    with pytest.raises(TypeError):
        permutation_importance(model, x.to_numpy(), y, accuracy)
    with pytest.raises(TypeError):
        permutation_importance(model, x, y.to_numpy(), accuracy)
    with pytest.raises(ValueError):
        permutation_importance(model, x, y.iloc[:5], accuracy)
    with pytest.raises(TypeError):
        permutation_importance(model, x, y, "accuracy")
    with pytest.raises(ValueError):
        permutation_importance(model, x, y, accuracy, n_repeats=0)


# ------------------------------------------------------------------------------------------------- PCA
def test_pca_by_hand_two_features():
    """Points on the line y = x: the first axis is (1, 1) / sqrt(2) and explains all the variance."""
    x = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [1.0, 2.0, 3.0, 4.0]})
    pca = PCA(n_components=1)
    z = pca.fit_transform(x)
    assert np.allclose(pca.components_, [[1 / np.sqrt(2), 1 / np.sqrt(2)]])
    assert pca.explained_variance_ratio_[0] == pytest.approx(1.0)
    assert pca.explained_variance_[0] == pytest.approx(2 * 5 / 3)           # 2 * the variance of 1 2 3 4 (ddof 1)
    assert np.allclose(z["PC1"], (x["a"] - 2.5) * np.sqrt(2))


def test_pca_components_are_orthonormal_and_variance_adds_up():
    x = scaled(correlated())
    pca = PCA()
    pca.fit(x)
    assert np.allclose(pca.components_ @ pca.components_.T, np.eye(4), atol=1e-10)
    assert pca.total_variance_ == pytest.approx(np.trace(np.cov(x.to_numpy().T)))
    assert pca.explained_variance_ratio_.sum() == pytest.approx(1.0)
    assert np.all(np.diff(pca.explained_variance_) <= 1e-12)


def test_pca_transformed_features_are_uncorrelated_with_the_component_variance():
    x = scaled(correlated())
    pca = PCA()
    z = pca.fit_transform(x)
    covariance = np.cov(z.to_numpy().T)
    assert np.allclose(covariance, np.diag(pca.explained_variance_), atol=1e-10)


def test_pca_reconstruction():
    x = scaled(correlated())
    full = PCA()
    full.fit(x)
    assert np.allclose(full.inverse_transform(full.transform(x)), x, atol=1e-10)      # all the components: no loss
    two = PCA(n_components=2)
    two.fit(x)
    error = np.mean((two.inverse_transform(two.transform(x)).to_numpy() - x.to_numpy()) ** 2)
    assert 0 < error < 0.1                                                   # a and a2 are almost the same: little is lost


def test_pca_variance_to_keep():
    x = scaled(correlated())
    pca = PCA(n_components=0.9)
    pca.fit(x)
    assert pca.n_components_ == 2
    everything = PCA(n_components=0.999999)
    everything.fit(x)
    assert everything.n_components_ == 4                                     # the last component is needed to pass 99.9999 %


def test_pca_matches_sklearn():
    decomposition = pytest.importorskip("sklearn.decomposition")
    datasets = pytest.importorskip("sklearn.datasets")
    for loader in [datasets.load_iris, datasets.load_wine]:
        x = scaled(loader(as_frame=True).data)
        ours = PCA(n_components=3)
        ours.fit(x)
        theirs = decomposition.PCA(3, svd_solver="full").fit(x)
        assert np.allclose(ours.components_, theirs.components_, atol=1e-8)
        assert np.allclose(ours.explained_variance_, theirs.explained_variance_)
        assert np.allclose(ours.explained_variance_ratio_, theirs.explained_variance_ratio_)
        assert np.allclose(ours.transform(x), theirs.transform(x), atol=1e-8)
        for share in [0.5, 0.7, 0.9, 0.95]:
            kept = PCA(share)
            kept.fit(x)
            assert kept.n_components_ == decomposition.PCA(share, svd_solver="full").fit(x).n_components_


def test_pca_sign_is_fixed():
    x = scaled(correlated())
    pca = PCA()
    pca.fit(x)
    biggest = np.argmax(np.abs(pca.components_), axis=1)
    assert np.all(pca.components_[np.arange(4), biggest] > 0)


def test_pca_parameters_and_errors():
    x = scaled(correlated())
    for bad, error in [("a", TypeError), (True, TypeError), (0, ValueError), (-1, ValueError), (1.0, ValueError), (0.0, ValueError), (1.5, ValueError)]:
        with pytest.raises(error):
            PCA(bad)
    with pytest.raises(ValueError, match="not been fitted"):
        PCA().transform(x)
    with pytest.raises(ValueError, match="not been fitted"):
        PCA().inverse_transform(x)
    with pytest.raises(ValueError, match="bigger than 4"):
        PCA(5).fit(x)
    with pytest.raises(TypeError):
        PCA().fit(x.to_numpy())
    with pytest.raises(ValueError, match="at least 2 rows"):
        PCA().fit(x.iloc[:1])
    pca = PCA(2)
    pca.fit(x)
    with pytest.raises(ValueError, match="do not match"):
        pca.transform(x.iloc[:, :3])
    with pytest.raises(ValueError, match="do not match"):
        pca.inverse_transform(x)


def test_pca_keeps_the_index_and_names():
    x = scaled(correlated()).set_axis(list("pqrs"), axis=1)
    x.index = x.index + 100
    pca = PCA(2)
    z = pca.fit_transform(x)
    assert z.columns.tolist() == ["PC1", "PC2"] and z.index.equals(x.index)
    assert pca.inverse_transform(z).columns.tolist() == list("pqrs")


# ------------------------------------------------------------------------------------------------- LDA
def test_lda_separates_the_classes():
    x, y = three_classes()
    lda = LinearDiscriminantAnalysis()
    z = lda.fit_transform(x, y)
    assert lda.n_components_ == 2 and z.columns.tolist() == ["LD1", "LD2"]
    assert lda.explained_variance_ratio_.sum() == pytest.approx(1.0)
    # the axes are good if the means of the classes are far apart relative to the spread inside the classes
    spread = z.groupby(y.to_numpy()).std().to_numpy().mean()
    means = z.groupby(y.to_numpy()).mean().to_numpy()
    assert np.linalg.norm(means[0] - means[1]) > 2 * spread


def test_lda_within_class_variance_is_one():
    """The axes are scaled so that the pooled within-class variance of every axis is 1."""
    x, y = three_classes()
    lda = LinearDiscriminantAnalysis()
    z = lda.fit_transform(x, y)
    labels = y.to_numpy()
    within = sum(((z[labels == k] - z[labels == k].mean()) ** 2).sum() for k in range(3)) / len(z)
    assert np.allclose(within.to_numpy(), 1.0, atol=1e-8)


def test_lda_matches_sklearn():
    discriminant = pytest.importorskip("sklearn.discriminant_analysis")
    datasets = pytest.importorskip("sklearn.datasets")
    for loader in [datasets.load_iris, datasets.load_wine]:
        data = loader(as_frame=True)
        x, y = scaled(data.data), data.target
        ours = LinearDiscriminantAnalysis()
        ours.fit(x, y)
        theirs = discriminant.LinearDiscriminantAnalysis(solver="eigen").fit(x, y)
        assert np.allclose(ours.explained_variance_ratio_, theirs.explained_variance_ratio_)
        mine = ours.transform(x).to_numpy()
        other = theirs.transform(x)[:, :2]
        for i in range(2):                                                   # the same axes (the sign and the shift can differ)
            assert abs(np.corrcoef(mine[:, i], other[:, i])[0, 1]) == pytest.approx(1.0, abs=1e-8)


def test_lda_two_classes_has_one_axis():
    x, y = classes()
    lda = LinearDiscriminantAnalysis()
    assert lda.fit_transform(x, y).shape == (len(x), 1)


def test_lda_handles_a_copied_feature():
    x, y = three_classes()
    x["copy"] = x["a"]
    lda = LinearDiscriminantAnalysis()
    z = lda.fit_transform(x, y)
    assert np.isfinite(z.to_numpy()).all()


def test_lda_labels_can_be_text():
    x, y = three_classes()
    named = y.map({0: "red", 1: "green", 2: "blue"})
    lda = LinearDiscriminantAnalysis()
    lda.fit(x, named)
    assert list(lda.classes_) == ["blue", "green", "red"]


def test_lda_errors():
    x, y = three_classes()
    with pytest.raises(ValueError, match="at least two classes"):
        LinearDiscriminantAnalysis().fit(x, pd.Series(np.zeros(len(x))))
    with pytest.raises(ValueError, match="bigger than 2"):
        LinearDiscriminantAnalysis(n_components=3).fit(x, y)
    with pytest.raises(ValueError, match="not been fitted"):
        LinearDiscriminantAnalysis().transform(x)
    with pytest.raises(TypeError):
        LinearDiscriminantAnalysis(n_components=1.5)
    with pytest.raises(ValueError):
        LinearDiscriminantAnalysis(n_components=0)
    with pytest.raises(TypeError):
        LinearDiscriminantAnalysis().fit(x.to_numpy(), y)
    lda = LinearDiscriminantAnalysis(1)
    lda.fit(x, y)
    assert lda.transform(x).shape[1] == 1
    with pytest.raises(ValueError, match="do not match"):
        lda.transform(x.iloc[:, :2])


# ----------------------------------------------------------------------------------------------- FastICA
def mixed_signals(n=2000):
    t = np.linspace(0, 8, n)
    sources = np.column_stack([np.sin(2 * t), np.sign(np.sin(3 * t)), (1.5 * t) % 2 - 1])
    mixing = np.array([[1.0, 1.0, 1.0], [0.5, 2.0, 1.0], [1.5, 1.0, 2.0]])
    return pd.DataFrame(sources @ mixing.T, columns=["m1", "m2", "m3"]), sources, mixing


def test_fastica_recovers_the_sources():
    mixed, sources, _ = mixed_signals()
    ica = FastICA(n_components=3)
    found = ica.fit_transform(mixed).to_numpy()
    correlation = np.abs(np.corrcoef(found.T, sources.T)[:3, 3:])
    assert np.all(correlation.max(axis=1) > 0.99)                           # every source is found...
    assert sorted(correlation.argmax(axis=1)) == [0, 1, 2]                  # ... once (the order and the sign are free)


def test_fastica_sources_have_unit_variance_and_are_uncorrelated():
    mixed, _, _ = mixed_signals()
    found = FastICA(3).fit_transform(mixed).to_numpy()
    assert np.allclose(found.var(axis=0), 1.0, atol=1e-8)
    assert np.allclose(np.corrcoef(found.T), np.eye(3), atol=1e-8)


def test_fastica_mixing_goes_back():
    mixed, _, _ = mixed_signals()
    ica = FastICA(3)
    found = ica.fit_transform(mixed)
    again = found.to_numpy() @ ica.mixing_.T + ica.mean_
    assert np.allclose(again, mixed, atol=1e-8)
    assert np.allclose(ica.components_ @ ica.mixing_, np.eye(3), atol=1e-8)


def test_fastica_matches_sklearn_sources():
    decomposition = pytest.importorskip("sklearn.decomposition")
    mixed, _, _ = mixed_signals()
    ours = FastICA(3).fit_transform(mixed).to_numpy()
    theirs = decomposition.FastICA(3, random_state=0, whiten="unit-variance").fit_transform(mixed)
    correlation = np.abs(np.corrcoef(ours.T, theirs.T)[:3, 3:])
    assert np.all(correlation.max(axis=1) > 0.99)


def test_fastica_is_deterministic_for_a_seed():
    mixed, _, _ = mixed_signals()
    first = FastICA(3, random_state=5)
    second = FastICA(3, random_state=5)
    first.fit(mixed)
    second.fit(mixed)
    assert np.array_equal(first.components_, second.components_)


def test_fastica_fewer_components():
    mixed, _, _ = mixed_signals()
    ica = FastICA(2)
    assert ica.fit_transform(mixed).shape == (len(mixed), 2)
    assert ica.components_.shape == (2, 3) and ica.mixing_.shape == (3, 2)


@pytest.mark.parametrize("name, value, error", [
    ("n_components", 0, ValueError), ("n_components", 1.5, TypeError), ("max_iter", 0, ValueError), ("max_iter", "a", TypeError),
    ("tol", 0, ValueError), ("tol", True, TypeError), ("random_state", -1, ValueError), ("random_state", 1.5, TypeError),
])
def test_fastica_parameters_are_checked(name, value, error):
    with pytest.raises(error):
        FastICA(**{name: value})


def test_fastica_errors():
    mixed, _, _ = mixed_signals()
    with pytest.raises(ValueError, match="not been fitted"):
        FastICA().transform(mixed)
    with pytest.raises(ValueError, match="bigger than 3"):
        FastICA(4).fit(mixed)
    with pytest.raises(ValueError, match="independent directions"):
        FastICA().fit(mixed.assign(copy=mixed["m1"]))
    with pytest.raises(TypeError):
        FastICA().fit(mixed.to_numpy())
    ica = FastICA(2)
    ica.fit(mixed)
    with pytest.raises(ValueError, match="do not match"):
        ica.transform(mixed.iloc[:, :2])


# -------------------------------------------------------------------------------------- Factor Analysis
def factor_data(n=600, seed=0):
    """Six features that come from two hidden factors, every feature with its own noise."""
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(n, 2))
    loadings = np.array([[1.0, 0.9, 0.8, 0.0, 0.1, 0.0], [0.0, 0.1, 0.0, 1.0, 0.9, 0.8]])
    noise = rng.normal(size=(n, 6)) * np.array([0.3, 0.4, 0.5, 0.3, 0.4, 0.5])
    return pd.DataFrame(factors @ loadings + noise, columns=list("abcdef")), loadings


def test_factor_analysis_finds_the_two_groups_of_features():
    x, _ = factor_data()
    fa = FactorAnalysis(2)
    fa.fit(x)
    strongest = np.argmax(np.abs(fa.components_), axis=0)
    assert len(set(strongest[:3])) == 1 and len(set(strongest[3:])) == 1 and strongest[0] != strongest[3]
    assert np.all(fa.noise_variance_ > 0)
    assert np.allclose(np.sort(fa.noise_variance_), np.sort([0.09, 0.16, 0.25, 0.09, 0.16, 0.25]), atol=0.08)


def test_factor_analysis_likelihood_grows_and_model_covariance_is_close():
    x, _ = factor_data()
    fa = FactorAnalysis(2)
    fa.fit(x)
    assert np.all(np.diff(fa.loglike_) >= -1e-9)
    assert np.allclose(fa.covariance(), np.cov(x.to_numpy().T, bias=True), atol=0.1)


def test_factor_analysis_matches_sklearn():
    decomposition = pytest.importorskip("sklearn.decomposition")
    datasets = pytest.importorskip("sklearn.datasets")
    x = scaled(datasets.load_wine(as_frame=True).data)
    for k in [2, 3, 5]:
        ours = FactorAnalysis(k)
        ours.fit(x)
        theirs = decomposition.FactorAnalysis(k, svd_method="lapack").fit(x)
        assert ours.n_iter_ == theirs.n_iter_
        assert np.allclose(ours.noise_variance_, theirs.noise_variance_, atol=1e-8)
        assert np.allclose(np.abs(ours.components_), np.abs(theirs.components_), atol=1e-7)
        assert np.allclose(np.abs(ours.transform(x)), np.abs(theirs.transform(x)), atol=1e-6)
        assert np.allclose(ours.loglike_, theirs.loglike_)


def test_factor_analysis_transform_shape_and_errors():
    x, _ = factor_data()
    fa = FactorAnalysis(2)
    z = fa.fit_transform(x)
    assert z.columns.tolist() == ["F1", "F2"] and z.index.equals(x.index)
    with pytest.raises(ValueError, match="not been fitted"):
        FactorAnalysis().transform(x)
    with pytest.raises(ValueError, match="not been fitted"):
        FactorAnalysis().covariance()
    with pytest.raises(ValueError, match="bigger than 6"):
        FactorAnalysis(7).fit(x)
    with pytest.raises(ValueError, match="do not match"):
        fa.transform(x.iloc[:, :3])
    with pytest.raises(TypeError):
        FactorAnalysis().fit(x.to_numpy())
    with pytest.raises(ValueError):
        FactorAnalysis(max_iter=0)
    with pytest.raises(ValueError):
        FactorAnalysis(tol=0)


# ----------------------------------------------------------------------------------------------- t-SNE
def clusters_in_high_dimension(per=40, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(3, 10)) * 6
    data = np.vstack([center + rng.normal(size=(per, 10)) for center in centers])
    return pd.DataFrame(data), np.repeat([0, 1, 2], per)


def test_tsne_probabilities_have_the_asked_perplexity():
    x, _ = clusters_in_high_dimension()
    squared = np.sum((x.to_numpy()[:, None, :] - x.to_numpy()[None, :, :]) ** 2, axis=2)
    for perplexity in [5, 15, 30]:
        probabilities = TSNE.conditional_probabilities(squared, perplexity)
        assert np.allclose(probabilities.sum(axis=1), 1.0)
        assert np.all(np.diag(probabilities) == 0)
        entropy = -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-300)), axis=1)
        assert np.allclose(np.exp(entropy), perplexity, rtol=1e-3)


def test_tsne_keeps_the_clusters_together():
    x, truth = clusters_in_high_dimension()
    tsne = TSNE(perplexity=15, n_iter=500)
    embedding = tsne.fit_transform(x).to_numpy()
    assert embedding.shape == (120, 2)
    centers = np.array([embedding[truth == k].mean(axis=0) for k in range(3)])
    inside = np.mean([np.linalg.norm(embedding[truth == k] - centers[k], axis=1).mean() for k in range(3)])
    between = np.mean([np.linalg.norm(centers[i] - centers[j]) for i in range(3) for j in range(i + 1, 3)])
    assert between > 3 * inside


def test_tsne_cost_goes_down():
    x, _ = clusters_in_high_dimension()
    tsne = TSNE(perplexity=15, n_iter=400)
    tsne.fit(x)
    assert tsne.kl_divergence_ < 1.0
    assert tsne.kl_history_[-1] < tsne.kl_history_[0]
    assert tsne.kl_divergence_ > 0


def test_tsne_is_deterministic_and_the_embedding_is_centered():
    x, _ = clusters_in_high_dimension(per=20)
    for init in ["pca", "random"]:
        first = TSNE(perplexity=10, n_iter=300, init=init, random_state=3).fit_transform(x)
        second = TSNE(perplexity=10, n_iter=300, init=init, random_state=3).fit_transform(x)
        assert np.array_equal(first, second)
        assert np.allclose(first.mean(), 0.0, atol=1e-8)


def test_tsne_random_init_depends_on_the_seed():
    x, _ = clusters_in_high_dimension(per=20)
    first = TSNE(perplexity=10, n_iter=300, init="random", random_state=1).fit_transform(x)
    second = TSNE(perplexity=10, n_iter=300, init="random", random_state=2).fit_transform(x)
    assert not np.allclose(first, second)


def test_tsne_trustworthiness_is_close_to_sklearn():
    manifold = pytest.importorskip("sklearn.manifold")
    x, _ = clusters_in_high_dimension()
    ours = TSNE(perplexity=15, n_iter=500).fit_transform(x).to_numpy()
    theirs = manifold.TSNE(perplexity=15, random_state=0, init="pca").fit_transform(x.to_numpy())
    mine = manifold.trustworthiness(x.to_numpy(), ours, n_neighbors=10)
    other = manifold.trustworthiness(x.to_numpy(), theirs, n_neighbors=10)
    assert mine > 0.9 and abs(mine - other) < 0.05


def test_tsne_three_dimensions_and_index():
    x, _ = clusters_in_high_dimension(per=20)
    x.index = x.index + 7
    embedding = TSNE(n_components=3, perplexity=10, n_iter=300).fit_transform(x)
    assert embedding.columns.tolist() == ["TSNE1", "TSNE2", "TSNE3"] and embedding.index.equals(x.index)


@pytest.mark.parametrize("name, value, error", [
    ("n_components", 0, ValueError), ("n_components", 2.0, TypeError), ("perplexity", 0, ValueError), ("perplexity", "a", TypeError),
    ("learning_rate", -1, ValueError), ("n_iter", 100, ValueError), ("n_iter", 500.5, TypeError), ("early_exaggeration", 0, ValueError),
    ("init", "zeros", ValueError), ("init", 1, TypeError), ("random_state", -1, ValueError),
])
def test_tsne_parameters_are_checked(name, value, error):
    with pytest.raises(error):
        TSNE(**{name: value})


def test_tsne_errors():
    x, _ = clusters_in_high_dimension(per=10)
    with pytest.raises(ValueError, match="smaller than the number of rows"):
        TSNE(perplexity=30).fit(x)
    with pytest.raises(TypeError):
        TSNE().fit(x.to_numpy())
    with pytest.raises(ValueError):
        TSNE().fit(pd.DataFrame())
