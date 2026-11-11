"""Tests of the decision tree approaches.  Run from the project root:  python -m pytest tests -q
(build the C library first:  sh src/ml_from_scratch/c_backend/build.sh)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_from_scratch.supervised.classification import decision_tree as dt  # noqa: E402

try:
    dt._load_library()
    LIBRARY_OK = True
except FileNotFoundError:
    LIBRARY_OK = False

needs_library = pytest.mark.skipif(not LIBRARY_OK, reason="C library not built (run c_backend/build.sh)")


def make_data(n=300, seed=0):
    """Categorical data in the style of the 'car' dataset: all cells are strings, 3 classes, some label noise."""
    rng = np.random.default_rng(seed)
    card = [3, 4, 2, 5, 3, 4, 2]
    codes = np.column_stack([rng.integers(0, k, n) for k in card])
    score = codes[:, 0] + codes[:, 3] + (codes[:, 5] == 1) * 2 + rng.integers(0, 2, n)
    label = np.digitize(score, [3, 6])
    noisy = rng.random(n) < 0.08
    label = np.where(noisy, rng.integers(0, 3, n), label)
    x = pd.DataFrame({f"f{j}": np.array([f"f{j}_{v}" for v in range(k)])[codes[:, j]] for j, k in enumerate(card)})
    return x, pd.Series(np.array(["low", "mid", "high"])[label])


def fit(approach, x, y, **kwargs):
    model = dt.DecisionTreeClassifier(max_depth=8, approach=approach, **kwargs)
    model.fit(x, y)
    return model


@needs_library
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_all_approaches_build_the_same_tree(seed):
    x, y = make_data(seed=seed)
    python_tree = fit("python", x, y).tree_
    assert fit("c", x, y).tree_ == python_tree
    assert fit("c_fast", x, y).tree_ == python_tree


@needs_library
def test_threads_do_not_change_the_tree():
    x, y = make_data(n=600, seed=3)
    reference = fit("c_fast", x, y, n_threads=1).tree_
    for threads in (2, 4, 8):
        # parallel_threshold=0 forces the parallel loop even for the smallest nodes
        assert fit("c_fast", x, y, n_threads=threads, parallel_threshold=0).tree_ == reference


@needs_library
def test_predictions_are_the_same_for_every_approach():
    x, y = make_data(seed=4)
    x_test, _ = make_data(n=120, seed=5)
    expected = fit("python", x, y).predict(x_test)
    assert np.array_equal(fit("c_fast", x, y, n_threads=4, parallel_threshold=0).predict(x_test), expected)


@needs_library
def test_unseen_category_gets_the_default_class():
    x, y = make_data(seed=6)
    model = fit("c_fast", x, y)
    sample = x.iloc[:1].copy()
    first_feature = model.tree_["feature"]
    sample[first_feature] = "never_seen"
    assert model.predict(sample)[0] == model.default_class_


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        dt.DecisionTreeClassifier(approach="python", n_threads=0)
    with pytest.raises(TypeError):
        dt.DecisionTreeClassifier(approach="python", n_threads=2.5)
    with pytest.raises(ValueError):
        dt.DecisionTreeClassifier(approach="gpu")
