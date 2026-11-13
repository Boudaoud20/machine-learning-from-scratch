"""Tests of LinearRegression and LogisticRegression approaches.  Run from the project root:  python -m pytest tests -q
(build the C library first:  bash src/ml_from_scratch/c_backend/build.sh)

Why 'allclose' and not '==': the three approaches add numbers in a different order (row loop, matrix product, per-thread
partial sums). Floating-point addition is not associative, so the weights agree to ~1e-12, not bit for bit.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_from_scratch.c_backend import gradient_descent  # noqa: E402
from ml_from_scratch.supervised.classification.logistic_regression import LogisticRegression  # noqa: E402
from ml_from_scratch.supervised.regression.linear_regression import LinearRegression  # noqa: E402

try:
    gradient_descent.load_library()
    LIBRARY_OK = True
except FileNotFoundError:
    LIBRARY_OK = False

needs_library = pytest.mark.skipif(not LIBRARY_OK, reason="C library not built (run c_backend/build.sh)")
MODELS = [LinearRegression, LogisticRegression]


def make_data(model_class, n=400, d=7, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    z = x @ rng.normal(size=d)
    y = z + 0.3 * rng.normal(size=n) if model_class is LinearRegression else (z + 0.3 * rng.normal(size=n) > 0).astype(int)
    return pd.DataFrame(x, columns=[f"x{i}" for i in range(d)]), pd.Series(y)


def fit(model_class, x, y, **kwargs):
    model = model_class(iteration_count=60, random_state=7, **kwargs)
    model.fit(x, y)
    return model


@pytest.mark.parametrize("model_class", MODELS)
def test_numpy_matches_python(model_class):
    x, y = make_data(model_class)
    reference = fit(model_class, x, y, approach="python")
    fast = fit(model_class, x, y, approach="numpy")
    assert np.allclose(fast.weights, reference.weights, rtol=1e-9, atol=1e-12)
    assert np.isclose(fast.bias, reference.bias, rtol=1e-9, atol=1e-12)


@needs_library
@pytest.mark.parametrize("model_class", MODELS)
@pytest.mark.parametrize("threads", [1, 2, 3, 4, 8])
def test_c_matches_numpy_for_any_thread_count(model_class, threads):
    x, y = make_data(model_class)
    reference = fit(model_class, x, y, approach="numpy")
    parallel = fit(model_class, x, y, approach="c", n_threads=threads)
    assert np.allclose(parallel.weights, reference.weights, rtol=1e-9, atol=1e-12)
    assert np.isclose(parallel.bias, reference.bias, rtol=1e-9, atol=1e-12)


@needs_library
@pytest.mark.parametrize("model_class", MODELS)
def test_same_thread_count_gives_bit_identical_results(model_class):
    x, y = make_data(model_class, n=1000)
    a = fit(model_class, x, y, approach="c", n_threads=4)
    b = fit(model_class, x, y, approach="c", n_threads=4)
    assert np.array_equal(a.weights, b.weights) and a.bias == b.bias       # static blocks + fixed summation order


@needs_library
def test_logistic_predictions_are_the_same_for_every_approach():
    x, y = make_data(LogisticRegression, n=500, seed=2)
    x_test, _ = make_data(LogisticRegression, n=200, seed=3)
    expected = fit(LogisticRegression, x, y, approach="python").predict(x_test.to_numpy())
    for approach, threads in (("numpy", 1), ("c", 1), ("c", 4)):
        model = fit(LogisticRegression, x, y, approach=approach, n_threads=threads)
        assert np.array_equal(model.predict(x_test.to_numpy()), expected)


@needs_library
def test_more_threads_than_samples_is_safe():
    x, y = make_data(LinearRegression, n=3, d=2)
    reference = fit(LinearRegression, x, y, approach="numpy")
    parallel = fit(LinearRegression, x, y, approach="c", n_threads=16)
    assert np.allclose(parallel.weights, reference.weights, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("model_class", MODELS)
def test_random_state_makes_runs_reproducible(model_class):
    x, y = make_data(model_class)
    assert np.array_equal(fit(model_class, x, y, approach="numpy").weights, fit(model_class, x, y, approach="numpy").weights)


@pytest.mark.parametrize("model_class", MODELS)
def test_invalid_parameters_are_rejected(model_class):
    with pytest.raises(ValueError):
        model_class(approach="gpu")
    with pytest.raises(ValueError):
        model_class(n_threads=0)
    with pytest.raises(TypeError):
        model_class(n_threads=2.5)
    with pytest.raises(TypeError):
        model_class(random_state="seed")
