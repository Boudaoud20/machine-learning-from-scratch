"""Tests of the SVM: hinge loss, kernels, SVMClassifier, One-vs-Rest and One-vs-One. Run from the project root:
python -m pytest tests -q   (build the C libraries first:  sh src/ml_from_scratch/c_backend/build.sh)

The numbers of the worked examples of the SVM course notes (part 1 and part 2) are checked here.
The approaches add the numbers in a different order, so the weights are compared with allclose and not with ==.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_from_scratch.c_backend import parallel_loop  # noqa: E402
from ml_from_scratch.kernels.functions import (  # noqa: E402
    gram_matrix, linear_kernel, polynomial_kernel, rbf_kernel, sigmoid_kernel,
)
from ml_from_scratch.losses.classification import hinge  # noqa: E402
from ml_from_scratch.supervised.classification.svm import SVMClassifier  # noqa: E402
from ml_from_scratch.supervised.ensemble.multiclass import OneVsOneClassifier, OneVsRestClassifier  # noqa: E402

try:
    parallel_loop.load_library()
    LIBRARY_OK = True
except FileNotFoundError:
    LIBRARY_OK = False

needs_library = pytest.mark.skipif(not LIBRARY_OK, reason="C library not built (run c_backend/build.sh)")
LOOPS = [("python", 1), ("threads", 3), pytest.param("c", 4, marks=needs_library)]


# ----------------------------------------------------------------------------------------------------- data
def five_points():
    """The points A-E of the course notes (part 2), with the hyperplane w = (1, 1), b = -3."""
    x = pd.DataFrame([[4, 3], [2, 1.5], [1, 1], [0, 1], [2, 1.2]], dtype=float)
    return x, np.array([1.0, 1.0, 1.0, -1.0, -1.0])


def blobs(n=300, seed=0, classes=2, gap=4.0):
    rng = np.random.default_rng(seed)
    angle = 2 * np.pi * np.arange(classes) / classes
    centers = gap * np.column_stack([np.cos(angle), np.sin(angle)])
    label = rng.integers(0, classes, n)
    x = centers[label] + rng.normal(size=(n, 2))
    return pd.DataFrame(x, columns=["a", "b"]), pd.Series(label)


# ----------------------------------------------------------------------------------------------- hinge loss
def test_hinge_of_the_five_points():
    x, y = five_points()
    scores = x.to_numpy() @ np.array([1.0, 1.0]) - 3
    assert np.allclose(np.maximum(0, 1 - y * scores), [0, 0.5, 2, 0, 1.2])    # the slacks of the notes
    assert np.isclose(hinge(y, scores), 3.7 / 5)


def test_hinge_validation():
    with pytest.raises(TypeError):
        hinge([1, -1], np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        hinge(np.array([0, 1]), np.array([1.0, 2.0]))                         # labels must be -1 and +1
    with pytest.raises(ValueError):
        hinge(np.array([1, -1]), np.array([1.0]))
    with pytest.raises(ValueError):
        hinge(np.array([]), np.array([]))


# --------------------------------------------------------------------------------------------------- kernels
def test_kernels_of_the_course_examples():
    x, xp = np.array([[1.0, 2.0]]), np.array([[3.0, 1.0]])
    assert np.isclose(polynomial_kernel(x, xp, degree=2, coef0=0)[0, 0], 25)              # the trick in numbers
    assert np.isclose(polynomial_kernel(x, xp, degree=2, coef0=1)[0, 0], 36)
    assert np.isclose(polynomial_kernel(x, xp, degree=3, coef0=1)[0, 0], 216)
    assert np.isclose(sigmoid_kernel(x, xp, gamma=0.1, coef0=0)[0, 0], np.tanh(0.5))      # about 0.46
    assert np.isclose(rbf_kernel(np.array([[1.0, 2.0]]), np.array([[1.5, 2.5]]), gamma=0.5)[0, 0], np.exp(-0.25))
    assert np.isclose(rbf_kernel(np.array([[1.0, 2.0]]), np.array([[2.0, 0.0]]), gamma=0.5)[0, 0], np.exp(-2.5))


def test_gram_matrices_of_the_course():
    points = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert np.array_equal(gram_matrix(points, linear_kernel), [[1, 0, 1], [0, 1, 1], [1, 1, 2]])
    expected = [[1, np.exp(-1), np.exp(-0.5)], [np.exp(-1), 1, np.exp(-0.5)], [np.exp(-0.5), np.exp(-0.5), 1]]
    gram = gram_matrix(points, lambda a, b: rbf_kernel(a, b, gamma=0.5))
    assert np.allclose(gram, expected)                                                     # 0.368 and 0.607
    assert np.allclose(gram, gram.T) and np.allclose(np.diag(gram), 1)


def test_kernel_validation():
    with pytest.raises(ValueError):
        rbf_kernel(np.ones((2, 2)), np.ones((2, 3)))                                       # different number of features
    with pytest.raises(ValueError):
        rbf_kernel(np.ones((2, 2)), np.ones((2, 2)), gamma=0)
    with pytest.raises(TypeError):
        polynomial_kernel(np.ones((2, 2)), np.ones((2, 2)), degree=2.5)
    with pytest.raises(TypeError):
        gram_matrix(np.ones((2, 2)), kernel="rbf")


# ------------------------------------------------------------------------------------------- SVMClassifier
def test_one_gradient_step_of_the_notes():
    """Part 2, section 3: w = (1, 1), b = -3, lambda = 0.1, eta = 0.5 gives w = (1.05, 1.08), b = -2.9 and J 0.84 -> 0.803."""
    x, y = five_points()
    arr = x.to_numpy()
    for approach in ("python", "numpy"):
        model = SVMClassifier(learning_rate=0.5, lambda_=0.1, approach=approach)
        model.weights, model.bias = np.array([1.0, 1.0]), -3.0
        assert np.isclose(model._objective(arr, y), 0.84)
        model._gradient_descent(arr, y)
        assert np.allclose(model.weights, [1.05, 1.08]) and np.isclose(model.bias, -2.9)
        assert np.isclose(model._objective(arr, y), 0.80264, atol=1e-4)


@pytest.mark.parametrize("batch_size", [None, 1, 32])
def test_numpy_matches_python(batch_size):
    x, y = blobs(n=120)
    reference = SVMClassifier(batch_size=batch_size, epochs=5, approach="python")
    fast = SVMClassifier(batch_size=batch_size, epochs=5, approach="numpy")
    reference.fit(x, y)
    fast.fit(x, y)
    assert np.allclose(fast.weights, reference.weights, rtol=1e-9, atol=1e-12)
    assert np.isclose(fast.bias, reference.bias, rtol=1e-9, atol=1e-12)


def test_batch_stochastic_and_minibatch_reach_the_same_objective():
    x, y = blobs(n=300, seed=1, gap=2.0)                                      # classes overlap a little
    final = {}
    for name, batch_size, rate in (("batch", None, 0.1), ("mini", 32, 0.1), ("sgd", 1, 0.02)):
        model = SVMClassifier(learning_rate=rate, epochs=60, batch_size=batch_size, approach="numpy")
        model.fit(x, y)
        final[name] = model.loss_history_[-1]
        assert model.loss_history_[-1] < model.loss_history_[0]
    assert max(final.values()) - min(final.values()) < 0.05


def test_separates_two_blobs_with_any_labels():
    x, y = blobs()
    labels = pd.Series(np.where(y == 1, "spam", "ham"))
    model = SVMClassifier(epochs=20, approach="numpy")
    model.fit(x, labels)
    assert list(model.classes_) == ["ham", "spam"]                            # the smaller label is the negative class
    assert (model.predict(x) == labels.to_numpy()).mean() > 0.97
    assert model.predict(x.iloc[0].to_numpy()) == labels.iloc[0]              # one sample


def test_predict_score_is_the_sign_of_the_class():
    x, y = blobs()
    model = SVMClassifier(epochs=10, approach="numpy")
    model.fit(x, y)
    scores = model.predict(x, return_score=True)
    assert np.array_equal(model.predict(x), model.classes_[(scores >= 0).astype(int)])
    assert np.allclose(scores, x.to_numpy() @ model.weights + model.bias)


def test_same_seed_gives_the_same_model():
    x, y = blobs()
    a = SVMClassifier(random_state=3, approach="numpy")
    b = SVMClassifier(random_state=3, approach="numpy")
    a.fit(x, y)
    b.fit(x, y)
    assert np.array_equal(a.weights, b.weights) and a.bias == b.bias


def test_svm_validation():
    x, y = blobs(n=30)
    for bad in (0, -1):
        with pytest.raises(ValueError):
            SVMClassifier(learning_rate=bad)
        with pytest.raises(ValueError):
            SVMClassifier(epochs=bad)
        with pytest.raises(ValueError):
            SVMClassifier(batch_size=bad)
    with pytest.raises(ValueError):
        SVMClassifier(lambda_=-0.1)
    with pytest.raises(TypeError):
        SVMClassifier(epochs=2.5)
    with pytest.raises(TypeError):
        SVMClassifier(batch_size=True)
    with pytest.raises(ValueError):
        SVMClassifier(approach="c")
    with pytest.raises(ValueError):
        SVMClassifier().predict(x)                                            # not fitted
    with pytest.raises(ValueError):
        SVMClassifier().fit(x, pd.Series(np.arange(30) % 3, index=x.index))   # three classes
    with pytest.raises(TypeError):
        SVMClassifier().fit(x.to_numpy(), y)
    model = SVMClassifier(epochs=1)
    model.fit(x, y)
    with pytest.raises(ValueError):
        model.predict(np.ones((3, 5)))


# -------------------------------------------------------------------------------------------- multi-class
def test_number_of_models():
    x, y = blobs(n=400, classes=5)
    ovr = OneVsRestClassifier(lambda: SVMClassifier(epochs=2, approach="numpy"))
    ovo = OneVsOneClassifier(lambda: SVMClassifier(epochs=2, approach="numpy"))
    ovr.fit(x, y)
    ovo.fit(x, y)
    assert len(ovr.estimators_) == 5                                          # K
    assert len(ovo.estimators_) == 10                                         # K (K - 1) / 2


@pytest.mark.parametrize("strategy", [OneVsRestClassifier, OneVsOneClassifier])
def test_multiclass_accuracy(strategy):
    x, y = blobs(n=450, classes=3, gap=5.0)
    model = strategy(lambda: SVMClassifier(epochs=20, approach="numpy"))
    model.fit(x, y)
    assert (model.predict(x) == y.to_numpy()).mean() > 0.95
    assert model.predict(x, return_score=True).shape == (450, 3)


def test_ovo_trains_each_model_on_its_two_classes_only():
    x, y = blobs(n=300, classes=3)
    model = OneVsOneClassifier(lambda: SVMClassifier(epochs=1, approach="numpy"))
    model.fit(x, y)
    for (first, second), estimator in zip(model.problems_, model.estimators_):
        assert list(estimator.classes_) == [0, 1]
    assert model.problems_ == [(0, 1), (0, 2), (1, 2)]


def test_ovo_vote_of_the_notes_and_the_tie_break():
    """Part 2, section 5: A-vs-B votes A, A-vs-C votes C, B-vs-C votes C, so C wins with 2 votes."""
    model = OneVsOneClassifier(lambda: SVMClassifier())
    model.classes_ = np.array(["A", "B", "C"])
    model.problems_ = [("A", "B"), ("A", "C"), ("B", "C")]
    votes, sums = model._class_table(np.array([[-0.5], [0.9], [0.2]]))       # negative = the first class of the pair
    assert votes[0].tolist() == [1, 0, 2]
    # a tie: every class has one vote, the biggest sum of decision values wins
    votes, sums = model._class_table(np.array([[-0.5], [0.9], [-0.1]]))
    assert votes[0].tolist() == [1, 1, 1] and np.argmax(sums[0]) == 2


def test_ovr_takes_the_highest_score():
    """Part 2, section 5: the scores -0.4, -1.2 and +0.7 give the class C."""
    model = OneVsRestClassifier(lambda: SVMClassifier())
    table, tie = model._class_table(np.array([[-0.4], [-1.2], [0.7]]))
    assert table[0].tolist() == [-0.4, -1.2, 0.7] and np.argmax(table[0]) == 2


@pytest.mark.parametrize("strategy", [OneVsRestClassifier, OneVsOneClassifier])
@pytest.mark.parametrize("approach,threads", LOOPS)
def test_every_loop_gives_the_same_predictions(strategy, approach, threads):
    x, y = blobs(n=240, classes=4, gap=3.0)
    reference = strategy(lambda: SVMClassifier(epochs=5, approach="numpy"))
    parallel = strategy(lambda: SVMClassifier(epochs=5, approach="numpy"), approach=approach, n_threads=threads)
    reference.fit(x, y)
    parallel.fit(x, y)
    assert np.array_equal(parallel.predict(x), reference.predict(x))


def test_multiclass_validation():
    x, y = blobs(n=30)
    with pytest.raises(TypeError):
        OneVsRestClassifier("not a function")
    with pytest.raises(ValueError):
        OneVsOneClassifier(lambda: SVMClassifier(), approach="gpu")
    with pytest.raises(ValueError):
        OneVsOneClassifier(lambda: SVMClassifier()).predict(x)                # not fitted
    with pytest.raises(ValueError):
        OneVsRestClassifier(lambda: SVMClassifier()).fit(x, pd.Series(0, index=x.index))   # one class only
    with pytest.raises(TypeError):
        OneVsRestClassifier(lambda: SVMClassifier()).fit(x, y.to_numpy())
