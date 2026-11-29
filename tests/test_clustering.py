"""Tests of the clustering: distances, evaluation metrics, KMeans, agglomerative, divisive, DBSCAN and OPTICS.
Run from the project root:  python -m pytest tests -q

The numbers of the worked example of the course (chapter 5) are checked here. The tests that compare with scikit-learn
or scipy are skipped when these packages are not installed. All the algorithms are deterministic for a seed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_from_scratch.distances.functions import (  # noqa: E402
    chebyshev_distance, cosine_distance, cosine_similarity, euclidean_distance, manhattan_distance, minkowski_distance,
    pairwise_distances,
)
from ml_from_scratch.evaluation.external import (  # noqa: E402
    adjusted_rand_index, entropy, mutual_information, normalized_mutual_information, rand_index,
)
from ml_from_scratch.evaluation.internal import (  # noqa: E402
    calinski_harabasz_index, davies_bouldin_index, inertia, silhouette_samples, silhouette_score,
)
from ml_from_scratch.unsupervised.clustering.agglomerative import AgglomerativeClustering  # noqa: E402
from ml_from_scratch.unsupervised.clustering.dbscan import DBSCAN, k_distances  # noqa: E402
from ml_from_scratch.unsupervised.clustering.divisive import DivisiveClustering  # noqa: E402
from ml_from_scratch.unsupervised.clustering.kmeans import KMeans  # noqa: E402
from ml_from_scratch.unsupervised.clustering.optics import OPTICS  # noqa: E402


# ----------------------------------------------------------------------------------------------------- data
def blobs(n=240, k=3, seed=0, gap=8.0, std=1.0):
    """k round clusters far from each other, with the true class of every row."""
    rng = np.random.default_rng(seed)
    angle = 2 * np.pi * np.arange(k) / k
    centers = gap * np.column_stack([np.cos(angle), np.sin(angle)])
    truth = rng.integers(0, k, n)
    return pd.DataFrame(centers[truth] + std * rng.normal(size=(n, 2)), columns=["a", "b"]), truth


def moons(n=200, seed=0, noise=0.05):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, np.pi, n // 2)
    upper = np.column_stack([np.cos(t), np.sin(t)])
    lower = np.column_stack([1 - np.cos(t), 0.5 - np.sin(t)])
    x = np.vstack([upper, lower]) + noise * rng.normal(size=(n, 2))
    return pd.DataFrame(x, columns=["a", "b"]), np.repeat([0, 1], n // 2)


def same_partition(first, second):
    """Do the two labelings group the rows the same way (the names of the clusters do not matter)?"""
    return adjusted_rand_index(first, second) == 1.0


# ------------------------------------------------------------------------------------------- distances
def test_distances_of_the_course_example():
    """A(3, 4) and B(5, 2): 2 sqrt(2), 4, 2, cos = 23 / (5 sqrt(29)) = 0.8542, cosine distance 0.1458."""
    a, b = [3, 4], [5, 2]
    assert np.isclose(euclidean_distance(a, b), 2 * np.sqrt(2))
    assert manhattan_distance(a, b) == 4
    assert chebyshev_distance(a, b) == 2
    assert np.isclose(cosine_similarity(a, b), 23 / (5 * np.sqrt(29)))
    assert np.isclose(cosine_similarity(a, b), 0.8542, atol=1e-4)
    assert np.isclose(cosine_distance(a, b), 0.1458, atol=1e-4)
    assert np.isclose(minkowski_distance(a, b, 2), euclidean_distance(a, b))


def test_minkowski_is_the_family():
    a, b = np.array([1.0, -2.0, 4.0]), np.array([3.0, 1.0, 0.0])
    assert np.isclose(minkowski_distance(a, b, 1), manhattan_distance(a, b))
    assert np.isclose(minkowski_distance(a, b, np.inf), chebyshev_distance(a, b))
    assert minkowski_distance(a, b, 50) < minkowski_distance(a, b, 3) < minkowski_distance(a, b, 1)       # goes down to the max
    assert np.isclose(minkowski_distance(a, b, 50), chebyshev_distance(a, b), atol=0.1)


def test_cosine_ignores_the_length():
    assert np.isclose(cosine_similarity([1, 2], [10, 20]), 1.0)
    assert np.isclose(cosine_similarity([1, 0], [0, 1]), 0.0)
    assert np.isclose(cosine_similarity([1, 0], [-3, 0]), -1.0)
    assert np.isclose(cosine_distance([1, 2], [10, 20]), 0.0)


@pytest.mark.parametrize("metric,kwargs", [("euclidean", {}), ("manhattan", {}), ("chebyshev", {}), ("cosine", {}),
                                           ("minkowski", {"p": 3})])
def test_pairwise_matches_the_single_distances(metric, kwargs):
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(9, 4)), rng.normal(size=(6, 4))
    single = {"euclidean": euclidean_distance, "manhattan": manhattan_distance, "chebyshev": chebyshev_distance,
              "cosine": cosine_distance, "minkowski": lambda u, v: minkowski_distance(u, v, 3)}[metric]
    table = pairwise_distances(x, y, metric=metric, **kwargs)
    assert table.shape == (9, 6)
    assert np.allclose(table, [[single(u, v) for v in y] for u in x])
    square = pairwise_distances(x, metric=metric, **kwargs)
    assert np.array_equal(np.diag(square), np.zeros(9)) and np.allclose(square, square.T)


def test_distance_validation():
    with pytest.raises(ValueError):
        euclidean_distance([1, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        euclidean_distance([[1, 2]], [[1, 2]])
    with pytest.raises(ValueError):
        cosine_similarity([0, 0], [1, 2])
    with pytest.raises(ValueError):
        minkowski_distance([1], [2], p=0.5)
    with pytest.raises(TypeError):
        minkowski_distance([1], [2], p="2")
    with pytest.raises(ValueError):
        pairwise_distances(np.ones((2, 2)), metric="hamming")
    with pytest.raises(TypeError):
        pairwise_distances(np.ones((2, 2)), metric=2)
    with pytest.raises(ValueError):
        pairwise_distances(np.ones((2, 2)), np.ones((2, 3)))


# ------------------------------------------------------------------------------------- internal metrics
def test_inertia_by_hand():
    x = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 0.0], [10.0, 4.0]])
    assert np.isclose(inertia(x, [0, 0, 1, 1]), 1 + 1 + 4 + 4)               # centroids (1, 0) and (10, 2)
    assert inertia(x, [0, 1, 2, 3]) == 0                                     # every point alone


def test_silhouette_range_and_meaning():
    x, truth = blobs(gap=20.0)
    assert silhouette_score(x, truth) > 0.9                                  # compact and far from each other
    shuffled = np.random.default_rng(1).permutation(truth)
    assert silhouette_score(x, shuffled) < 0.1                               # random labels
    values = silhouette_samples(x, truth)
    assert values.shape == (len(x),) and values.min() >= -1 and values.max() <= 1
    alone = np.array([0, 0, 0, 1])                                           # a point alone in its cluster gets 0
    assert silhouette_samples(np.array([[0.0], [1.0], [2.0], [9.0]]), alone)[3] == 0


def test_davies_bouldin_and_calinski_harabasz_follow_the_separation():
    near, truth = blobs(gap=3.0, seed=2)
    far, _ = blobs(gap=20.0, seed=2)
    assert davies_bouldin_index(far, truth) < davies_bouldin_index(near, truth)          # lower is better
    assert calinski_harabasz_index(far, truth) > calinski_harabasz_index(near, truth)    # higher is better


def test_internal_metrics_validation():
    x = np.random.default_rng(0).normal(size=(10, 2))
    with pytest.raises(ValueError):
        silhouette_score(x, np.zeros(10))                                    # one cluster
    with pytest.raises(ValueError):
        davies_bouldin_index(x, np.zeros(10))
    with pytest.raises(ValueError):
        calinski_harabasz_index(x, np.arange(10))                            # as many clusters as rows
    with pytest.raises(ValueError):
        inertia(x, np.zeros(9))
    with pytest.raises(ValueError):
        inertia(x[0], np.zeros(1))


def test_internal_metrics_match_sklearn():
    metrics = pytest.importorskip("sklearn.metrics")
    x, _ = blobs(n=150, gap=4.0, seed=3)
    labels = np.random.default_rng(3).integers(0, 4, 150)
    x = x.to_numpy()
    assert np.isclose(silhouette_score(x, labels), metrics.silhouette_score(x, labels))
    assert np.allclose(silhouette_samples(x, labels), metrics.silhouette_samples(x, labels))
    assert np.isclose(davies_bouldin_index(x, labels), metrics.davies_bouldin_score(x, labels))
    assert np.isclose(calinski_harabasz_index(x, labels), metrics.calinski_harabasz_score(x, labels))
    assert np.isclose(silhouette_score(x, labels, metric="manhattan"), metrics.silhouette_score(x, labels, metric="manhattan"))


# ------------------------------------------------------------------------------------- external metrics
def test_ari_and_nmi_ignore_the_names_of_the_clusters():
    truth = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    renamed = np.array([2, 2, 2, 0, 0, 0, 1, 1, 1])
    assert adjusted_rand_index(truth, renamed) == 1.0
    assert rand_index(truth, renamed) == 1.0
    assert np.isclose(normalized_mutual_information(truth, renamed), 1.0)
    assert np.isclose(adjusted_rand_index(truth, renamed), adjusted_rand_index(renamed, truth))     # symmetric


def test_ari_corrects_the_chance_but_the_rand_index_does_not():
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 5, 2000)
    random_labels = rng.integers(0, 5, 2000)
    assert abs(adjusted_rand_index(truth, random_labels)) < 0.02             # about 0
    assert rand_index(truth, random_labels) > 0.6                            # but the Rand index is high


def test_mutual_information_by_hand():
    first = np.array([0, 0, 1, 1])
    assert np.isclose(mutual_information(first, np.array([0, 0, 1, 1])), np.log(2))     # = H = log 2
    assert np.isclose(mutual_information(first, np.array([0, 1, 0, 1])), 0.0)           # independent
    assert np.isclose(entropy(first), np.log(2)) and entropy(np.zeros(5)) == 0
    assert normalized_mutual_information(np.zeros(4), np.zeros(4)) == 1.0               # one cluster against one class
    assert normalized_mutual_information(first, np.zeros(4)) == 0.0


def test_external_metrics_validation():
    with pytest.raises(ValueError):
        adjusted_rand_index([0, 1], [0, 1, 2])
    with pytest.raises(ValueError):
        adjusted_rand_index([], [])
    with pytest.raises(ValueError):
        normalized_mutual_information([0, 1], [0, 1], average_method="max")
    with pytest.raises(ValueError):
        entropy(np.ones((2, 2)))


def test_external_metrics_match_sklearn():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(4)
    truth, labels = rng.integers(0, 3, 150), rng.integers(0, 4, 150)
    assert np.isclose(adjusted_rand_index(truth, labels), metrics.adjusted_rand_score(truth, labels))
    assert np.isclose(rand_index(truth, labels), metrics.rand_score(truth, labels))
    assert np.isclose(mutual_information(truth, labels), metrics.mutual_info_score(truth, labels))
    assert np.isclose(normalized_mutual_information(truth, labels), metrics.normalized_mutual_info_score(truth, labels))
    assert np.isclose(normalized_mutual_information(truth, labels, "geometric"),
                      metrics.normalized_mutual_info_score(truth, labels, average_method="geometric"))


# ------------------------------------------------------------------------------------------------ KMeans
@pytest.mark.parametrize("init", ["random_sample", "random_points", "k-means++"])
def test_numpy_matches_python(init):
    x, _ = blobs(n=90)
    reference = KMeans(3, init=init, n_init=3, approach="python")
    fast = KMeans(3, init=init, n_init=3, approach="numpy")
    reference.fit(x)
    fast.fit(x)
    assert np.array_equal(fast.labels_, reference.labels_)
    assert np.allclose(fast.cluster_centers_, reference.cluster_centers_, rtol=1e-9, atol=1e-12)
    assert np.isclose(fast.inertia_, reference.inertia_)


@pytest.mark.parametrize("init", ["random_sample", "random_points", "k-means++"])
def test_kmeans_finds_separated_blobs(init):
    x, truth = blobs()
    model = KMeans(3, init=init, approach="numpy")
    model.fit(x)
    assert same_partition(model.labels_, truth)
    assert np.isclose(model.inertia_, inertia(x.to_numpy(), model.labels_))           # the same formula as the metric
    assert np.array_equal(model.predict(x), model.labels_)                             # centroids and labels agree
    means = np.stack([x.to_numpy()[model.labels_ == c].mean(axis=0) for c in range(3)])
    assert np.allclose(model.cluster_centers_, means)                                  # a centroid is the mean of its rows


def test_inertia_goes_down_when_k_grows():
    x, _ = blobs(n=150, gap=4.0)
    values = []
    for k in range(1, 7):
        model = KMeans(k, approach="numpy")
        model.fit(x)
        values.append(model.inertia_)
    assert all(first >= second for first, second in zip(values, values[1:]))
    assert values[2] < 0.4 * values[0]                                                 # the elbow is at k = 3


def test_more_runs_never_give_a_worse_inertia():
    x, _ = blobs(n=200, gap=3.0, std=1.5)
    one = KMeans(4, init="random_sample", n_init=1, approach="numpy")
    many = KMeans(4, init="random_sample", n_init=15, approach="numpy")
    one.fit(x)
    many.fit(x)
    assert many.inertia_ <= one.inertia_


def test_same_seed_gives_the_same_clusters():
    x, _ = blobs()
    a, b = KMeans(3, random_state=5, approach="numpy"), KMeans(3, random_state=5, approach="numpy")
    a.fit(x)
    b.fit(x)
    assert np.array_equal(a.labels_, b.labels_) and np.array_equal(a.cluster_centers_, b.cluster_centers_)


@pytest.mark.parametrize("approach", ["python", "numpy"])
def test_an_empty_cluster_takes_the_row_farthest_from_its_centroid(approach):
    data = np.array([[0.0], [1.0], [3.0], [10.0], [11.0]])
    model = KMeans(3, approach=approach)
    centers = np.array([[0.0], [10.0], [1000.0]])                           # nobody is near the third centroid
    labels = model._assign(data, centers)
    assert np.bincount(labels, minlength=3).tolist() == [3, 2, 0]
    updated = model._update(data, labels, centers)
    assert np.allclose(updated[:2].ravel(), [4 / 3, 10.5])                  # the means of the two clusters
    assert updated[2, 0] == 3.0                                             # the row that is the farthest from its centroid


def test_kmeans_validation():
    x, _ = blobs(n=30)
    for bad in (0, -1):
        with pytest.raises(ValueError):
            KMeans(n_clusters=bad)
        with pytest.raises(ValueError):
            KMeans(max_iter=bad)
        with pytest.raises(ValueError):
            KMeans(n_init=bad)
    with pytest.raises(TypeError):
        KMeans(n_clusters=2.5)
    with pytest.raises(TypeError):
        KMeans(n_clusters=True)
    with pytest.raises(ValueError):
        KMeans(init="forgy")
    with pytest.raises(ValueError):
        KMeans(approach="c")
    with pytest.raises(ValueError):
        KMeans(random_state=-1)
    with pytest.raises(ValueError):
        KMeans(40).fit(x)                                                    # more clusters than rows
    with pytest.raises(TypeError):
        KMeans().fit(x.to_numpy())
    with pytest.raises(ValueError):
        KMeans().fit(x.assign(a=np.nan))
    with pytest.raises(ValueError):
        KMeans().fit(x.assign(c="text"))
    with pytest.raises(ValueError):
        KMeans().predict(x)                                                  # not fitted
    model = KMeans(2, n_init=1)
    model.fit(x)
    with pytest.raises(ValueError):
        model.predict(pd.DataFrame(np.ones((3, 5))))


def test_kmeans_matches_sklearn_inertia():
    cluster = pytest.importorskip("sklearn.cluster")
    x, _ = blobs(n=300, gap=4.0, std=1.2, seed=7)
    mine = KMeans(3, n_init=10, approach="numpy")
    mine.fit(x)
    assert np.isclose(mine.inertia_, cluster.KMeans(3, n_init=10, random_state=0).fit(x).inertia_, rtol=1e-6)


# ------------------------------------------------------------------------------------------ agglomerative
def test_single_linkage_by_hand():
    x = pd.DataFrame({"a": [0.0, 1.0, 5.0, 6.0, 20.0]})
    model = AgglomerativeClustering(n_clusters=2, linkage="single")
    model.fit(x)
    assert np.allclose(model.merges_[:, 2], [1, 1, 4, 14])                   # the gaps between the closest points
    assert np.array_equal(model.merges_[:, 3], [2, 2, 4, 5])                 # sizes of the new clusters
    assert model.labels_.tolist() == [0, 0, 0, 0, 1]
    assert model.cut(3).tolist() == [0, 0, 1, 1, 2]


def test_complete_average_and_ward_by_hand():
    x = pd.DataFrame({"a": [0.0, 2.0, 10.0]})
    complete = AgglomerativeClustering(1, linkage="complete")
    average = AgglomerativeClustering(1, linkage="average")
    ward = AgglomerativeClustering(1, linkage="ward")
    for model in (complete, average, ward):
        model.fit(x)
    assert np.allclose(complete.merges_[:, 2], [2, 10])                      # the farthest pair: 10 - 0
    assert np.allclose(average.merges_[:, 2], [2, 9])                        # (10 + 8) / 2
    # ward distance n1 n2 / (n1 + n2) ||mu1 - mu2||^2: 1 * 1 / 2 * 4 = 2, then 2 * 1 / 3 * (10 - 1)^2 = 54
    assert np.allclose(ward.merges_[:, 2], [2, 54])


@pytest.mark.parametrize("linkage", ["single", "complete", "average", "ward", "centroid"])
def test_agglomerative_matches_scipy(linkage):
    hierarchy = pytest.importorskip("scipy.cluster.hierarchy")
    x, _ = blobs(n=100, gap=3.0, std=1.5, seed=1)
    model = AgglomerativeClustering(n_clusters=3, linkage=linkage)
    model.fit(x)
    expected = hierarchy.linkage(x.to_numpy(), method=linkage)
    assert np.allclose(model.linkage_matrix()[:, 2:], expected[:, 2:])        # heights and sizes
    assert same_partition(model.labels_, hierarchy.fcluster(expected, 3, "maxclust"))


def test_agglomerative_finds_blobs_and_works_with_other_distances():
    x, truth = blobs()
    for linkage, metric in [("ward", "euclidean"), ("average", "manhattan"), ("complete", "chebyshev"), ("single", "cosine")]:
        model = AgglomerativeClustering(3, linkage=linkage, metric=metric)
        model.fit(x)
        assert model.n_clusters_ == 3 and len(model.labels_) == len(x)
    model = AgglomerativeClustering(3, linkage="average", metric="manhattan")
    model.fit(x)
    assert same_partition(model.labels_, truth)


def test_single_linkage_follows_a_chain_but_complete_does_not():
    x, truth = moons()
    single = AgglomerativeClustering(2, linkage="single")
    complete = AgglomerativeClustering(2, linkage="complete")
    single.fit(x)
    complete.fit(x)
    assert same_partition(single.labels_, truth)                             # the chaining effect finds the two moons
    assert not same_partition(complete.labels_, truth)                       # compact clusters cut them in the middle


def test_distance_threshold_and_cut():
    x, _ = blobs(gap=20.0)
    model = AgglomerativeClustering(n_clusters=None, linkage="average", distance_threshold=10.0)
    model.fit(x)
    assert model.n_clusters_ == 3                                            # the 2 last merges are far (distance about 20)
    assert np.array_equal(model.labels_, model.cut(3))
    assert len(np.unique(model.cut(1))) == 1 and len(np.unique(model.cut(len(x)))) == len(x)
    nothing = AgglomerativeClustering(n_clusters=None, linkage="average", distance_threshold=0.0)
    nothing.fit(x)
    assert nothing.n_clusters_ == len(x)                                     # no merge is below 0


def test_agglomerative_validation():
    x, _ = blobs(n=20)
    with pytest.raises(ValueError):
        AgglomerativeClustering(linkage="median")
    with pytest.raises(ValueError):
        AgglomerativeClustering(metric="hamming")
    with pytest.raises(ValueError):
        AgglomerativeClustering(n_clusters=0)
    with pytest.raises(ValueError):
        AgglomerativeClustering(distance_threshold=-1)
    with pytest.raises(ValueError):
        AgglomerativeClustering(n_clusters=None).fit(x)                      # no way to cut
    with pytest.raises(ValueError):
        AgglomerativeClustering(n_clusters=2, distance_threshold=1.0).fit(x)  # two ways to cut
    with pytest.raises(ValueError):
        AgglomerativeClustering(n_clusters=21).fit(x)
    with pytest.raises(ValueError):
        AgglomerativeClustering(linkage="ward", metric="manhattan").fit(x)
    with pytest.raises(ValueError):
        AgglomerativeClustering().fit(x.iloc[:1])
    with pytest.raises(ValueError):
        AgglomerativeClustering().cut(2)                                     # not fitted
    with pytest.raises(ValueError):
        AgglomerativeClustering().linkage_matrix()


# ----------------------------------------------------------------------------------------------- divisive
def test_divisive_finds_blobs_and_keeps_the_history():
    x, truth = blobs()
    model = DivisiveClustering(3)
    model.fit(x)
    assert same_partition(model.labels_, truth)
    assert len(model.splits_) == 2 and model.splits_[0][0] == 0              # the first split is the whole data
    assert model.splits_[0][1] > model.splits_[1][1]                         # then a smaller, less spread cluster


def test_divisive_splits_the_most_heterogeneous_cluster():
    rng = np.random.default_rng(0)
    wide = rng.normal(0, 3.0, size=(100, 2))                                 # a very spread group on the left: sum of squares about 1800
    tight_a = rng.normal(0, 0.3, size=(100, 2)) + [60, 0]                    # two tight groups 5 apart on the right: about 1250 together
    tight_b = rng.normal(0, 0.3, size=(100, 2)) + [60, 5]
    x = pd.DataFrame(np.vstack([wide, tight_a, tight_b]))
    model = DivisiveClustering(3)
    model.fit(x)
    assert model.splits_[0][0] == 0                                          # the first split is the whole data
    assert model.splits_[0][1] > model.splits_[1][1]
    assert len(np.unique(model.labels_[100:])) == 1                          # the tight pair is not split (its sum of squares is smaller)
    assert len(np.unique(model.labels_[:100])) == 2                          # the wide group is split in two


def test_divisive_validation():
    x, _ = blobs(n=20)
    with pytest.raises(ValueError):
        DivisiveClustering(0)
    with pytest.raises(ValueError):
        DivisiveClustering(random_state=-1)
    with pytest.raises(ValueError):
        DivisiveClustering(21).fit(x)
    with pytest.raises(TypeError):
        DivisiveClustering().fit(x.to_numpy())
    with pytest.raises(ValueError):
        DivisiveClustering(3).fit(pd.DataFrame(np.ones((10, 2))))            # identical rows can not make 3 clusters


# ------------------------------------------------------------------------------------------------- DBSCAN
def test_dbscan_numpy_matches_python():
    x, _ = moons(n=120)
    reference = DBSCAN(eps=0.2, min_samples=5, approach="python")
    fast = DBSCAN(eps=0.2, min_samples=5, approach="numpy")
    reference.fit(x)
    fast.fit(x)
    assert np.array_equal(fast.labels_, reference.labels_)
    assert np.array_equal(fast.core_sample_indices_, reference.core_sample_indices_)


def test_dbscan_finds_the_moons_and_the_noise():
    x, truth = moons(n=400, noise=0.05)
    x.loc[len(x)] = [3.0, 3.0]                                               # an outlier far from everything
    model = DBSCAN(eps=0.2, min_samples=5, approach="numpy")
    model.fit(x)
    assert model.n_clusters_ == 2 and model.labels_[-1] == -1
    assert model.n_noise_ >= 1 and model.n_noise_ == int(np.sum(model.labels_ == -1))
    assert same_partition(model.labels_[:-1], truth)


def test_dbscan_eps_too_small_or_too_big():
    x, _ = blobs(n=100, gap=10.0)
    small = DBSCAN(eps=1e-6, min_samples=3, approach="numpy")
    small.fit(x)
    assert small.n_clusters_ == 0 and small.n_noise_ == len(x)               # everything is noise
    big = DBSCAN(eps=1000.0, min_samples=3, approach="numpy")
    big.fit(x)
    assert big.n_clusters_ == 1 and big.n_noise_ == 0                        # everything is one cluster


def test_dbscan_core_border_and_noise_points():
    # a line of 5 points 1 apart, then a point at distance 1.5 (a border point), then a point far away (noise)
    x = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0, 4.0, 5.5, 50.0]})
    model = DBSCAN(eps=1.2, min_samples=3, approach="numpy")
    model.fit(x)
    assert model.core_sample_indices_.tolist() == [1, 2, 3]                  # the 3 points that have 3 points within 1.2
    assert model.labels_.tolist() == [0, 0, 0, 0, 0, -1, -1]                 # 0 and 4 are border points, 5.5 is too far
    wider = DBSCAN(eps=1.5, min_samples=3, approach="numpy")
    wider.fit(x)
    assert wider.labels_.tolist() == [0, 0, 0, 0, 0, 0, -1]                  # now 5.5 is within 1.5 of the core point 4


def test_dbscan_other_distances():
    x, _ = blobs(n=60, gap=12.0)
    for metric in ["euclidean", "manhattan", "chebyshev", "cosine", "minkowski"]:
        python = DBSCAN(eps=0.5 if metric != "cosine" else 0.01, min_samples=4, metric=metric, p=3, approach="python")
        fast = DBSCAN(eps=0.5 if metric != "cosine" else 0.01, min_samples=4, metric=metric, p=3, approach="numpy")
        python.fit(x)
        fast.fit(x)
        assert np.array_equal(python.labels_, fast.labels_)


def test_k_distances():
    x, _ = blobs(n=80)
    values = k_distances(x, 5)
    assert values.shape == (80,) and np.all(np.diff(values) >= 0) and values[0] > 0
    assert np.all(k_distances(x, 1) == 0)                                    # the first neighbor is the row itself
    assert np.all(k_distances(x, 10) >= values)


def test_dbscan_validation():
    x, _ = blobs(n=20)
    with pytest.raises(ValueError):
        DBSCAN(eps=0)
    with pytest.raises(TypeError):
        DBSCAN(eps="big")
    with pytest.raises(ValueError):
        DBSCAN(min_samples=0)
    with pytest.raises(ValueError):
        DBSCAN(metric="hamming")
    with pytest.raises(ValueError):
        DBSCAN(approach="c")
    with pytest.raises(TypeError):
        DBSCAN().fit(x.to_numpy())
    with pytest.raises(ValueError):
        k_distances(x, 21)
    with pytest.raises(ValueError):
        k_distances(x, 0)


def test_dbscan_matches_sklearn():
    cluster = pytest.importorskip("sklearn.cluster")
    x, _ = moons(n=300, noise=0.07, seed=5)
    mine = DBSCAN(eps=0.15, min_samples=6, approach="numpy")
    mine.fit(x)
    exact = cluster.DBSCAN(eps=0.15, min_samples=6).fit(x)
    assert np.array_equal(mine.labels_, exact.labels_)
    assert np.array_equal(mine.core_sample_indices_, exact.core_sample_indices_)


# ------------------------------------------------------------------------------------------------- OPTICS
def test_optics_ordering_and_reachability():
    x, _ = blobs(n=90, gap=15.0)
    model = OPTICS(min_samples=5, cluster_eps=2.0)
    model.fit(x)
    assert sorted(model.ordering_.tolist()) == list(range(90))               # every row once
    assert np.isinf(model.reachability_[model.ordering_[0]])                 # the first row has no reachability
    assert np.sum(np.isinf(model.reachability_)) == 1                        # the other rows are reached (max_eps is infinite)
    plot = model.reachability_[model.ordering_][1:]
    assert np.sum(plot > 8) == 2                                             # 3 valleys: 2 high jumps between the blobs


def test_optics_reachability_example_of_the_course():
    """The core distance of p is 3 and q is at 7: reachability 7. A point at distance 2: reachability 3 (the core distance)."""
    x = pd.DataFrame({"a": [0.0, 3.0, 7.0, 3.5]})                            # min_samples = 2: the nearest other point counts
    model = OPTICS(min_samples=2, cluster_eps=10.0)
    model.fit(x)
    assert np.allclose(model.core_distances_, [3.0, 0.5, 3.5, 0.5])
    # from the row 1 (core distance 0.5): row 3 at 0.5 -> 0.5, row 0 at 3 -> 3, row 2 at 4 -> 4
    assert model.ordering_.tolist() == [0, 1, 3, 2]
    assert np.allclose(model.reachability_[[1, 3, 2]], [3.0, 0.5, 3.5])      # max(core distance of the row, distance to it)


def test_optics_cut_gives_the_clusters_of_dbscan():
    x, _ = moons(n=300, noise=0.05, seed=2)
    optics = OPTICS(min_samples=5, cluster_eps=0.15)
    optics.fit(x)
    dbscan = DBSCAN(eps=0.15, min_samples=5, approach="numpy")
    dbscan.fit(x)
    assert same_partition(optics.labels_, dbscan.labels_) and np.array_equal(optics.labels_ == -1, dbscan.labels_ == -1)


def test_optics_finds_clusters_of_different_densities():
    rng = np.random.default_rng(0)
    dense = rng.normal(0, 0.1, size=(100, 2))
    sparse = rng.normal(0, 1.5, size=(100, 2)) + [15, 15]
    x = pd.DataFrame(np.vstack([dense, sparse]))
    model = OPTICS(min_samples=8, cluster_eps=0.5)
    model.fit(x)
    wide = model.extract_dbscan(3.0)                                         # a second cut of the same plot, no new fit
    assert len(np.unique(wide[wide >= 0])) == 2 and (wide[:100] >= 0).all()
    assert (wide[100:] >= 0).sum() > (model.labels_[100:] >= 0).sum()        # the sparse group needs the higher cut


def test_optics_validation():
    x, _ = blobs(n=20)
    with pytest.raises(ValueError):
        OPTICS(min_samples=0)
    with pytest.raises(ValueError):
        OPTICS(max_eps=-1)
    with pytest.raises(ValueError):
        OPTICS(metric="hamming")
    with pytest.raises(ValueError):
        OPTICS(max_eps=1.0, cluster_eps=2.0).fit(x)
    with pytest.raises(ValueError):
        OPTICS(min_samples=30).fit(x)
    with pytest.raises(ValueError):
        OPTICS().extract_dbscan(1.0)                                         # not fitted
    model = OPTICS(max_eps=2.0, cluster_eps=1.0)
    model.fit(x)
    with pytest.raises(ValueError):
        model.extract_dbscan(3.0)


def test_optics_matches_sklearn():
    cluster = pytest.importorskip("sklearn.cluster")
    x, _ = moons(n=250, noise=0.06, seed=3)
    mine = OPTICS(min_samples=6, cluster_eps=0.2)
    mine.fit(x)
    exact = cluster.OPTICS(min_samples=6).fit(x)
    assert np.array_equal(mine.ordering_, exact.ordering_)
    finite = np.isfinite(mine.reachability_)
    assert np.array_equal(finite, np.isfinite(exact.reachability_))
    assert np.allclose(mine.reachability_[finite], exact.reachability_[finite])
    assert np.allclose(mine.core_distances_, exact.core_distances_)
