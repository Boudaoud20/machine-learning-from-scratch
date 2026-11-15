"""Ensembles: quality and time against scikit-learn (and xgboost / lightgbm if they are installed),
and 1 thread against p threads.   Run from the project root:

    python benchmarks/ensembles_part_by_part.py
    python benchmarks/ensembles_part_by_part.py --trees 200 --threads 1,2,4,6,12

PART A  quality and fit time of my ensembles against the other libraries (same settings, different code).
PART B  training loop of a random forest, 1 thread against p threads (c = OpenMP loop, threads = Python threads).
        The predictions must be the same for every thread count ("same").
PART C  split search of XGBoost (OpenMP over the features) with Amdahl's law:
        f = time in the C search at 1 thread / total time, ceiling = 1 / ((1 - f) + f / p), K-F = Karp-Flatt.
"""
import argparse
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn import ensemble as sk_ensemble
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression as SkLogistic
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier as SkTree

from ml_from_scratch.supervised.classification.decision_stump import DecisionStump
from ml_from_scratch.supervised.classification.logistic_regression import LogisticRegression
from ml_from_scratch.supervised.ensemble.adaboost import AdaBoostClassifier
from ml_from_scratch.c_backend import boosting_kernel
from ml_from_scratch.supervised.ensemble.bagging import BaggingClassifier
from ml_from_scratch.supervised.ensemble.extreme_gradient_boosting import XGBoostClassifier, XGBoostRegressor
from ml_from_scratch.supervised.ensemble.gradient_boosting import GradientBoostingClassifier, GradientBoostingRegressor
from ml_from_scratch.supervised.ensemble.light_gradient_boosting import LightGBMClassifier, LightGBMRegressor
from ml_from_scratch.supervised.ensemble.random_forest import RandomForestClassifier, RandomForestRegressor
from ml_from_scratch.supervised.ensemble.stacking import StackingClassifier


try:
    import xgboost
except ImportError:
    xgboost = None
try:
    import lightgbm
except ImportError:
    lightgbm = None


def categorical_data(n, seed=0):
    rng = np.random.default_rng(seed)
    card = [3, 4, 2, 5, 3, 4, 2, 6, 4, 3]
    codes = np.column_stack([rng.integers(0, k, n) for k in card])
    score = codes[:, 0] + codes[:, 3] + (codes[:, 5] == 1) * 2 + codes[:, 7] // 2 + rng.integers(0, 2, n)
    label = np.where(rng.random(n) < 0.08, rng.integers(0, 3, n), np.digitize(score, [3, 6]))
    x = pd.DataFrame({f"f{j}": np.array([f"f{j}_{v}" for v in range(k)])[codes[:, j]] for j, k in enumerate(card)})
    return x, pd.Series(np.array(["low", "mid", "high"])[label])


def regression_data(n, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(n, 6)), columns=list("abcdef"))
    return x, pd.Series(np.sin(x.a) * 3 + x.b ** 2 + 0.5 * x.c * x.d + 0.3 * rng.normal(size=n))


def timed_fit(make, x, y, reps):
    times, model = [], None
    for _ in range(reps):
        model = make()
        start = time.perf_counter()
        model.fit(x, y)
        times.append(time.perf_counter() - start)
    return statistics.median(times), model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", type=int, default=64, help="number of trees / models in Part B")
    ap.add_argument("--rows", type=int, default=3000, help="rows of the synthetic data")
    ap.add_argument("--threads", default="1,2,4,6,12")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--xgb-rows", type=int, default=20000, help="rows of Part C")
    ap.add_argument("--xgb-features", type=int, default=20, help="features of Part C")
    ap.add_argument("--xgb-trees", type=int, default=10, help="trees of Part C")
    a = ap.parse_args()
    threads = [int(t) for t in a.threads.split(",")]
    cpus = os.cpu_count()
    print(f"logical CPUs: {cpus}")
    if max(threads) > cpus:
        print(f"WARNING: {max(threads)} threads requested but only {cpus} CPUs: speedup beyond {cpus} is impossible.")

    # ------------------------------------------------------------------------------------------ PART A
    print(f"\nPART A  against scikit-learn ({a.reps} runs, median fit time)")
    print(f"{'model':<34}{'metric':>8}{'mine':>9}{'sklearn':>9}{'fit mine (s)':>14}{'fit sklearn (s)':>17}")

    data = load_breast_cancer(as_frame=True)
    x_all, y_all = data.data, data.target
    cut = 400
    xtr, ytr, xte, yte = x_all.iloc[:cut], y_all.iloc[:cut], x_all.iloc[cut:], y_all.iloc[cut:].to_numpy()
    scaled = (x_all - x_all.mean()) / x_all.std()

    def row(name, metric, mine, theirs, t_mine, t_theirs):
        print(f"{name:<34}{metric:>8}{mine:>9.4f}{theirs:>9.4f}{t_mine:>14.3f}{t_theirs:>17.3f}")

    accuracy = lambda model, x, y: float((np.asarray(model.predict(x)) == y).mean())

    t1, m1 = timed_fit(lambda: AdaBoostClassifier(n_estimators=50), xtr, ytr, a.reps)
    t2, m2 = timed_fit(lambda: sk_ensemble.AdaBoostClassifier(n_estimators=50, random_state=0), xtr, ytr, a.reps)
    row("AdaBoost, 50 stumps (cancer)", "accuracy", accuracy(m1, xte, yte), accuracy(m2, xte, yte), t1, t2)

    t1, m1 = timed_fit(lambda: GradientBoostingClassifier(n_estimators=100), xtr, ytr, a.reps)
    t2, m2 = timed_fit(lambda: sk_ensemble.GradientBoostingClassifier(n_estimators=100, random_state=0), xtr, ytr, a.reps)
    row("Gradient boosting class. (cancer)", "accuracy", accuracy(m1, xte, yte), accuracy(m2, xte, yte), t1, t2)

    make_logistic = lambda: LogisticRegression(learning_rate=0.1, iteration_count=300, approach="numpy")
    t1, m1 = timed_fit(lambda: BaggingClassifier(make_logistic, n_estimators=10), scaled.iloc[:cut], ytr, a.reps)
    t2, m2 = timed_fit(lambda: sk_ensemble.BaggingClassifier(estimator=SkLogistic(max_iter=1000), n_estimators=10, random_state=0), scaled.iloc[:cut], ytr, a.reps)
    row("Bagging, 10 models (cancer)", "accuracy", accuracy(m1, scaled.iloc[cut:], yte), accuracy(m2, scaled.iloc[cut:], yte), t1, t2)

    t1, m1 = timed_fit(lambda: StackingClassifier(
        [("logistic", make_logistic), ("stump", DecisionStump), ("boost", lambda: GradientBoostingClassifier(n_estimators=30))],
        lambda: LogisticRegression(learning_rate=0.3, iteration_count=300, approach="numpy"), n_splits=5),
        scaled.iloc[:cut], ytr, max(1, a.reps - 1))
    t2, m2 = timed_fit(lambda: sk_ensemble.StackingClassifier(
        [("logistic", SkLogistic(max_iter=1000)), ("stump", SkTree(max_depth=1)), ("boost", sk_ensemble.GradientBoostingClassifier(n_estimators=30))],
        final_estimator=SkLogistic(), cv=5), scaled.iloc[:cut], ytr, max(1, a.reps - 1))
    row("Stacking, 3 base models (cancer)", "accuracy", accuracy(m1, scaled.iloc[cut:], yte), accuracy(m2, scaled.iloc[cut:], yte), t1, t2)

    xc, yc = categorical_data(a.rows)
    split = int(0.8 * a.rows)
    one_hot = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(xc.iloc[:split])
    xc_tr, xc_te, yc_te = xc.iloc[:split], xc.iloc[split:], yc.iloc[split:].to_numpy()
    t1, m1 = timed_fit(lambda: RandomForestClassifier(n_estimators=a.trees, random_state=1), xc_tr, yc.iloc[:split], a.reps)
    t2, m2 = timed_fit(lambda: sk_ensemble.RandomForestClassifier(n_estimators=a.trees, max_depth=8, criterion="entropy", random_state=1),
                       one_hot.transform(xc_tr), yc.iloc[:split], a.reps)
    row(f"Random forest class. ({a.trees} trees)", "accuracy", accuracy(m1, xc_te, yc_te),
        float((m2.predict(one_hot.transform(xc_te)) == yc_te).mean()), t1, t2)

    xr, yr = regression_data(a.rows)
    xr_tr, xr_te, yr_te = xr.iloc[:split], xr.iloc[split:], yr.iloc[split:].to_numpy()
    rmse = lambda model: float(np.sqrt(np.mean((np.asarray(model.predict(xr_te)) - yr_te) ** 2)))
    t1, m1 = timed_fit(lambda: RandomForestRegressor(n_estimators=a.trees, random_state=1), xr_tr, yr.iloc[:split], a.reps)
    t2, m2 = timed_fit(lambda: sk_ensemble.RandomForestRegressor(n_estimators=a.trees, max_depth=8, max_features=0.33, random_state=1),
                       xr_tr, yr.iloc[:split], a.reps)
    row(f"Random forest regr. ({a.trees} trees)", "RMSE", rmse(m1), rmse(m2), t1, t2)
    t1, m1 = timed_fit(lambda: GradientBoostingRegressor(n_estimators=100), xr_tr, yr.iloc[:split], a.reps)
    t2, m2 = timed_fit(lambda: sk_ensemble.GradientBoostingRegressor(n_estimators=100, random_state=0), xr_tr, yr.iloc[:split], a.reps)
    row("Gradient boosting regr.", "RMSE", rmse(m1), rmse(m2), t1, t2)

    def row_or_skip(name, metric, mine_model, theirs_factory, x_train, y_train, x_test, y_test, score):
        """A row against a real package. If the package is not installed the row says so."""
        t1, m1 = timed_fit(mine_model, x_train, y_train, a.reps)
        if theirs_factory is None:
            print(f"{name:<34}{metric:>8}{score(m1, x_test, y_test):>9.4f}{'n/a':>9}{t1:>14.3f}{'(not installed)':>17}")
            return
        t2, m2 = timed_fit(theirs_factory, x_train, y_train, a.reps)
        row(name, metric, score(m1, x_test, y_test), score(m2, x_test, y_test), t1, t2)

    rmse_score = lambda model, x, y: float(np.sqrt(np.mean((np.asarray(model.predict(x)) - y) ** 2)))
    xgb_regressor = None if xgboost is None else (lambda: xgboost.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.3, tree_method="exact", n_jobs=1))
    lgb_regressor = None if lightgbm is None else (lambda: lightgbm.LGBMRegressor(n_estimators=100, verbose=-1, n_jobs=1))
    xgb_classifier = None if xgboost is None else (lambda: xgboost.XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.2, tree_method="exact", n_jobs=1))
    lgb_classifier = None if lightgbm is None else (lambda: lightgbm.LGBMClassifier(n_estimators=50, num_leaves=8, min_child_samples=10, verbose=-1, n_jobs=1))
    row_or_skip("XGBoost regressor (100 rounds)", "RMSE", lambda: XGBoostRegressor(n_estimators=100), xgb_regressor, xr_tr, yr.iloc[:split], xr_te, yr_te, rmse_score)
    row_or_skip("LightGBM regressor (100 rounds)", "RMSE", lambda: LightGBMRegressor(n_estimators=100), lgb_regressor, xr_tr, yr.iloc[:split], xr_te, yr_te, rmse_score)
    row_or_skip("XGBoost classifier (cancer)", "accuracy", lambda: XGBoostClassifier(n_estimators=50, max_depth=3, learning_rate=0.2), xgb_classifier, xtr, ytr, xte, yte, accuracy)
    row_or_skip("LightGBM classifier (cancer)", "accuracy", lambda: LightGBMClassifier(n_estimators=50, num_leaves=8, min_child_samples=10), lgb_classifier, xtr, ytr, xte, yte, accuracy)

    # ------------------------------------------------------------------------------------------ PART B
    print(f"\nPART B  training loop of a random forest with {a.trees} trees: 1 thread against p threads")
    print(f"{'approach':<10}{'p':>3}{'time (s)':>10}{'S':>7}{'E':>7}{'same':>7}")
    reference_prediction = None
    for approach in ("c", "threads"):
        t1 = None
        for p in threads:
            t, model = timed_fit(lambda: RandomForestClassifier(n_estimators=a.trees, random_state=1, approach=approach, n_threads=p),
                                 xc_tr, yc.iloc[:split], a.reps)
            prediction = model.predict(xc_te)
            reference_prediction = prediction if reference_prediction is None else reference_prediction
            t1 = t1 or t
            print(f"{approach:<10}{p:>3}{t:>10.3f}{t1 / t:>7.2f}{t1 / t / p:>7.2f}{np.array_equal(prediction, reference_prediction)!s:>7}")
    # ------------------------------------------------------------------------------------------ PART C
    print(f"\nPART C  XGBoost split search, OpenMP over the features: {a.xgb_rows} rows, {a.xgb_features} features, {a.xgb_trees} trees")
    rng = np.random.default_rng(0)
    big_x = pd.DataFrame(rng.normal(size=(a.xgb_rows, a.xgb_features)), columns=[f"f{i}" for i in range(a.xgb_features)])
    big_y = pd.Series(np.sin(big_x.f0) * 3 + big_x.f1 ** 2 + 0.5 * big_x.f2 * big_x.f3 + 0.3 * rng.normal(size=a.xgb_rows))
    kernel = boosting_kernel.load_library()
    t1 = f = None
    reference = None
    for p in threads:
        def fit_once():
            model = XGBoostRegressor(n_estimators=a.xgb_trees, max_depth=6, approach="c", n_threads=p)
            kernel.reset_exact_split_seconds()
            start = time.perf_counter()
            model.fit(big_x, big_y)
            return time.perf_counter() - start, kernel.exact_split_seconds(), model
        fit_once()                                                     # warm-up
        runs = [fit_once() for _ in range(a.reps)]
        total, in_c = (statistics.median(run[k] for run in runs) for k in (0, 1))
        prediction = runs[-1][2].predict(big_x.iloc[:2000])
        if p == 1:
            t1, f, reference = total, in_c / total, prediction
            print(f"step 1: at p = 1 the split search takes {in_c:.3f} s of {total:.3f} s  ->  f = {f:.3f}, "
                  f"Amdahl limit for any number of threads: {1 / (1 - f):.2f}x\n")
            print(f"{'p':>3}{'time (s)':>10}{'S':>7}{'E':>7}{'Amdahl':>9}{'K-F':>8}{'same':>7}")
        speedup = t1 / total
        karp_flatt = (1 / speedup - 1 / p) / (1 - 1 / p) if p > 1 else float("nan")
        kf = f"{karp_flatt:>8.3f}" if p > 1 else f"{'-':>8}"
        print(f"{p:>3}{total:>10.3f}{speedup:>7.2f}{speedup / p:>7.2f}{1 / ((1 - f) + f / p):>9.2f}{kf}"
              f"{np.array_equal(prediction, reference)!s:>7}")

    print("\nA forest with the 'c_fast' trees spends only part of its time in C code without the GIL (the rest is Python),\n"
          "so the speedup is limited by that share (Amdahl's law). Use benchmarks/profile_fit.py to measure it.")


if __name__ == "__main__":
    main()
