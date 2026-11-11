"""Part-by-part benchmark of the decision tree.   Run from the project root:

    python benchmarks/part_by_part.py                          # real mushroom data (needs internet once)
    python benchmarks/part_by_part.py --data synthetic --rows 20000 --threads 1,2,4,8
    python benchmarks/part_by_part.py --data synthetic --rows 1000000 --approaches c_fast   # big data: skip the slow ones

PART A  serial restructure (no parallelism): approach "python" -> "c" -> "c_fast" with 1 thread.
PART B  OpenMP over the features: "c_fast" with p threads, with Amdahl's law applied step by step:
          T_p     wall-clock time of fit (median, after a warm-up)
          S_p     measured speedup T_1 / T_p            E_p  efficiency S_p / p
          Amdahl  ceiling 1 / ((1-f) + f/p), where f = (time in the parallel feature loop at 1 thread) / (total time)
          K-F     Karp-Flatt serial fraction (1/S - 1/p) / (1 - 1/p)
          same    is the tree identical to the 1-thread tree?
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
from sklearn.model_selection import train_test_split

from ml_from_scratch.supervised.classification import decision_tree as dt


def load_data(kind, rows, replicate):
    if kind == "mushroom":
        from sklearn.datasets import fetch_openml
        frame = fetch_openml(name="mushroom", version=1, as_frame=True).frame.dropna().reset_index(drop=True)
        if replicate > 1:
            frame = pd.concat([frame] * replicate, ignore_index=True)
        return frame.iloc[:, :-1], frame.iloc[:, -1]
    card = [6, 4, 8, 2, 7, 2, 2, 2, 9, 2, 4, 4, 4, 6, 6, 1, 2, 3, 5, 6, 6, 7]      # shape of the mushroom data
    rng = np.random.default_rng(0)
    codes = np.column_stack([rng.integers(0, k, rows) for k in card])
    poison = (codes[:, 4] != 0) | ((codes[:, 19] == 2) & (codes[:, 7] == 1)) | ((codes[:, 8] == 3) & (codes[:, 10] == 1))
    poison ^= rng.random(rows) < 0.01
    x = pd.DataFrame({f"f{j}": np.array([f"f{j}_{v}" for v in range(k)])[codes[:, j]] for j, k in enumerate(card)})
    return x, pd.Series(np.where(poison, "p", "e"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="mushroom", choices=["mushroom", "synthetic"])
    ap.add_argument("--rows", type=int, default=20000, help="synthetic data: number of rows")
    ap.add_argument("--replicate", type=int, default=1, help="mushroom: repeat the data this many times")
    ap.add_argument("--threads", default="1,2,4,8")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-depth", type=int, default=20)
    ap.add_argument("--threshold", type=int, default=20000, help="parallel_threshold of the c_fast approach")
    ap.add_argument("--approaches", default="python,c,c_fast", help="Part A approaches (drop python/c for big data, they are slow)")
    a = ap.parse_args()

    x, y = load_data(a.data, a.rows, a.replicate)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, train_size=0.8, stratify=y, random_state=29)
    threads = [int(t) for t in a.threads.split(",")]
    if threads[0] != 1:
        raise SystemExit("--threads must start with 1")
    cpus = os.cpu_count()
    print(f"{len(x_train)} training rows, {x.shape[1]} features | logical CPUs: {cpus}")
    if max(threads) > cpus:
        print(f"WARNING: {max(threads)} threads requested but only {cpus} CPUs: speedup beyond {cpus} is impossible.")

    def run(**params):
        model = dt.DecisionTreeClassifier(criterion="entropy", random_state=29, max_depth=a.max_depth, **params)
        if model._lib is not None:
            model._lib.reset_parallel_seconds()
        t0 = time.perf_counter()
        model.fit(x_train, y_train)
        return time.perf_counter() - t0, model

    def median_run(reps, **params):
        run(**params)                                                    # warm-up
        results = [run(**params) for _ in range(reps)]
        return statistics.median(r[0] for r in results), statistics.median(
            (r[1]._lib.get_parallel_seconds() if r[1]._lib is not None else 0.0) for r in results), results[-1][1]

    # ------------------------------------------------------------------ PART A
    print("\nPART A  serial restructure (1 thread)")
    print(f"{'approach':<10}{'fit (ms)':>12}{'vs python':>12}{'vs c':>9}  same tree as the first row")
    rows, reference = {}, None
    for approach in a.approaches.split(","):
        t, _, model = median_run(max(2, a.reps // 2) if approach == "python" else a.reps, approach=approach, n_threads=1)
        reference = reference if reference is not None else model.tree_
        rows[approach] = t
        vs_py = f"{rows['python'] / t:>11.1f}x" if "python" in rows else f"{'-':>12}"
        vs_c = f"{rows['c'] / t:>8.1f}x" if "c" in rows else f"{'-':>9}"
        print(f"{approach:<10}{t * 1e3:>12.1f}{vs_py}{vs_c}  {model.tree_ == reference}")

    # ------------------------------------------------------------------ PART B
    print("\nPART B  OpenMP over the features (c_fast), 1 thread vs p threads")
    T1 = f = ref_tree = None
    for p in threads:
        total, par, model = median_run(a.reps, approach="c_fast", n_threads=p, parallel_threshold=a.threshold)
        if p == 1:
            T1, f, ref_tree = total, par / total, model.tree_
            print(f"step 1: at p = 1 the feature loop takes {par * 1e3:.1f} ms of {total * 1e3:.1f} ms  ->  f = {f:.4f}")
            print(f"        serial fraction 1 - f = {1 - f:.4f}   Amdahl limit for any number of threads: {1 / (1 - f):.3f}x\n")
            print(f"{'p':>3}{'T_p (ms)':>11}{'S_p':>7}{'E_p':>7}{'Amdahl':>9}{'K-F':>8}{'same':>7}")
        S = T1 / total
        amdahl = 1 / ((1 - f) + f / p)
        kf = (1 / S - 1 / p) / (1 - 1 / p) if p > 1 else float("nan")
        kf_s = f"{kf:>8.3f}" if kf == kf else f"{'-':>8}"
        print(f"{p:>3}{total * 1e3:>11.1f}{S:>7.2f}{S / p:>7.2f}{amdahl:>9.3f}{kf_s}{model.tree_ == ref_tree!s:>7}")
    print("\nIf S_p follows 'Amdahl', the serial part explains the loss. K-F constant over p -> serial part; "
          "K-F growing with p -> thread overhead or load imbalance.")


if __name__ == "__main__":
    main()
