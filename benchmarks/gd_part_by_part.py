"""Part-by-part benchmark of LinearRegression and LogisticRegression.   Run from the project root:

    python benchmarks/gd_part_by_part.py
    python benchmarks/gd_part_by_part.py --rows 400000 --features 100 --threads 1,2,4,6,12

PART A  serial restructure, small data so that the slow row loops can finish:
        approach "python" (your original) -> "numpy" (matrix products) -> "c" with 1 thread.
PART B  OpenMP over the samples ("c" approach) with 1 thread vs p threads, Amdahl's law step by step:
          f       parallel fraction at p = 1: (time in the per-sample loops) / (total time of fit)
          S_p     measured speedup T_1 / T_p            E_p  efficiency S_p / p
          Amdahl  ceiling 1 / ((1-f) + f/p)
          K-F     Karp-Flatt experimentally determined serial fraction (1/S - 1/p) / (1 - 1/p)
          close   are the weights equal (to 1e-9) to the 1-thread weights?
PART C  the fair opponent: the "numpy" approach, whose matrix products can use several BLAS threads by themselves.
        Same data, same p; shows whether the OpenMP kernel beats what NumPy already does for free.
"""
import argparse
import contextlib
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from ml_from_scratch.c_backend import gradient_descent
from ml_from_scratch.supervised.classification.logistic_regression import LogisticRegression
from ml_from_scratch.supervised.regression.linear_regression import LinearRegression

try:
    from threadpoolctl import threadpool_limits          # installed together with scikit-learn
except ImportError:                                      # pragma: no cover
    threadpool_limits = None


def blas(p):
    """Limit the BLAS threads used by NumPy to p (a no-op if threadpoolctl is missing)."""
    return threadpool_limits(limits=p, user_api="blas") if threadpool_limits else contextlib.nullcontext()


MODELS = {"linear": LinearRegression, "logistic": LogisticRegression}


def make_data(kind, n, d, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    z = x @ rng.normal(size=d) / np.sqrt(d)
    y = z + 0.3 * rng.normal(size=n) if kind == "linear" else (z + 0.3 * rng.normal(size=n) > 0).astype(int)
    return pd.DataFrame(x, columns=[f"x{i}" for i in range(d)]), pd.Series(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=200000, help="Part B rows")
    ap.add_argument("--features", type=int, default=50, help="Part B features")
    ap.add_argument("--iterations", type=int, default=100, help="Part B gradient descent iterations")
    ap.add_argument("--small-rows", type=int, default=2000, help="Part A rows (the python approach is slow)")
    ap.add_argument("--small-features", type=int, default=20)
    ap.add_argument("--small-iterations", type=int, default=100)
    ap.add_argument("--threads", default="1,2,4,6,12")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--models", default="linear,logistic")
    a = ap.parse_args()

    threads = [int(t) for t in a.threads.split(",")]
    if threads[0] != 1:
        raise SystemExit("--threads must start with 1")
    cpus = os.cpu_count()
    lib = gradient_descent.load_library()
    print(f"logical CPUs: {cpus}")
    if max(threads) > cpus:
        print(f"WARNING: {max(threads)} threads requested but only {cpus} CPUs: speedup beyond {cpus} is impossible.")

    def run(model_class, x, y, iterations, **params):
        model = model_class(iteration_count=iterations, random_state=7, **params)
        lib.gd_reset_timers()
        t0 = time.perf_counter()
        model.fit(x, y)
        total = time.perf_counter() - t0
        return total, lib.gd_region_seconds(), lib.gd_serial_seconds(), model

    def median_run(reps, *args, **params):
        run(*args, **params)                                             # warm-up
        results = [run(*args, **params) for _ in range(reps)]
        mid = lambda k: statistics.median(r[k] for r in results)
        return mid(0), mid(1), mid(2), results[-1][3]

    for name in a.models.split(","):
        cls = MODELS[name]
        print(f"\n{'=' * 78}\n{name.upper()} REGRESSION" if name == "linear" else f"\n{'=' * 78}\nLOGISTIC REGRESSION")

        # -------------------------------------------------------------- PART A
        x, y = make_data(name, a.small_rows, a.small_features)
        print(f"\nPART A  serial restructure | {a.small_rows} rows, {a.small_features} features, {a.small_iterations} iterations")
        print(f"{'approach':<10}{'fit (ms)':>12}{'vs python':>12}{'vs numpy':>10}  max |w - w_python|")
        times, ref_w = {}, None
        for approach in ("python", "numpy", "c"):
            with blas(1):                                                  # 1 thread for every approach
                t, _, _, model = median_run(min(a.reps, 3), cls, x, y, a.small_iterations, approach=approach, n_threads=1)
            ref_w = model.weights if ref_w is None else ref_w
            times[approach] = t
            vs_numpy = f"{times['numpy'] / t:>9.1f}x" if "numpy" in times else f"{'-':>10}"
            print(f"{approach:<10}{t * 1e3:>12.1f}{times['python'] / t:>11.1f}x{vs_numpy}  {np.abs(model.weights - ref_w).max():.2e}")

        # -------------------------------------------------------------- PART B
        x, y = make_data(name, a.rows, a.features)
        print(f"\nPART B  OpenMP over the samples | {a.rows} rows, {a.features} features, {a.iterations} iterations")
        T1 = f = ref_w = None
        c_times = {}
        for p in threads:
            total, region, serial, model = median_run(a.reps, cls, x, y, a.iterations, approach="c", n_threads=p)
            c_times[p] = total
            if p == 1:
                parallel = region - serial
                T1, f, ref_w = total, parallel / total, model.weights
                print(f"step 1: at p = 1 of {total * 1e3:.0f} ms: per-sample loops {parallel * 1e3:.0f} ms ({f:.1%}), "
                      f"weight update {serial * 1e3:.2f} ms, Python glue (to_numpy, copy, init) {(total - region) * 1e3:.0f} ms")
                print(f"        f = {f:.4f}   serial fraction {1 - f:.4f}   Amdahl limit for any number of threads: {1 / (1 - f):.1f}x\n")
                print(f"{'p':>3}{'T_p (ms)':>11}{'S_p':>7}{'E_p':>7}{'Amdahl':>9}{'K-F':>8}{'close':>7}")
            S = T1 / total
            amdahl = 1 / ((1 - f) + f / p)
            kf = (1 / S - 1 / p) / (1 - 1 / p) if p > 1 else float("nan")
            kf_s = f"{kf:>8.3f}" if kf == kf else f"{'-':>8}"
            close = np.allclose(model.weights, ref_w, rtol=1e-9, atol=1e-12)
            print(f"{p:>3}{total * 1e3:>11.1f}{S:>7.2f}{S / p:>7.2f}{amdahl:>9.2f}{kf_s}{close!s:>7}")

        # -------------------------------------------------------------- PART C
        if threadpool_limits is not None:
            print(f"\nPART C  same data, NumPy with p BLAS threads against the OpenMP kernel with p threads")
            print(f"{'p':>3}{'numpy (ms)':>12}{'numpy S':>9}{'C (ms)':>10}{'C S':>7}{'numpy / C':>11}")
            tn1 = None
            for p in threads:
                with blas(p):
                    tn, _, _, _ = median_run(a.reps, cls, x, y, a.iterations, approach="numpy")
                tn1 = tn1 or tn
                print(f"{p:>3}{tn * 1e3:>12.1f}{tn1 / tn:>9.2f}{c_times[p] * 1e3:>10.1f}{c_times[1] / c_times[p]:>7.2f}{tn / c_times[p]:>11.2f}")

    print("\nIf S_p follows 'Amdahl', the serial part explains the loss. K-F constant over p -> serial part; "
          "K-F growing with p -> overhead, load imbalance or memory bandwidth.")


if __name__ == "__main__":
    main()
