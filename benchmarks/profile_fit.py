"""Where does the time of DecisionTreeClassifier(approach="c_fast").fit go?   (1 thread, no parallelism)

Splits the fit into: encoding (pd.factorize of every column), the feature loop in C (the only part OpenMP
parallelizes in Part 1), and everything else (Python/NumPy work per node). The share of the feature loop is the
parallel fraction f of Amdahl's law.

    python benchmarks/profile_fit.py --rows 500000
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from part_by_part import load_data
from ml_from_scratch.supervised.classification import decision_tree as dt

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=500000)
ap.add_argument("--max-depth", type=int, default=20)
a = ap.parse_args()

x, y = load_data("synthetic", a.rows, 1)
model = dt.DecisionTreeClassifier(max_depth=a.max_depth, approach="c_fast", n_threads=1)
model.fit(x.iloc[:5000], y.iloc[:5000])                      # warm-up

t0 = time.perf_counter()
for name in x.columns:                                      # the encoding step of fit, timed on its own
    pd.factorize(x[name])
t_encode = time.perf_counter() - t0

model._lib.reset_parallel_seconds()
nodes = [0]
original = model._build_fast
def counting(*args, **kwargs):
    nodes[0] += 1
    return original(*args, **kwargs)
model._build_fast = counting
t0 = time.perf_counter()
model.fit(x, y)
total = time.perf_counter() - t0
loop = model._lib.get_parallel_seconds()
rest = total - t_encode - loop

print(f"{a.rows:,} rows x {x.shape[1]} features | fit total {total:.2f} s | tree nodes visited: {nodes[0]:,}")
print(f"  encoding all columns (pd.factorize)    : {t_encode:7.2f} s  ({t_encode / total:4.0%})")
print(f"  feature loop in C = parallel part (f)  : {loop:7.2f} s  ({loop / total:4.0%})")
print(f"  other Python/NumPy work                : {rest:7.2f} s  ({rest / total:4.0%})   ~{rest / nodes[0] * 1e6:.0f} us per node")
print(f"  Amdahl limit with the feature loop only: {1 / (1 - loop / total):.2f}x")
