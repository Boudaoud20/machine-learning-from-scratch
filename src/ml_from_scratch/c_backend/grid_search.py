"""Python side of the C grid search kernel (``kernel/optimization/grid_search.c``).

Loads ``src/gs.so`` once, declares the types of the C function (ctypes needs them), and offers ``gd_grid_scores``
which trains and scores every (candidate, fold) pair of a linear or logistic regression in C with OpenMP.
"""
import ctypes
import os
import sys
from pathlib import Path

import numpy as np

_LIBRARY = None
METRIC_CODES = {"mse": 0, "rmse": 1, "mae": 2, "accuracy": 3}


def load_library() -> ctypes.CDLL:
    """Load ``c_backend/src/gs.so`` (built by ``c_backend/build.sh``). ``ML_FROM_SCRATCH_GS_LIB`` overrides the path."""
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY

    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    default = Path(__file__).resolve().parent / "src" / f"gs{suffix}"
    path = Path(os.environ.get("ML_FROM_SCRATCH_GS_LIB", default))
    if not path.exists():
        raise FileNotFoundError(f"{path} was not found. Build it first: sh src/ml_from_scratch/c_backend/build.sh")

    lib = ctypes.CDLL(str(path))                       # CDLL: the GIL is released during the C call
    f64_1d = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
    f64_2d = np.ctypeslib.ndpointer(np.float64, ndim=2, flags="C_CONTIGUOUS")
    i32_1d = np.ctypeslib.ndpointer(np.int32, ndim=1, flags="C_CONTIGUOUS")
    writable_1d = np.ctypeslib.ndpointer(np.float64, ndim=1, flags=("C_CONTIGUOUS", "WRITEABLE"))
    lib.gs_gd_grid.argtypes = [f64_2d, f64_1d, ctypes.c_int, ctypes.c_int, i32_1d, ctypes.c_int, ctypes.c_int,
                               f64_1d, i32_1d, f64_2d, ctypes.c_int, ctypes.c_int, ctypes.c_int, writable_1d]
    lib.gs_gd_grid.restype = ctypes.c_int

    _LIBRARY = lib
    return lib


def gd_grid_scores(x: np.ndarray, y: np.ndarray, fold_of: np.ndarray, n_folds: int, learning_rates: np.ndarray,
                   iteration_counts: np.ndarray, init: np.ndarray, logistic: bool, metric: str,
                   n_threads: int) -> np.ndarray:
    """
    Train and score every task in C. Task ``t`` is the pair (candidate ``t // n_folds``, fold ``t % n_folds``).

    :param x: Features, shape (n_samples, n_features).
    :param y: Target, shape (n_samples,).
    :param fold_of: The validation fold of every row, shape (n_samples,).
    :param n_folds: Number of folds.
    :param learning_rates: One learning rate per task.
    :param iteration_counts: One iteration count per task.
    :param init: Starting weights then bias of every task, shape (n_tasks, n_features + 1).
    :param logistic: ``True`` for logistic regression (labels are scored), ``False`` for linear regression.
    :param metric: ``"mse"``, ``"rmse"``, ``"mae"`` or ``"accuracy"``.
    :param n_threads: Number of OpenMP threads.

    :returns: The score of every task, shape (n_tasks,).

    :raises MemoryError: If the C code could not allocate its memory.
    """
    lib = load_library()
    x_c = np.ascontiguousarray(x, dtype=np.float64)
    y_c = np.ascontiguousarray(y, dtype=np.float64)
    scores = np.zeros(len(learning_rates), dtype=np.float64)
    status = lib.gs_gd_grid(x_c, y_c, x_c.shape[0], x_c.shape[1], np.ascontiguousarray(fold_of, dtype=np.int32),
                            int(n_folds), len(learning_rates), np.ascontiguousarray(learning_rates, dtype=np.float64),
                            np.ascontiguousarray(iteration_counts, dtype=np.int32),
                            np.ascontiguousarray(init, dtype=np.float64), int(logistic), METRIC_CODES[metric],
                            int(n_threads), scores)
    if status != 0:
        raise MemoryError("The C grid search could not allocate its memory.")
    return scores
