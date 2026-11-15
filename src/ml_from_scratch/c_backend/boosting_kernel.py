"""Python side of ``kernel/ensemble/exact_split.c`` (the split search of the XGBoost trees)."""
import ctypes
import os
import sys
from pathlib import Path

import numpy as np

_LIBRARY = None


def load_library() -> ctypes.CDLL:
    """Load ``c_backend/src/boost.so`` (built by ``build.sh``). ``ML_FROM_SCRATCH_BOOST_LIB`` can change the path."""
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY

    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    default = Path(__file__).resolve().parent / "src" / f"boost{suffix}"
    path = Path(os.environ.get("ML_FROM_SCRATCH_BOOST_LIB", default))
    if not path.exists():
        raise FileNotFoundError(f"{path} was not found. Build it first: sh src/ml_from_scratch/c_backend/build.sh")

    lib = ctypes.CDLL(str(path))
    f64_1d = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
    f64_2d = np.ctypeslib.ndpointer(np.float64, ndim=2, flags="C_CONTIGUOUS")
    f64_out = np.ctypeslib.ndpointer(np.float64, ndim=1, flags=("C_CONTIGUOUS", "WRITEABLE"))
    i32_1d = np.ctypeslib.ndpointer(np.int32, ndim=1, flags="C_CONTIGUOUS")
    lib.exact_best_splits.argtypes = [f64_2d, ctypes.c_int, f64_1d, f64_1d, i32_1d, ctypes.c_int, i32_1d, ctypes.c_int,
                                      ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                      ctypes.c_int, ctypes.c_int64, f64_out, f64_out]
    lib.exact_best_splits.restype = None
    lib.exact_split_seconds.argtypes = []
    lib.exact_split_seconds.restype = ctypes.c_double
    lib.reset_exact_split_seconds.argtypes = []
    lib.reset_exact_split_seconds.restype = None
    _LIBRARY = lib
    return lib


def exact_best_splits(x: np.ndarray, g: np.ndarray, h: np.ndarray, rows: np.ndarray, features: np.ndarray,
                      reg_lambda: float, gamma: float, min_child_weight: float, n_threads: int = 1,
                      min_parallel_work: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    """
    Best cut of every candidate feature for the rows of one node.

    :param x: All the training rows, shape (n_samples, n_features), C order.
    :param g: First derivative of the loss for every row.
    :param h: Second derivative of the loss for every row.
    :param rows: Row numbers of the node (int32).
    :param features: Candidate features (int32).
    :returns: ``(gains, thresholds)``, one value per candidate feature. A gain of -1e300 means "no cut possible".
    """
    gains = np.empty(len(features), dtype=np.float64)
    thresholds = np.empty(len(features), dtype=np.float64)
    load_library().exact_best_splits(x, x.shape[1], g, h, rows, len(rows), features, len(features),
                                     reg_lambda, gamma, min_child_weight, n_threads, min_parallel_work,
                                     gains, thresholds)
    return gains, thresholds
