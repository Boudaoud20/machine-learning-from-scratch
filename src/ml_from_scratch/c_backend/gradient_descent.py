"""Python side of the C gradient-descent kernel (``kernel/regression/gradient_descent.c``).

Loads ``src/gd.so`` once, declares the types of every C function (ctypes needs them), and offers
``gd_fit`` which trains a linear or logistic model in C with OpenMP.
"""
import ctypes
import os
import sys
from pathlib import Path

import numpy as np

_LIBRARY = None


def load_library() -> ctypes.CDLL:
    """Load ``c_backend/src/gd.so`` (built by ``c_backend/build.sh``). ``ML_FROM_SCRATCH_GD_LIB`` overrides the path."""
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY

    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    default = Path(__file__).resolve().parent / "src" / f"gd{suffix}"
    path = Path(os.environ.get("ML_FROM_SCRATCH_GD_LIB", default))
    if not path.exists():
        raise FileNotFoundError(f"{path} was not found. Build it first: bash src/ml_from_scratch/c_backend/build.sh")

    lib = ctypes.CDLL(str(path))                       # CDLL: the GIL is released during the C call
    f64_1d = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
    f64_2d = np.ctypeslib.ndpointer(np.float64, ndim=2, flags="C_CONTIGUOUS")
    writable_1d = np.ctypeslib.ndpointer(np.float64, ndim=1, flags=("C_CONTIGUOUS", "WRITEABLE"))
    lib.gd_fit.argtypes = [f64_2d, f64_1d, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int,
                           ctypes.c_int, ctypes.c_int, writable_1d, writable_1d]
    lib.gd_fit.restype = None
    for name in ("gd_region_seconds", "gd_serial_seconds"):
        getattr(lib, name).argtypes = []
        getattr(lib, name).restype = ctypes.c_double
    lib.gd_reset_timers.argtypes = []
    lib.gd_reset_timers.restype = None

    _LIBRARY = lib
    return lib


def gd_fit(x: np.ndarray, y: np.ndarray, weights: np.ndarray, bias: float, learning_rate: float,
           iteration_count: int, n_threads: int, logistic: bool):
    """
    Train in C. ``x`` has shape (n_samples, n_features).

    :returns: ``(weights, bias)`` after ``iteration_count`` gradient descent steps, starting from the given values.
    """
    lib = load_library()
    x_c = np.ascontiguousarray(x, dtype=np.float64)           # one copy if x is stored column by column
    y_c = np.ascontiguousarray(y, dtype=np.float64)
    w = np.array(weights, dtype=np.float64, copy=True)
    b = np.array([bias], dtype=np.float64)
    lib.gd_fit(x_c, y_c, x_c.shape[0], x_c.shape[1], float(learning_rate), int(iteration_count),
               int(n_threads), int(logistic), w, b)
    return w, float(b[0])
