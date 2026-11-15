"""Run independent tasks one after another, with Python threads, or with an OpenMP loop written in C.

Used by the ensembles (bagging, random forest, voting, stacking): training the models of an ensemble are independent
jobs, so they can run at the same time.
"""
import ctypes
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_LIBRARY = None
_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_int)         # a function with one int, returns nothing


def load_library() -> ctypes.CDLL:
    """Load ``c_backend/src/par.so`` (built by ``c_backend/build.sh``). ``ML_FROM_SCRATCH_PAR_LIB`` overrides the path."""
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY

    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    default = Path(__file__).resolve().parent / "src" / f"par{suffix}"
    path = Path(os.environ.get("ML_FROM_SCRATCH_PAR_LIB", default))
    if not path.exists():
        raise FileNotFoundError(f"{path} was not found. Build it first: sh src/ml_from_scratch/c_backend/build.sh")

    lib = ctypes.CDLL(str(path))                          # CDLL: the GIL is released while the C loop runs
    lib.train_tasks.argtypes = [ctypes.c_int, ctypes.c_int, _CALLBACK]
    lib.train_tasks.restype = None
    _LIBRARY = lib
    return lib


def run_tasks(task, n_tasks: int, n_threads: int = 1, approach: str = "python") -> None:
    """
    Call task(0), task(1) ... task(n_tasks - 1).

    The task must write only to its own slot (for example models[i] = ...), because several tasks can run at the same time.

    :param task: A function that takes the task number.
    :type task: callable

    :param n_tasks: How many tasks to run.
    :type n_tasks: int

    :param n_threads: Number of threads (not used by "python").
    :type n_threads: int

    :param approach: "python" (a plain loop), "threads" (Python threads) or "c" (OpenMP loop in C).
    :type approach: str

    :raises ValueError: If n_threads is smaller than 1 or the approach is unknown.
    :raises FileNotFoundError: If the approach is "c" and the library was not built.
    """
    if n_threads < 1:
        raise ValueError("n_threads must be at least 1.")

    if approach == "python":
        for i in range(n_tasks):
            task(i)

    elif approach == "threads":
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            list(pool.map(task, range(n_tasks)))          # list() raises the error of a task here

    elif approach == "c":
        errors = [None] * n_tasks

        def safe_task(i: int) -> None:
            # an error cannot go through C, we keep it and raise it after the loop
            try:
                task(i)
            except BaseException as error:
                errors[i] = error

        callback = _CALLBACK(safe_task)                   # keep this variable alive until the C call ends
        load_library().train_tasks(n_tasks, n_threads, callback)
        for error in errors:
            if error is not None:
                raise error

    else:
        raise ValueError('approach must be "python", "threads" or "c".')
