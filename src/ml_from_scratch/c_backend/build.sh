#!/usr/bin/env bash
# Builds the C kernels: src/dt.so (decision tree), src/gd.so (linear and logistic regression) and
# src/par.so (the OpenMP loop used by the ensembles), src/boost.so (split search of XGBoost) and
# src/gs.so (grid search of linear and logistic regression).
#   Linux  : sh build.sh   (or bash build.sh)
#   macOS  : brew install libomp, then replace the gcc line by
#            clang -O2 -Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include -L$(brew --prefix libomp)/lib -lomp -shared -fPIC <files> -o src/dt.dylib
#   Windows: gcc -O2 -fopenmp -shared <files> -o src/dt.dll   (MinGW-w64)
set -eu
cd "$(dirname "$0")"
gcc -O2 -Wall -fopenmp -shared -fPIC \
    kernel/decision_tree/information_gain.c \
    kernel/decision_tree/tree_kernel.c \
    -o src/dt.so -lm
echo "built $(pwd)/src/dt.so"
gcc -O3 -Wall -fopenmp -shared -fPIC \
    kernel/regression/gradient_descent.c \
    -o src/gd.so -lm
echo "built $(pwd)/src/gd.so"
gcc -O2 -Wall -fopenmp -shared -fPIC \
    kernel/ensemble/parallel_loop.c \
    -o src/par.so
echo "built $(pwd)/src/par.so"
gcc -O2 -Wall -fopenmp -shared -fPIC \
    kernel/ensemble/exact_split.c \
    -o src/boost.so -lm
echo "built $(pwd)/src/boost.so"
gcc -O3 -Wall -fopenmp -shared -fPIC \
    kernel/optimization/grid_search.c \
    -o src/gs.so -lm
echo "built $(pwd)/src/gs.so"
