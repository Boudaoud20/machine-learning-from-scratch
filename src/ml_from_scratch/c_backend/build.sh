#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
output_dir="$script_dir/src"
compiler=${CC:-cc}

mkdir -p "$output_dir"
"$compiler" -std=c11 -O3 -fPIC -shared -fopenmp \
    "$script_dir/kernel/decision_tree/information_gain.c" \
    "$script_dir/kernel/decision_tree/tree_kernel.c" \
    -lm -o "$output_dir/dt.so"
