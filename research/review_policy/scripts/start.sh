#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
export G6_PROJECT_ROOT="$root"
if [[ -z "${G6_MAIN_PYTHON:-}" ]]; then
    if [[ -x "$HOME/g6/envs/main/bin/python" ]]; then
        export G6_MAIN_PYTHON="$HOME/g6/envs/main/bin/python"
    else
        export G6_MAIN_PYTHON=python3
    fi
fi
export G6_RUN_ROOT="${G6_RUN_ROOT:-$HOME/g6/runs/baseline}"
export G6_V5_PYTHON="${G6_V5_PYTHON:-$HOME/g6/envs/v5/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
if [ "$#" -eq 0 ]; then set -- check; fi
if [ "$1" = e9 ] || [ "$1" = e10 ]; then
    stage="$1"
    shift
    export PYTHONHASHSEED=307
    export PYTHONPATH="$root/experiments${PYTHONPATH:+:$PYTHONPATH}"
    exec "${G6_MAIN_PYTHON:-$HOME/g6/envs/main/bin/python}" -u -B -m "$stage.runner" "$@"
fi
if [ "$1" = e7 ] || [ "$1" = e8 ]; then export PYTHONHASHSEED=307; fi
exec "${G6_MAIN_PYTHON:-$HOME/g6/envs/main/bin/python}" -u -B "$root/scripts/control.py" "$@"
