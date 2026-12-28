#!/bin/bash
set -eu
export R=$(dirname "$(realpath "$0")")
cd "$AFNO_ROOT"
export PYTHONPATH=$PWD:$PWD/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3

P=python
for step in bounds prepare screen balance; do "$P" -u "$R/$step.py" > "$R/$step.log";done
test "$(grep -c 'above historical max 0' "$R/balance.log")" = 4
bash "$R/launch.sh" > "$R/run.log"
for step in forecast_check baseline; do "$P" -u "$R/$step.py" > "$R/$step.log";done
cd "$R"
"$P" summary.py > summary.txt
