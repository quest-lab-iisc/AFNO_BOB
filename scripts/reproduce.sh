#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1
python scripts/paper_checks.py
python analysis/uncertainty/bootstrap.py
python analysis/joint/tables.py
python analysis/revision_code/multistart/report.py
cd analysis/revision_code/diagnostics
python convlstm/summary.py
python skill.py
python tables.py
python forcing_analysis.py
python verify.py
python figures.py
