set -eu
cd "$AFNO_ROOT"
export R=$(dirname "$(realpath "$0")")
export PYTHONPATH=$PWD:$PWD/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
P=python
$P -u "$R/run.py"
for m in Jan Apr Jun Oct; do
 $P -u src/inference/run_ensemble_verification.py --config_file afno_bob_surf_e14.yaml --ensemble_dir "$R/$m" --mean_dir data/mean --output_dir "$R/$m/verification" > "$R/$m/verification.log"
 echo "Verified $m"
done
