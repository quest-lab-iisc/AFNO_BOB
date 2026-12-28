#!/usr/bin/env bash
# Run from the configured repository root with the analysis directory as argument.
set -eu
r=$(cd "$1" && pwd)
export PYTHONPATH="$PWD:$PWD/src:$PWD/src/visualization"
cfg=afno_bob_surf_e14.yaml
b=results/AFNO_BoB_Surf_E14
for spec in Jan01 Apr04 Jun06 Oct10; do
  m=${spec:0:3}
  for mode in full half era5; do
    forcing=(--tigge_dir data/tigge_ensemble --month "$m")
    scale=1.0
    case $mode in
      full) dest="$b/ensemble_ic_${m}_14${spec:3}2020";;
      half) dest="$b/half_amplitude/$m"; scale=0.5;;
      era5) [[ $m == Jan || $m == Oct ]] || continue
            dest="$b/era5_matched/$m"; forcing=();;
    esac
    if [[ ! -f "$dest/ensemble_predictions.npy" ]]; then
      python src/inference/run_ensemble_inference_ic.py --config_file "$cfg" --model_path results/models/AFNO_BoB_Surf_E14.pth --input_date "14-${spec:3}-2020" --n_members 50 --seed 42 --eof_dir data/eof_perturbations "${forcing[@]}" --device cuda:0 --ic_scale "$scale" --output_dir "$dest"
    fi
    python src/inference/run_ensemble_verification.py --config_file "$cfg" --ensemble_dir "$dest" --output_dir "$dest/verification"
  done
done
python "$r/revision_code/check_intervals.py"
python "$r/revision_code/check_screens.py"
