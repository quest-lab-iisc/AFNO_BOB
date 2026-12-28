#!/usr/bin/env bash
# Render paper figures that require forecasts and external observations.
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/src:$PWD/src/visualization"
export MPLBACKEND=Agg
A=analysis/revision_code
E=results/AFNO_BoB_Surf_E14
p=results/models/AFNO_BoB_Surf_E14.pth
mkdir -p results/figures
python "$A/study_map.py"
python src/analysis/compute_error_histograms.py --model_type afno --model_name AFNO_BoB_Surf_E14 --config_file afno_bob_surf_e14.yaml --model_path "$p" --extra_data_dir data/2021_2025 --extra_num_days 1703 --pdf
for plot in forecast uvssh; do
 python src/visualization/plot_seasonal_$plot.py --model_path "$p" --dates 15-01-2020,15-04-2020,15-07-2020,15-10-2020 --output "results/figures/seasonal_$plot"
done
for m in 01 04 07 10; do
 python "$A/plot_forecast_evolution.py" --model_path "$p" --init_date "15-$m-2023" --lead_days 3,5,7,9 --style error_bg --extra_data_dir data/2021_2025 --output "results/figures/rollout_$m"
done
common=(--jan_dir "$E/ensemble_ic_Jan_14012020" --apr_dir "$E/ensemble_ic_Apr_14042020" --jun_dir "$E/ensemble_ic_Jun_14062020" --oct_dir "$E/ensemble_ic_Oct_14102020" --mean_dir data/mean --ocean_file data/ocean.nc)
python "$A/plot_ensemble_pdf_validation.py" "${common[@]}" --argo_jan data/argo/jan2020 --argo_apr data/argo/apr2020 --argo_jun data/argo/jun2020 --argo_oct data/argo/oct2020 --output results/figures/argo
python "$A/plot_ensemble_glorys_timeseries.py" "${common[@]}" --ostia_file data/ostia_2020.nc --seed 42 --dpi 225 --output results/figures/series
python "$A/plot_conservation_laws.py" --model_path "$p" --output results/figures/physical_consistency
