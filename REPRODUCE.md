# Reproducing the paper

## Inputs and environment

The included score arrays and maps support the CPU checks. To run forecasts, download the weights and ancillary files listed in the [README](README.md#weights-and-ancillary-data). From the project root, set `DL` to the directory containing those downloads and run these commands in a fresh checkout.

```bash
unzip "$DL/AFNO_BOB-v2.0-models.zip" 'results/models/*.pth' -x '*ConvLSTM*'
unzip "$DL/AFNO_BOB-v2.0-ancillary-data.zip"
mkdir -p data/mean E02/results/models
cp -R data/1993_2020/mean/. data/mean/
unzip -j "$DL/AFNO_ConvLSTM_and_maps.zip" 'revision_code/diagnostics/convlstm/ConvLSTM_BoB_Surf_E02.pth' -d E02/results/models
```

Use scripts/prepare_data.py --help for GLORYS, ERA5 and OSTIA preparation. Set up Copernicus and ECMWF access in your own environment. Use the supplied normalization statistics for 1993–2018. The expected inputs are

- data/ocean.nc, data/atm.nc and data/mean/ for 1993–2020
- data/2021_2025/ocean_2021_2025.nc and data/2021_2025/atm_2021_2025.nc
- data/ostia_2020.nc and data/argo/ for the observational comparisons
- data/Tigge_{Jan,Apr,Jun,Oct}_2020_ens.grib and processed members in data/tigge_ensemble/
- Seasonal EOF files in data/eof_perturbations/

For each session start at the archive root.

```bash
export R="$PWD/analysis/revision_code/multistart"
export W="$PWD/analysis/revision_code/diagnostics"
export EXTRA_OCEAN="$PWD/data/2021_2025/ocean_2021_2025.nc"
export MEAN_DIR="$PWD/data/mean"
export PYTHONPATH="$PWD:$PWD/src:$PWD/src/visualization:$R"
export MPLBACKEND=Agg
mkdir -p results/models results/figures results/experiments/logs logs
```

## Deterministic comparisons

The training entry points in src/training/scripts/ are train_afno.py, train_FNO.py, train_TFNO.py and train_UNO.py. Use the corresponding _multistep.py for rollout training. Each defaults to the configuration in README.md. For AFNO RT the training schedule was 100 epochs followed by 150 from the selected checkpoint. Use train_convlstm.py for the 200-epoch MAE baseline. Training writes checkpoints and logs, so use a fresh project copy when training.

```bash
python src/training/scripts/train_afno_multistep.py --opt.epochs 100
python src/training/scripts/train_afno_multistep.py --results.resume_checkpoint results/models/checkpoint_AFNO_BoB_Surf_E14.pth --opt.epochs 150
```

For evaluation use the matching src/inference/run_metrics.py (AFNO) or run_metrics_fno.py, run_metrics_tfno.py, run_metrics_uno.py and run_metrics_convlstm.py. Use the configuration name, model name and checkpoint for each run. The 1,711 days include the verifying days needed by the 1,703 additional starts.

```bash
extra=(--extra_data_dir data/2021_2025 --extra_num_days 1711 --combined_output)
python src/inference/run_metrics.py --config_file afno_bob_surf_e14.yaml --name AFNO_BoB_Surf_E14 --model_path results/models/AFNO_BoB_Surf_E14.pth "${extra[@]}"
python src/inference/run_metrics_convlstm.py "${extra[@]}" --output_dir "$W/convlstm"
```

For per-start operator errors run src/analysis/compute_rmse_histograms.py for each model with --model_type, --model_name, --config_file, --model_path, --extra_data_dir data/2021_2025 and --extra_num_days 1703. These scripts count starts directly. Copy the resulting rmse_histograms.npz files to analysis/uncertainty/inputs/results/<model name>/.

For regional statistics and the persistence and land-feedback runs, execute the following after supplying the gridded data and weights. The cache can be large. Use a fresh copy for new forecasts.

```bash
python "$W/cache.py"
python "$W/run.py" P AFNO14 L1 L2 AFNO13 FNO03 FNO04 TFNO03 TFNO04 UNO03 UNO04
python "$W/stats.py" maps
python "$W/curves.py"
python "$W/convlstm/summary.py"
```

## Figure and table index

Paths in this section are relative to the root. D denotes analysis/revision_code/diagnostics, M denotes analysis/revision_code/multistart and A denotes analysis/revision_code.

| Item | Source or calculation |
|---|---|
| Tables 1–2 | Dataset descriptions, nine configurations, parameter counts and training records |
| Table 3 | D/curves.py and D/convlstm/summary.py, with archived curves.csv and comparison.csv |
| Table 4 | D/skill.py |
| Table 5, S1 Table | analysis/uncertainty/bootstrap.py, 10,000 paired block samples |
| Table 6 | src/inference/run_seasonal_metrics_table.py with AFNO RT and the later data period |
| Table 7 | analysis/grid_check/grid_check.py, 357 AFNO 1T starts at five grid sizes |
| Table 8 | reproduction/table8/ and scripts/paper_checks.py |
| Tables 9–11, Fig 21 | M/report.py using by_start.csv, climatology and initial counts |
| Fig 1 | A/study_map.py, with Natural Earth map layers |
| Fig 2 | Author-drawn schematic, no generating program |
| Figs 3, 5 and S1–S3 | D/figures.py from within D |
| Fig 4 | src/analysis/compute_error_histograms.py with AFNO RT and 1,703 additional starts |
| Figs 6–7 | src/visualization/plot_seasonal_forecast.py and plot_seasonal_uvssh.py on 15 January, April, July and October 2020 |
| Figs 8–11 | A/plot_forecast_evolution.py, with --init_date DD-MM-YYYY on the 15th of the same four months in 2023, --extra_data_dir data/2021_2025 and --style error_bg |
| Figs 12–15 | A/plot_ensemble_pdf_validation.py and the four 2020 Argo windows |
| Figs 16–19 | A/plot_ensemble_glorys_timeseries.py, six sites and seed 42. Each member is interpolated before calculating spread. |
| Fig 20 | A/plot_conservation_laws.py with AFNO RT |
| Timing | A/timing.py, synchronized forward passes |
| Additional forcing tests | D/shift.py, D/controls.py and D/forcing_analysis.py |

## Ensemble forecasts

Generate 2020 TIGGE inputs with src/data_pipeline/download_tigge.py --dates 14-01-2020,14-04-2020,14-06-2020,14-10-2020 --ensemble and process each GRIB with src/data_pipeline/prepare_tigge_ensemble.py. Run scripts/download_argo.py for the observation dates. Use the archived EOF files or follow reproduction/README.md. In a fresh copy run

```bash
bash analysis/revision_code/reproduce.sh "$PWD/analysis"
mkdir -p "$R/raw" "$R/forcing" "$R/results/ensemble"
python "$R/fetch.py"
for year in 2020 2021 2022 2023 2024; do python "$R/generate.py" "$year"; done
python "$R/forcing.py"
python "$R/reference.py"
python "$R/climate.py"
python "$R/ensemble_ready.py"
python "$R/ocean.py"
python "$R/summarize.py"
python "$R/report.py"
```

Run bash scripts/figures.sh after the input data and four 2020 case forecasts are available.

The 20-date experiment checks five ensemble designs. Inference skips completed per-case files. The joint/ directory under analysis contains the four-date initial-state and balance checks. For an independent replay set AFNO_ROOT to the project root and run bash analysis/joint/reproduce.sh. For the accumulation timing comparison, D/shift.py uses the generated states and forcing. D/controls.py uses the January and October 2020 member forecasts. The reference rows for D/forcing_analysis.py are the joint rows in M/results/by_start.csv, also supplied as D/original_joint.csv.


### Tracer ranges for Table 11

The 50,000 rows of member_ranges.csv.gz give minimum and maximum SST and SSS across GLORYS ocean cells for each member, date, experiment and lead (including initialization). Run python range_table.py from the multistart directory to check the recorded forecast extrema and reproduce Table 11. The SST check uses 15–35 °C. The low and high salinity checks use zero and the full-precision training maximum stored in bounds.npz (hi[1], about 36.43 psu). Exceeding the training range alone does not establish physical impossibility. Each member can contribute to multiple rows. The original flagged_members field in results/by_start.csv records SST excursions or negative SSS only. All members remain in the skill calculations.

To regenerate the extrema after preparing the 20 dates and initial states, run the following from the configured model root. Use a fresh output directory for a new replay.

    python "$R/member_ranges.py" --out "$R/ranges"
    python -c 'import os,pandas as pd; from pathlib import Path; d=Path(os.environ["R"]); files=sorted((d/"ranges").glob("*.csv")); assert len(files)==100; pd.concat([pd.read_csv(f,float_precision="round_trip") for f in files],ignore_index=True).to_csv(d/"member_ranges.csv.gz",index=False)'
    python "$R/report.py"

## Reproduction boundaries

The short rollout comparison, Table 8 and the construction of the EOF basis have their own spatial domains. See [reproduction/README.md](reproduction/README.md). The CPU checks use archived errors. Running them does not train a model or download any source fields.
