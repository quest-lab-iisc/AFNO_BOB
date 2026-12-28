# Reproducing the sensitivity studies and EOF basis

These three calculations are independent of the nine training and inference configurations under config/. Use the environment and input layout described in the project guide.

## Rollout length

The five 15-epoch runs compare one to five rollout steps. Their data transform applies the original 20-row northern exclusion to the ocean inputs and targets. Verification uses the same spatial support as the short-run study. The one-step checkpoint selection uses 2019 starts including the pair ending on 1 January 2020. The nine-day verification uses 356 starts and targets entirely in 2019.

From the project root run python reproduction/rollout/verify.py with AFNO_Ablation_rs1 through rs5 weights in results/models/ and the corresponding training histories in results/experiments/logs/. It writes daily.csv and summary.csv beside the script. Reference values are under analysis/validation2019/. To train these configurations use python reproduction/rollout/train.py --rollout_steps 3, substituting each integer from 1 through 5.

## Table 8

The one-factor study has a dedicated architecture and preprocessing implementation in table8/. Its spatial filtering applies to this study only. The nine reported scores are in results_ablation.txt. Run scripts/paper_checks.py from the project root to extract the one-day SST errors without training.

For the model code, change to reproduction/table8/ and set PYTHONPATH to that directory. Provide data/ocean.nc, data/atm.nc, data/mean/ and a writable saved_models/ directory. The training and evaluation entry points are scripts/run_afno.py and scripts/run_metrics.py. Use cfg/temp_afno.yaml as the baseline. The two patch variants change data.patch_size to [16,16] or [4,4]. The two depth variants change afno2d.n_blocks to 4 or 2. The two threshold variants use afno2d.sparsity_threshold of 0.1 or 0.0001. The two width variants use 384 or 192 for data.emd_dim, afno2d.hidden_size and the MLP input and output dimensions, with four times this width for the hidden layer. The archived score log records the original filenames. Use matching weights when repeating inference.

## Seasonal EOFs

Run the following once from the project root to regenerate the basis for the full- and half-amplitude perturbations.

```bash
python reproduction/eof/compute_ocean_eofs.py --data_dir data --mean_dir data/mean --output_dir data/eof_perturbations
```

The original seasonal basis uses zero anomalies in the northern 20 model rows. This limits the perturbations in the EOF experiments. It does not change the benchmark model loss or suppress the forecast output. The screened joint design constructs its initial states separately from historical fields.
