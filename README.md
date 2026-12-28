# AFNO_BOB v3.0 — Bay of Bengal surface ocean forecasts

Code for **Adaptive Fourier neural operators for ensemble forecasting of the Bay of Bengal surface ocean**. Run commands from this directory. The paper uses 2019 validation starts and 2,060 deterministic forecast starts in 2020–2025. Its ensemble experiments cover 20 starts in 2020–2024.

## Reproduce results from supplied scores

Use a writable copy. The following commands regenerate analysis files and plots in that copy. They do not download data, train networks or require a GPU.

```bash
python -m pip install numpy pandas scipy matplotlib Pillow==13.0.0
bash scripts/reproduce.sh
```

Start with analysis/revision_code/diagnostics/comparison.csv for mean scores and skill.csv for skill relative to persistence. The paired intervals are in analysis/uncertainty/paired_rmse.csv. The ensemble tables are written to analysis/revision_code/multistart/Table9.tex through Table11.tex.

## Weights and ancillary data

The [public Dropbox folder](https://www.dropbox.com/scl/fo/wyumtkxabjn8ixbid0s8p/ALOTXIX5SQKfXVHFgXyK3XE?rlkey=083hvwkma5atozlhku2beir80&dl=0) contains the following downloads. Verify all five with `sha256sum -c SHA256SUMS.txt` in the download directory or use `shasum -a 256 -c SHA256SUMS.txt` on macOS.

| Archive | Use |
|---|---|
| `AFNO_ConvLSTM_and_maps.zip` | ConvLSTM E02 weights at epoch 193 and spatial RMSE fields for S2 Fig |
| `AFNO_BOB-v2.0-models.zip` | Eight neural operator models and five rollout-length experiments. Use E02 from the companion archive for the revised ConvLSTM comparison. |
| `AFNO_BOB-v2.0-ancillary-data.zip` | Normalization statistics and seasonal EOFs |
| `AFNO_BOB-v2.0-checkpoints.zip` | Original training checkpoints with optimizer and scheduler state |
| `AFNO_BOB-v2.0-results.zip` | Original evaluation outputs and training histories |

See [input setup](REPRODUCE.md#inputs-and-environment) for the model paths. The spatial RMSE fields are already included in this repository for offline plotting. Readers using the journal supplement can extract the companion archive alongside `S1_File.zip`, merging `revision_code/`, and run `sha256sum -c SHA256_COMPANION.txt`.

## Train or evaluate the models

Use Python 3.12 and a matching CUDA installation for GPU runs. Install `requirements.txt` in a fresh environment. The paper used PyTorch 2.6.0 with CUDA 12.4. The original dependency list in `requirements-paper.txt` records the study environment for reproducibility. It includes older packages with known security advisories.

Load checkpoints only from trusted sources. Verify the downloaded archives against the release checksums before extraction. Some training and evaluation scripts deserialize Python objects as part of loading the models.

For full experiments, provide the external data and checkpoints described in [REPRODUCE.md](REPRODUCE.md).

| Model | Single-step configuration | Three-step configuration |
|---|---|---|
| AFNO | afno_bob_surf_e13.yaml | afno_bob_surf_e14.yaml |
| FNO | fno_bob_surf_e03.yaml | fno_bob_surf_e04.yaml |
| TFNO | tfno_bob_surf_e03.yaml | tfno_bob_surf_e04.yaml |
| U-NO | uno_bob_surf_e03.yaml | uno_bob_surf_e04.yaml |
| ConvLSTM | convlstm_bob_e02.yaml | — |

The identifiers match the evaluated weights. All nine configurations use the full 224 × 224 model grid. ConvLSTM uses MAE and resets the recurrent state for each one-step forecast. The scores use the common GLORYS ocean grid.

## Compatibility checks

For the published numerical comparison, use PyTorch 2.6.0 with CUDA 12.4. We also tested PyTorch 2.10.0 with CUDA 12.6 on an RTX A6000. All nine configurations completed nine-day rollouts for 68 monthly starts from January 2020 through August 2025. All 45 mean RMSEs agreed at three decimal places on this sample. Individual forecasts differed, with the largest salinity RMSE difference of 0.0045 psu for ConvLSTM at day nine. These checks covered inference and a resumed optimizer step for each model. Full training used the original environment.

Run `PYTHONPATH=src python -m pytest -q tests` to check strict parameter loading when neuraloperator adds configuration metadata to a checkpoint.

## Where to look

- **config/** contains the nine model settings. **src/** contains the shared data pipeline, architectures, training, inference, verification and plotting functions.
- **analysis/** contains the paper analyses and compact numerical inputs. [REPRODUCE.md](REPRODUCE.md) maps figures and tables to scripts.
- **reproduction/** isolates the specialized procedures used for the rollout-length check, the Table 8 sensitivity study and the seasonal EOF bases. These procedures do not change the nine benchmark configurations.
- **scripts/** contains data preparation and the offline verification entry point.

See LICENSE for the code license. The original data providers set their own access and reuse conditions.

## Citation

If you use this code or the trained models, please cite the paper and the Zenodo archive of this repository (see `CITATION.cff`).

## Funding

This work was supported by the Ministry of Earth Sciences (MoES), Government of India, through grant MoES/36/OOIS/Extra/84/2022.

## Contact

Deepak N. Subramani, Department of Computational and Data Sciences, Indian Institute of Science, Bengaluru 560012, India (deepakns@iisc.ac.in).
