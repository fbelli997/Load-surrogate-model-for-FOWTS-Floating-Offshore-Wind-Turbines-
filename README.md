# Load surrogate model for FOWTs (Floating Offshore Wind Turbines)

A framework for fast prediction of damage equivalent loads (DEL) for floating offshore wind turbines. It contains the code to train the two stages of the surrogate model:

1. **Single-turbine neural network (NN)** — predicts mean + uncertainty (mu, sigma) of DEL for each component (tower, blade, bearing, fairten1/2/3) from turbine-level operating conditions.
2. **Farm-level Gaussian Process (GPR) correction** — corrects the single-turbine NN prediction using farm-level effects (wake interaction, yaw, spacing, etc.), trained on wind-farm simulation data.

All scripts are self-contained: every path is resolved relative to this folder (`training/`), so the repository works standalone after cloning — no external drives or absolute paths required.

## Repository structure

```
training/
├── DEL_sigma_NN_<target>_windDir.py   # Stage 1: trains the NN for one target (bearing/blade/fairten1/2/3/tower)
├── GPR_DEL_windDir.py                 # Stage 2: trains the GPR farm-correction residual model
├── NN_function_farm_predictor_wind_dir.py  # Loads NN checkpoints and runs farm-level predictions (used by GPR_DEL_windDir.py)
├── test_set_uncertainty_accuracy.py   # Uncertainty calibration analysis across held-out layouts
├── validation_farm_script_Total_control.py             # NN+GPR validation on a new farm layout
├── validation_farm_script_Total_control_uncertainty.py # Same, with uncertainty propagation
├── X_features_windDir.csv / Y_targets_windDir.csv               # Stage 1 dataset (single turbine)
├── X_features_farm_wind_dir.csv / Y_targets_farm_wind_dir.csv   # Stage 2 dataset (farm)
└── out/                                # All models, checkpoints, and plots are written/read here
```

## Setup

```bash
pip install -r requirements.txt
```

Run every script from inside this `training/` folder.

## Stage 1 — Train the single-turbine NN models

```bash
python DEL_sigma_NN_bearing_windDir.py
python DEL_sigma_NN_blade_windDir.py
python DEL_sigma_NN_tower_windDir.py
python DEL_sigma_NN_fairten1_windDir.py
python DEL_sigma_NN_fairten2_windDir.py
python DEL_sigma_NN_fairten3_windDir.py
```

Each one trains an MLP with uncertainty heads (mean + log-variance), with grouped train/val split, early stopping, and saves to `out/`:
- `del_<target>_uncertainty_grouped_wind_dir.pt` — model checkpoint + scalers
- `curve_*_<target>_wind_dir.png` — training/validation curves
- `parity_*_<target>_wind_dir.png` — parity plots

The 6 checkpoints in `out/` in this repo were trained with this exact pipeline (early stopping around epoch 100–145, 1σ/2σ coverage close to the 68%/95% targets).

## Stage 2 — Train the farm-level GPR correction

```bash
python GPR_DEL_windDir.py
```

This loads the 6 NN checkpoints from `out/`, generates NN predictions on the farm dataset, and fits a `GaussianProcessRegressor` (ARD RBF + WhiteKernel, 5 optimizer restarts) per target on ~8,500 farm samples.

**This step is computationally expensive** (exact GP fitting scales as O(n³)): on a standard CPU, fitting a single target can take well beyond 10 minutes, and the full run (6 targets × 5 restarts) can take hours. For this reason **the GPR models are not included pretrained in this repository** — run this script yourself (ideally on a machine with a fast BLAS backend, or reduce `n_restarts_optimizer` in `make_gpr_model()` if you need a faster/approximate fit). It saves to `out/`:
- `gpr_residual_<target>_wind_dir.joblib`
- `DEL_recap_NN_vs_GPR_allrows_wind_dir.csv`, `DEL_GPR_validation_summary_wind_dir.csv`, `DEL_test_recap_<target>_wind_dir.csv`

## Stage 3 — Validation (requires Stage 1 + Stage 2 outputs)

```bash
python test_set_uncertainty_accuracy.py
python validation_farm_script_Total_control.py
python validation_farm_script_Total_control_uncertainty.py
```

These load both the NN checkpoints and the GPR joblib models from `out/`, so they require Stage 2 to have completed first.

## Notes

- `MPLBACKEND=Agg` can be set to run any script headlessly (no plot windows).
- All scripts resolve `out/` and the dataset CSVs relative to their own file location (`os.path.dirname(os.path.abspath(__file__))`), so they work regardless of the current working directory.
