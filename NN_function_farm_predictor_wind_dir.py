import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "out")
os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------
# SAME constants as training
# -------------------------
# During training you clamped log-variance in this range.
LOGVAR_MIN = -12.0
LOGVAR_MAX = 4.0


# ============================================================
# 1) Define the SAME model class used in training
#    (architecture must match, otherwise state_dict won't load)
# ============================================================
class MLPUncertainty(nn.Module):
    def __init__(self, n_in: int, hidden=(128, 128), dropout=0.0):
        super().__init__()
        layers = []
        prev = n_in

        # backbone MLP
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h

        self.backbone = nn.Sequential(*layers)

        # two heads: mean and log-variance
        self.head_mu = nn.Linear(prev, 1)
        self.head_logvar = nn.Linear(prev, 1)

    def forward(self, x):
        z = self.backbone(x)
        mu = self.head_mu(z)
        logvar = self.head_logvar(z)

        # clamp like in training
        logvar = torch.clamp(logvar, LOGVAR_MIN, LOGVAR_MAX)
        return mu, logvar


# ============================================================
# 2) Load farm CSV and build input tensor X with shape (N, 6)
#    IMPORTANT FIXES vs your version:
#    - Don't start from df_X['Hs'] (wrong shape)
#    - Don't assign vectors into scalars in a loop
#    - Create a (N,6) numpy array directly using df[cols]
# ============================================================
def load_farm_input_data(x_csv_path=None, feature_cols_csv=None):
    """
    Returns:
        df_X: original dataframe (useful for debugging / saving predictions)
        X_raw: numpy (N,6) in RAW (not standardized) units
    """
    if x_csv_path is None:
        x_csv_path = os.path.join(BASE_DIR, "X_features_farm_wind_dir.csv")

    df_X = pd.read_csv(x_csv_path, delimiter=",")

    # These are the columns that exist in your FARM CSV.
    # (Your training used ["yaw","wdir","mean_wind","TI_wind","RMS_surge","R2MS_pitch"]
    #  but in farm CSV the names are different -> we map them later.)
    if feature_cols_csv is None:
        # feature_cols_csv = ["yaw0_deg", "wvdir", "mean_wind", "TI_wind", "RMS_surge", "RMS_pitch"]
        feature_cols_csv = ["yaw0_deg", "Hs", "Tp", "wvdir", "mean_wind", "TI_wind", "wind_dir"]

    # Build X_raw with correct shape (N,6)
    X_raw = df_X[feature_cols_csv].to_numpy(dtype=np.float32)

    # print("Loaded X_raw shape:", X_raw.shape)  # (N,6)
    # print(df_X.head())

    return df_X, X_raw

def load_farm_real_DEL_data(y_csv_path=None, target_cols=None):
    if y_csv_path is None:
        y_csv_path = os.path.join(BASE_DIR, "Y_targets_farm_wind_dir.csv")
    y = pd.read_csv(y_csv_path, delimiter=",")

    target_cols = ['DEL_tower', 'DEL_blade', 'DEL_bearing', 'DEL_fairten1', 'DEL_fairten2', 'DEL_fairten3']
    y_targets = y[target_cols].to_numpy(dtype=np.float32)
    
    return y_targets

# ============================================================
# 3) Core helper: load one checkpoint dict (.pt), rebuild model,
#    standardize X, run prediction, unscale outputs to real units.
#
#    IMPORTANT FIXES vs your version:
#    - torch.load returns a DICT (checkpoint), not a model
#    - You must rebuild MLPUncertainty and load_state_dict
#    - You must standardize inputs with saved x_scaler
#    - You must unscale mu/sigma back with saved y_scaler
# ============================================================
def predict_from_checkpoint(ckpt_path, X_raw, col_map=None):
    """
    Args:
        ckpt_path: path to your saved checkpoint dict
        X_raw: numpy array (N,6) but in the order of FARM csv columns
        col_map: mapping from training feature names -> farm csv names
                 Only needed if you want to build X using ckpt["feature_cols"] directly.
                 Here we already built X_raw in correct farm order, so we just standardize it.

    Returns:
        mu_real: (N,) predicted mean in DEL units (real scale)
        sigma_real: (N,) predicted sigma in DEL units (real scale)
    """

    # PyTorch 2.6+ changed default weights_only -> must set weights_only=False
    # because your checkpoint contains numpy arrays + metadata.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # --- read scalers saved during training ---
    x_mean = np.asarray(ckpt["x_scaler_mean"], dtype=np.float32)
    x_scale = np.asarray(ckpt["x_scaler_scale"], dtype=np.float32)

    y_mean = float(np.asarray(ckpt["y_scaler_mean"]).ravel()[0])
    y_scale = float(np.asarray(ckpt["y_scaler_scale"]).ravel()[0])

    # --- standardize inputs EXACTLY like training: (X - mean) / scale ---
    # X_raw must match training feature ordering.
    # Here we assume X_raw is already in the correct order:
    # [yaw, wdir, mean_wind, TI_wind, RMS_surge, RMS_pitch]
    # but in farm column naming.
    X_std = (X_raw - x_mean) / x_scale

    # Convert to torch tensor
    X_t = torch.from_numpy(X_std)  # float32

    # --- rebuild same model and load weights ---
    n_in = X_t.shape[1]
    model = MLPUncertainty(n_in=n_in, hidden=(128, 128), dropout=0.0)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # --- inference ---
    with torch.no_grad():
        mu_std, logvar_std = model(X_t)  # both are in STANDARDIZED y-units

    mu_std = mu_std.numpy().ravel()
    logvar_std = logvar_std.numpy().ravel()

    # --- unscale to REAL DEL units ---
    mu_real = mu_std * y_scale + y_mean
    sigma_real = np.sqrt(np.exp(logvar_std)) * y_scale

    return mu_real, sigma_real


# ============================================================
# 4) Main prediction: run all checkpoints on the same farm input
#    IMPORTANT FIX vs your version:
#    - each "model_*" is not callable, it's a checkpoint dict
#    - we call predict_from_checkpoint for each file
# ============================================================
def NN_prediction():

    # ------------- paths -------------
    x_csv = os.path.join(BASE_DIR, "X_features_farm_wind_dir.csv")

    ckpts = {
        "bearing":  os.path.join(OUT_DIR, "del_bearing_uncertainty_grouped_wind_dir.pt"),
        "blade":    os.path.join(OUT_DIR, "del_blade_uncertainty_grouped_wind_dir.pt"),
        "tower":    os.path.join(OUT_DIR, "del_tower_uncertainty_grouped_wind_dir.pt"),
        "fairten1": os.path.join(OUT_DIR, "del_fairten1_uncertainty_grouped_wind_dir.pt"),
        "fairten2": os.path.join(OUT_DIR, "del_fairten2_uncertainty_grouped_wind_dir.pt"),
        "fairten3": os.path.join(OUT_DIR, "del_fairten3_uncertainty_grouped_wind_dir.pt"),
    }

    # ------------- load farm X -------------
    # Build X in the FARM column order that matches your training feature order.
    # Training FEATURE_COLS = ["yaw","wdir","mean_wind","TI_wind","RMS_surge","RMS_pitch"]
    # Farm CSV columns are ["yaw0_deg","wvdir","mean_wind","TI_wind","RMS_surge","RMS_pitch"]
    # df_X, X_raw = load_farm_input_data(
    #     x_csv_path=x_csv,
    #     feature_cols_csv=["yaw0_deg", "wvdir", "mean_wind", "TI_wind", "RMS_surge", "RMS_pitch"]
    # )
    df_X, X_raw = load_farm_input_data(
        x_csv_path=x_csv,
        feature_cols_csv=["yaw0_deg", "Hs", "Tp", "wvdir", "mean_wind", "TI_wind", "wind_dir"]
    )


    # print(df_X[['mean_wind', 'TI_wind', 'yaw0_deg', 'wvdir', 'RMS_surge', 'RMS_pitch']])  # print first few rows for sanity check
    print(df_X[["yaw0_deg", "Hs", "Tp", "wvdir", "mean_wind", "TI_wind", "wind_dir"]])
    # ------------- predictions -------------
    preds = {}
    for name, path in ckpts.items():
        mu, sigma = predict_from_checkpoint(path, X_raw)
        preds[name] = {"mu": mu, "sigma": sigma}

        # quick sanity print
        print(f"\n{name.upper()} predictions:")
        print("  mu[:5]    =", mu[:5])
        print("  sigma[:5] =", sigma[:5])

    # OPTIONAL: attach predictions to dataframe for easy save / inspect
    for name in preds:
        df_X[f"{name}_mu"] = preds[name]["mu"]
        df_X[f"{name}_sigma"] = preds[name]["sigma"]

    # OPTIONAL: save to CSV
    out_csv = os.path.join(OUT_DIR, "farm_predictions_with_uncertainty.csv")
    df_X.to_csv(out_csv, index=False)
    print("\nSaved predictions to:", out_csv)

    return preds, df_X


if __name__ == "__main__":
    preds, df_X = NN_prediction()
    real_DELs = load_farm_real_DEL_data()   # (N,6)

    keys = ["tower","blade","bearing","fairten1","fairten2","fairten3"]
    eps = 1e-6

    N = real_DELs.shape[0]
    perc_err_mat = np.zeros((N, 6), dtype=np.float32)

    # percent error
    for j, k in enumerate(keys):
        pred = np.asarray(preds[k]["mu"], dtype=np.float32)    # (N,)
        real = real_DELs[:, j].astype(np.float32)              # (N,)
        perc_err_mat[:, j] = 100.0 * (pred - real) / (np.abs(real) + eps)

    df_err = pd.DataFrame(perc_err_mat, columns=[f"perc_err_{k}" for k in keys])

    # (opzionale ma consigliato) aggiungo anche pred e real nel recap
    df_pred = pd.DataFrame({f"pred_{k}": np.asarray(preds[k]["mu"], dtype=np.float32) for k in keys})
    df_real = pd.DataFrame(real_DELs.astype(np.float32), columns=[f"real_{k}" for k in keys])

    # # porto dentro anche le feature (df_X) così hai un vero "riepilogo" per caso
    # df_X_reset = df_X.reset_index(drop=False).copy()   # conserva l'index originale come colonna se utile
    # df_out = pd.concat([df_X_reset.reset_index(drop=True), df_real, df_pred, df_err], axis=1)
    df_out = pd.concat([df_X.reset_index(drop=True), df_real, df_pred, df_err], axis=1)
    
    out_csv = os.path.join(OUT_DIR, "DEL_recap_percent_errors.csv")
    df_out.to_csv(out_csv, index=False)

    print(f"Saved recap CSV to: {out_csv}")
    print(df_err)  # se vuoi ancora stampare solo gli errori percentuali