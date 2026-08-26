# train_del_blade_uncertainty_grouped.py
# - Grouped train/val split to avoid leakage across seeds
# - Groups are built from filename by removing the "_seed<id>.fst" suffix
# - Trains a PyTorch MLP that predicts mu and sigma (via log-variance) for DEL_blade
# - Saves best model + scalers
# - Produces training/validation curves and parity plots in BOTH standardized and real scales

import os
import re
import copy
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt


# ---------------------------
# Config
# ---------------------------
X_CSV = "X_features_windDir.csv"
Y_CSV = "Y_targets_windDir.csv"

# FEATURE_COLS = ["yaw", "Hs", "Tp", "wdir", "mean_wind", "TI_wind", "RMS_surge", "RMS_pitch"]
FEATURE_COLS = ["yaw", "Hs", "Tp", "wdir", "mean_wind", "TI_wind", "wind_dir"]
# FEATURE_COLS = ["yaw", "wdir", "mean_wind", "TI_wind", "RMS_surge", "RMS_pitch"]
TARGET_COL = "DEL_blade"
# TARGET_COL = "DEL_blade"

BATCH_SIZE =32
LR = 1e-3
EPOCHS = 500
WEIGHT_DECAY = 1e-4

VAL_SIZE = 0.25
RANDOM_STATE = 42

LOGVAR_MIN = -12.0
LOGVAR_MAX = 4.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------
# Dataset
# ---------------------------
class DelDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ---------------------------
# Model: outputs mu and log_var
# ---------------------------
class MLPUncertainty(nn.Module):
    def __init__(self, n_in: int, hidden=(32, 64, 32), dropout=0.1):
        super().__init__()
        layers = []
        prev = n_in
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h

        self.backbone = nn.Sequential(*layers)
        self.head_mu = nn.Linear(prev, 1)
        self.head_logvar = nn.Linear(prev, 1)

    def forward(self, x):
        z = self.backbone(x)
        mu = self.head_mu(z)
        logvar = self.head_logvar(z)
        logvar = torch.clamp(logvar, LOGVAR_MIN, LOGVAR_MAX)
        return mu, logvar


def gaussian_nll(y, mu, logvar):
    inv_var = torch.exp(-logvar)
    return 0.5 * (logvar + (y - mu) ** 2 * inv_var).mean()


def rmse(y_true, y_pred):
    return float(torch.sqrt(torch.mean((y_true - y_pred) ** 2)).detach().cpu())


def mae(y_true, y_pred):
    return float(torch.mean(torch.abs(y_true - y_pred)).detach().cpu())


# ---------------------------
# Load + merge + prep
# ---------------------------
def load_and_prepare():
    dfX = pd.read_csv(X_CSV)
    dfY = pd.read_csv(Y_CSV)

    if "filename" not in dfX.columns or "filename" not in dfY.columns:
        raise ValueError("Both CSVs must have a 'filename' column to align rows.")

    df = dfX.merge(dfY[["filename", TARGET_COL]], on="filename", how="inner")

    keep = ["filename"] + FEATURE_COLS + [TARGET_COL]
    missing = [c for c in keep if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns after merge: {missing}")

    df = df[keep].dropna().reset_index(drop=True)

    # Build group id by removing trailing "_seed<digits>.fst"
    # Example: "ws4_TI4_yaw-20_wd-20_seed3.fst" -> "ws4_TI4_yaw-20_wd-20"
    df["group_id"] = df["filename"].astype(str).str.replace(r"_seed\d+(_[mp]\d+)?\.fst$", "", regex=True)

    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df[TARGET_COL].to_numpy(dtype=np.float32)
    groups = df["group_id"].to_numpy()

    return X, y, groups, df


# ---------------------------
# Plot helpers
# ---------------------------
def plot_curves(history, outdir="out"):
    os.makedirs(outdir, exist_ok=True)
    epochs = history["epoch"]

    def _plot(ykey_tr, ykey_va, ylabel, title, fname):
        plt.figure()
        plt.plot(epochs, history[ykey_tr], label="train")
        plt.plot(epochs, history[ykey_va], label="val")
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, fname), dpi=200)
        plt.close()

    _plot("train_nll", "val_nll", "Gaussian NLL (standardized)", "NLL: train vs val", "curve_nll_blade_wind_dir.png")
    _plot("train_rmse_std", "val_rmse_std", "RMSE (standardized y)", "RMSE (standardized): train vs val", "curve_rmse_std_blade_wind_dir.png")
    _plot("train_mae_std", "val_mae_std", "MAE (standardized y)", "MAE (standardized): train vs val", "curve_mae_std_blade_wind_dir.png")
    _plot("train_rmse_real", "val_rmse_real", "RMSE (DEL units)", "RMSE (real scale): train vs val", "curve_rmse_real_blade_wind_dir.png")
    _plot("train_mae_real", "val_mae_real", "MAE (DEL units)", "MAE (real scale): train vs val", "curve_mae_real_blade_wind_dir.png")

def parity_plots(y_true_std, y_pred_std, y_scaler, outdir="out", prefix="val"):
    os.makedirs(outdir, exist_ok=True)

    yt = y_true_std.detach().cpu().numpy().ravel()
    yp = y_pred_std.detach().cpu().numpy().ravel()

    # standardized parity
    plt.figure()
    plt.scatter(yt, yp, s=10)
    lo = float(min(yt.min(), yp.min()))
    hi = float(max(yt.max(), yp.max()))
    plt.plot([lo, hi], [lo, hi])
    plt.xlabel("y true (standardized)")
    plt.ylabel("y pred (standardized)")
    plt.title(f"{prefix} parity (standardized)")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"parity_{prefix}_std_blade_wind_dir.png"), dpi=200)
    plt.close()

    # real parity
    y_mean = float(y_scaler.mean_.ravel()[0])
    y_scale = float(y_scaler.scale_.ravel()[0])
    yt_r = yt * y_scale + y_mean
    yp_r = yp * y_scale + y_mean

    plt.figure()
    plt.scatter(yt_r, yp_r, s=10)
    lo = float(min(yt_r.min(), yp_r.min()))
    hi = float(max(yt_r.max(), yp_r.max()))
    plt.plot([lo, hi], [lo, hi])
    plt.xlabel("DEL FASTfarm", fontsize = 20)
    plt.ylabel("DEL FFNN", fontsize = 20)
    plt.tick_params(labelsize=16)
    plt.ticklabel_format(style='sci', axis='both', scilimits=(0,0))  
    plt.gca().xaxis.get_offset_text().set_fontsize(16)               
    plt.gca().yaxis.get_offset_text().set_fontsize(16)    
    # plt.title(f"{prefix} parity (real scale)")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"parity_{prefix}_real_blade_wind_dir.png"), dpi=200)
    plt.close()


# ---------------------------
# Eval helper
# ---------------------------
def eval_loader(model, loader, device):
    model.eval()
    losses = []
    ys, mus, logvars = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            mu, logvar = model(xb)
            loss = gaussian_nll(yb, mu, logvar)
            losses.append(float(loss.detach().cpu()))
            ys.append(yb)
            mus.append(mu)
            logvars.append(logvar)

    y_std = torch.cat(ys, dim=0)
    mu_std = torch.cat(mus, dim=0)
    logvar_std = torch.cat(logvars, dim=0)
    return float(np.mean(losses)), y_std, mu_std, logvar_std


# ---------------------------
# Train
# ---------------------------
def main():
    print(f"Using features: {FEATURE_COLS}")
    X, y, groups, df = load_and_prepare()
    print(f"Loaded samples: {len(df)}")
    print(f"Unique groups (case_id without seed): {len(np.unique(groups))}")

    # Grouped split (prevents same physical case appearing in both train and val)
    splitter = GroupShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=RANDOM_STATE)
    train_idx, val_idx = next(splitter.split(X, y, groups=groups))

    X_tr, X_va = X[train_idx], X[val_idx]
    y_tr, y_va = y[train_idx], y[val_idx]

    # Scale features
    x_scaler = StandardScaler()
    X_tr_s = x_scaler.fit_transform(X_tr)
    X_va_s = x_scaler.transform(X_va)

    # Scale target
    y_scaler = StandardScaler()
    y_tr_s = y_scaler.fit_transform(y_tr.reshape(-1, 1)).reshape(-1)
    y_va_s = y_scaler.transform(y_va.reshape(-1, 1)).reshape(-1)

    # Real-scale conversion constants
    y_mean = float(y_scaler.mean_.ravel()[0])
    y_scale = float(y_scaler.scale_.ravel()[0])

    train_ds = DelDataset(X_tr_s, y_tr_s)
    val_ds = DelDataset(X_va_s, y_va_s)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

    model = MLPUncertainty(n_in=X.shape[1], hidden=(128, 128), dropout=0.0).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_state = None
    best_val = float("inf")
    patience = 100
    bad = 0

    history = {
        "epoch": [],
        "train_nll": [],
        "val_nll": [],
        "train_rmse_std": [],
        "val_rmse_std": [],
        "train_mae_std": [],
        "val_mae_std": [],
        "train_rmse_real": [],
        "val_rmse_real": [],
        "train_mae_real": [],
        "val_mae_real": [],
    }

    for epoch in range(1, EPOCHS + 1):
        # ---- train step
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            mu, logvar = model(xb)
            loss = gaussian_nll(yb, mu, logvar)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        # ---- metrics (eval pass on train + val)
        tr_loss, yt_std, mut_std, _ = eval_loader(model, train_loader, DEVICE)
        va_loss, yv_std, muv_std, _ = eval_loader(model, val_loader, DEVICE)

        tr_rmse_std = rmse(yt_std, mut_std)
        tr_mae_std = mae(yt_std, mut_std)
        va_rmse_std = rmse(yv_std, muv_std)
        va_mae_std = mae(yv_std, muv_std)

        # real scale
        yt_real = yt_std * y_scale + y_mean
        mut_real = mut_std * y_scale + y_mean
        yv_real = yv_std * y_scale + y_mean
        muv_real = muv_std * y_scale + y_mean

        tr_rmse_real = rmse(yt_real, mut_real)
        tr_mae_real = mae(yt_real, mut_real)
        va_rmse_real = rmse(yv_real, muv_real)
        va_mae_real = mae(yv_real, muv_real)

        # log history
        history["epoch"].append(epoch)
        history["train_nll"].append(tr_loss)
        history["val_nll"].append(va_loss)

        history["train_rmse_std"].append(tr_rmse_std)
        history["val_rmse_std"].append(va_rmse_std)
        history["train_mae_std"].append(tr_mae_std)
        history["val_mae_std"].append(va_mae_std)

        history["train_rmse_real"].append(tr_rmse_real)
        history["val_rmse_real"].append(va_rmse_real)
        history["train_mae_real"].append(tr_mae_real)
        history["val_mae_real"].append(va_mae_real)

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d} | "
                f"train NLL {tr_loss:.4f} | val NLL {va_loss:.4f} | "
                f"val RMSE std {va_rmse_std:.4f} | val MAE std {va_mae_std:.4f} | "
                f"val RMSE real {va_rmse_real:.2f} | val MAE real {va_mae_real:.2f}"
            )

        # early stopping on val NLL
        if va_loss < best_val - 1e-4:
            best_val = va_loss
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"Early stopping at epoch {epoch}. Best val NLL = {best_val:.4f}")
                break

    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)

    # Save best
    os.makedirs("out", exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "x_scaler_mean": x_scaler.mean_,
            "x_scaler_scale": x_scaler.scale_,
            "y_scaler_mean": y_scaler.mean_.ravel(),
            "y_scaler_scale": y_scaler.scale_.ravel(),
            "feature_cols": FEATURE_COLS,
            "target_col": TARGET_COL,
            "logvar_min": LOGVAR_MIN,
            "logvar_max": LOGVAR_MAX,
        },
        "out/del_blade_uncertainty_grouped_wind_dir.pt",
    )
    print("Saved: out/del_blade_uncertainty_grouped_wind_dir.pt")

    # Make plots (curves + parity) using the best model
    plot_curves(history, outdir="out")
    _, yv_std_best, muv_std_best, logv_std_best  = eval_loader(model, val_loader, DEVICE)

    # ---- Uncertainty calibration numbers (validation, best model)
    sigma_std = torch.sqrt(torch.exp(logv_std_best))   # sigma in standardized units
    sigma_real = sigma_std * y_scale                   # sigma in DEL units (real scale)

    yv_real = yv_std_best * y_scale + y_mean
    muv_real = muv_std_best * y_scale + y_mean

    abs_err = torch.abs(yv_real - muv_real)

    coverage_1sigma = torch.mean((abs_err <= 1.0 * sigma_real).float()).item()
    coverage_2sigma = torch.mean((abs_err <= 2.0 * sigma_real).float()).item()

    print("\n--- SIGMA CHECK (validation, best model) ---")
    print(f"sigma_mean_DEL:   {sigma_real.mean().item():.2f}")
    print(f"sigma_median_DEL: {sigma_real.median().item():.2f}")
    print(f"coverage_1sigma:  {coverage_1sigma:.3f}  (target ~0.68)")
    print(f"coverage_2sigma:  {coverage_2sigma:.3f}  (target ~0.95)")


    parity_plots(yv_std_best, muv_std_best, y_scaler, outdir="out", prefix="val")

    print("Saved plots in: out/")
    print(" - curve_nll_blade_wind_dir.png")
    print(" - curve_rmse_std_blade_wind_dir.png")
    print(" - curve_mae_std_blade_wind_dir.png")
    print(" - curve_rmse_real_blade_wind_dir.png")
    print(" - curve_mae_real_blade_wind_dir.png")
    print(" - parity_val_std_blade_wind_dir.png")
    print(" - parity_val_real_blade_wind_dir.png")

if __name__ == "__main__":
    main()


# train_del_blade_uncertainty_grouped_log.py
# - Same as your script, but trains on log(DEL) to handle heteroscedasticity at high DEL.
# - Keeps original features (no sin/cos).
# - Computes parity + metrics in real DEL scale using lognormal mean.
# - Sigma check is done in log-space (Gaussian assumption), and also reports lognormal std in DEL units.

# """VERSIONE LOG"""

# import os
# import copy
# import numpy as np
# import pandas as pd

# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader

# from sklearn.model_selection import GroupShuffleSplit
# from sklearn.preprocessing import StandardScaler

# import matplotlib.pyplot as plt


# # ---------------------------
# # Config
# # ---------------------------
# X_CSV = "X_features.csv"
# Y_CSV = "Y_targets.csv"

# FEATURE_COLS = ["yaw", "wdir", "mean_wind", "TI_wind", "RMS_surge", "RMS_pitch"]
# TARGET_COL = "DEL_blade"

# BATCH_SIZE = 64
# LR = 1e-3
# EPOCHS = 500
# WEIGHT_DECAY = 1e-4

# VAL_SIZE = 0.25
# RANDOM_STATE = 42

# LOGVAR_MIN = -12.0
# LOGVAR_MAX = 6.0

# # log(DEL + eps)
# LOG_EPS = 1e-6

# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# # ---------------------------
# # Dataset
# # ---------------------------
# class DelDataset(Dataset):
#     def __init__(self, X: np.ndarray, y: np.ndarray):
#         self.X = torch.tensor(X, dtype=torch.float32)
#         self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

#     def __len__(self):
#         return self.X.shape[0]

#     def __getitem__(self, idx):
#         return self.X[idx], self.y[idx]


# # ---------------------------
# # Model: outputs mu and log_var
# # ---------------------------
# class MLPUncertainty(nn.Module):
#     def __init__(self, n_in: int, hidden=(128, 128), dropout=0.0):
#         super().__init__()
#         layers = []
#         prev = n_in
#         for h in hidden:
#             layers.append(nn.Linear(prev, h))
#             layers.append(nn.ReLU())
#             if dropout > 0:
#                 layers.append(nn.Dropout(dropout))
#             prev = h

#         self.backbone = nn.Sequential(*layers)
#         self.head_mu = nn.Linear(prev, 1)
#         self.head_logvar = nn.Linear(prev, 1)

#     def forward(self, x):
#         z = self.backbone(x)
#         mu = self.head_mu(z)
#         logvar = self.head_logvar(z)
#         logvar = torch.clamp(logvar, LOGVAR_MIN, LOGVAR_MAX)
#         return mu, logvar


# def gaussian_nll(y, mu, logvar):
#     inv_var = torch.exp(-logvar)
#     return 0.5 * (logvar + (y - mu) ** 2 * inv_var).mean()


# def rmse(y_true, y_pred):
#     return float(torch.sqrt(torch.mean((y_true - y_pred) ** 2)).detach().cpu())


# def mae(y_true, y_pred):
#     return float(torch.mean(torch.abs(y_true - y_pred)).detach().cpu())


# # ---------------------------
# # Load + merge + prep
# # ---------------------------
# def load_and_prepare():
#     dfX = pd.read_csv(X_CSV)
#     dfY = pd.read_csv(Y_CSV)

#     if "filename" not in dfX.columns or "filename" not in dfY.columns:
#         raise ValueError("Both CSVs must have a 'filename' column to align rows.")

#     df = dfX.merge(dfY[["filename", TARGET_COL]], on="filename", how="inner")

#     keep = ["filename"] + FEATURE_COLS + [TARGET_COL]
#     missing = [c for c in keep if c not in df.columns]
#     if missing:
#         raise ValueError(f"Missing columns after merge: {missing}")

#     df = df[keep].dropna().reset_index(drop=True)

#     # group id: remove trailing "_seed<digits>.fst"
#     df["group_id"] = df["filename"].astype(str).str.replace(r"_seed\d+\.fst$", "", regex=True)

#     X = df[FEATURE_COLS].to_numpy(dtype=np.float32)

#     # ---- LOG TARGET HERE ----
#     del_real = df[TARGET_COL].to_numpy(dtype=np.float32)
#     y = np.log(del_real + LOG_EPS).astype(np.float32)   # y is log(DEL)

#     groups = df["group_id"].to_numpy()

#     return X, y, groups, df


# # ---------------------------
# # Plot helpers
# # ---------------------------
# def plot_curves(history, outdir="out"):
#     os.makedirs(outdir, exist_ok=True)
#     epochs = history["epoch"]

#     def _plot(ykey_tr, ykey_va, ylabel, title, fname):
#         plt.figure()
#         plt.plot(epochs, history[ykey_tr], label="train")
#         plt.plot(epochs, history[ykey_va], label="val")
#         plt.xlabel("Epoch")
#         plt.ylabel(ylabel)
#         plt.title(title)
#         plt.legend()
#         plt.tight_layout()
#         plt.savefig(os.path.join(outdir, fname), dpi=200)
#         plt.close()

#     # FIX: correct key names
#     _plot("train_nll", "val_nll", "Gaussian NLL (std log-DEL)", "NLL: train vs val", "curve_nll_blade_log.png")
#     _plot("train_rmse_std", "val_rmse_std", "RMSE (std log-DEL)", "RMSE (std log-DEL): train vs val", "curve_rmse_std_blade_log.png")
#     _plot("train_mae_std", "val_mae_std", "MAE (std log-DEL)", "MAE (std log-DEL): train vs val", "curve_mae_std_blade_log.png")
#     _plot("train_rmse_real", "val_rmse_real", "RMSE (DEL units)", "RMSE (real DEL): train vs val", "curve_rmse_real_blade_log.png")
#     _plot("train_mae_real", "val_mae_real", "MAE (DEL units)", "MAE (real DEL): train vs val", "curve_mae_real_blade_log.png")


# def parity_plots_with_log(y_true_std, y_pred_std, y_scaler, outdir="out", prefix="val", log_eps=1e-6):
#     """
#     Assumes y_true_std and y_pred_std are in standardized log-space (i.e., log(DEL) standardized).
#     Saves:
#       1) parity_{prefix}_stdlog.png      : standardized log-space
#       2) parity_{prefix}_log.png         : log-space (de-standardized), i.e. log(DEL)
#       3) parity_{prefix}_real.png        : DEL space (exp of log); (optional but usually wanted)
#     """
#     os.makedirs(outdir, exist_ok=True)

#     yt = y_true_std.detach().cpu().numpy().ravel()
#     yp = y_pred_std.detach().cpu().numpy().ravel()

#     # ---- (1) standardized log parity
#     plt.figure()
#     plt.scatter(yt, yp, s=10)
#     lo = float(min(yt.min(), yp.min()))
#     hi = float(max(yt.max(), yp.max()))
#     plt.plot([lo, hi], [lo, hi])
#     plt.xlabel("log(DEL) true (standardized)")
#     plt.ylabel("log(DEL) pred (standardized)")
#     plt.title(f"{prefix} parity (std log-space)")
#     plt.tight_layout()
#     plt.savefig(os.path.join(outdir, f"parity_{prefix}_std_blade_log.png"), dpi=200)
#     plt.close()

#     # de-standardize -> log(DEL)
#     y_mean = float(y_scaler.mean_.ravel()[0])
#     y_scale = float(y_scaler.scale_.ravel()[0])
#     yt_log = yt * y_scale + y_mean
#     yp_log = yp * y_scale + y_mean

#     # ---- (2) log parity (real log space)
#     plt.figure()
#     plt.scatter(yt_log, yp_log, s=10)
#     lo = float(min(yt_log.min(), yp_log.min()))
#     hi = float(max(yt_log.max(), yp_log.max()))
#     plt.plot([lo, hi], [lo, hi])
#     plt.xlabel("log(DEL) true")
#     plt.ylabel("log(DEL) pred")
#     plt.title(f"{prefix} parity (log-space)")
#     plt.tight_layout()
#     plt.savefig(os.path.join(outdir, f"parity_{prefix}_blade_log_scale.png"), dpi=200)
#     plt.close()

#     # ---- (3) DEL parity (back-transform)
#     yt_del = np.exp(yt_log) - log_eps
#     yp_del = np.exp(yp_log) - log_eps

#     plt.figure()
#     plt.scatter(yt_del, yp_del, s=10)
#     lo = float(min(yt_del.min(), yp_del.min()))
#     hi = float(max(yt_del.max(), yp_del.max()))
#     plt.plot([lo, hi], [lo, hi])
#     plt.xlabel("DEL true")
#     plt.ylabel("DEL pred (median)")
#     plt.title(f"{prefix} parity (DEL scale, median)")
#     plt.tight_layout()
#     plt.savefig(os.path.join(outdir, f"parity_{prefix}_real_blade_log.png"), dpi=200)
#     plt.close()



# # ---------------------------
# # Eval helper
# # ---------------------------
# def eval_loader(model, loader, device):
#     model.eval()
#     losses = []
#     ys, mus, logvars = [], [], []
#     with torch.no_grad():
#         for xb, yb in loader:
#             xb = xb.to(device)
#             yb = yb.to(device)
#             mu, logvar = model(xb)
#             loss = gaussian_nll(yb, mu, logvar)
#             losses.append(float(loss.detach().cpu()))
#             ys.append(yb)
#             mus.append(mu)
#             logvars.append(logvar)

#     y_std = torch.cat(ys, dim=0)
#     mu_std = torch.cat(mus, dim=0)
#     logvar_std = torch.cat(logvars, dim=0)
#     return float(np.mean(losses)), y_std, mu_std, logvar_std


# # ---------------------------
# # Train
# # ---------------------------
# def main():
#     print(f"Using features: {FEATURE_COLS}")
#     X, y, groups, df = load_and_prepare()
#     print(f"Loaded samples: {len(df)}")
#     print(f"Unique groups (case_id without seed): {len(np.unique(groups))}")
#     print("NOTE: Training target is log(DEL).")

#     splitter = GroupShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=RANDOM_STATE)
#     train_idx, val_idx = next(splitter.split(X, y, groups=groups))

#     X_tr, X_va = X[train_idx], X[val_idx]
#     y_tr, y_va = y[train_idx], y[val_idx]

#     # scale X
#     x_scaler = StandardScaler()
#     X_tr_s = x_scaler.fit_transform(X_tr)
#     X_va_s = x_scaler.transform(X_va)

#     # scale y (log-space)
#     y_scaler = StandardScaler()
#     y_tr_s = y_scaler.fit_transform(y_tr.reshape(-1, 1)).reshape(-1)
#     y_va_s = y_scaler.transform(y_va.reshape(-1, 1)).reshape(-1)

#     # log-space conversion constants
#     y_mean = float(y_scaler.mean_.ravel()[0])
#     y_scale = float(y_scaler.scale_.ravel()[0])

#     train_ds = DelDataset(X_tr_s, y_tr_s)
#     val_ds = DelDataset(X_va_s, y_va_s)

#     train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
#     val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

#     model = MLPUncertainty(n_in=X.shape[1], hidden=(128, 128), dropout=0.0).to(DEVICE)
#     opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

#     best_state = None
#     best_val = float("inf")
#     patience = 30
#     bad = 0

#     history = {
#         "epoch": [],
#         "train_nll": [],
#         "val_nll": [],
#         "train_rmse_std": [],
#         "val_rmse_std": [],
#         "train_mae_std": [],
#         "val_mae_std": [],
#         "train_rmse_real": [],
#         "val_rmse_real": [],
#         "train_mae_real": [],
#         "val_mae_real": [],
#     }

#     for epoch in range(1, EPOCHS + 1):
#         model.train()
#         for xb, yb in train_loader:
#             xb = xb.to(DEVICE)
#             yb = yb.to(DEVICE)

#             mu, logvar = model(xb)
#             loss = gaussian_nll(yb, mu, logvar)

#             opt.zero_grad()
#             loss.backward()
#             nn.utils.clip_grad_norm_(model.parameters(), 5.0)
#             opt.step()

#         # metrics
#         tr_loss, yt_std, mut_std, tr_logv = eval_loader(model, train_loader, DEVICE)
#         va_loss, yv_std, muv_std, va_logv = eval_loader(model, val_loader, DEVICE)

#         # std log-space
#         tr_rmse_std = rmse(yt_std, mut_std)
#         tr_mae_std = mae(yt_std, mut_std)
#         va_rmse_std = rmse(yv_std, muv_std)
#         va_mae_std = mae(yv_std, muv_std)

#         # ---- real DEL metrics using lognormal mean
#         # convert y_true (std) -> log(DEL)
#         yt_log = yt_std * y_scale + y_mean
#         yv_log = yv_std * y_scale + y_mean

#         # convert mu_pred (std) -> mu_log
#         mut_log = mut_std * y_scale + y_mean
#         muv_log = muv_std * y_scale + y_mean

#         # sigma_log from logvar (std space)
#         sig_tr_std = torch.sqrt(torch.exp(tr_logv))
#         sig_va_std = torch.sqrt(torch.exp(va_logv))
#         sig_tr_log = sig_tr_std * y_scale
#         sig_va_log = sig_va_std * y_scale

#         # true DEL
#         yt_real = torch.exp(yt_log) - LOG_EPS
#         yv_real = torch.exp(yv_log) - LOG_EPS

#         # predicted mean DEL (lognormal mean)
#         mut_real = torch.exp(mut_log + 0.5 * sig_tr_log**2) - LOG_EPS
#         muv_real = torch.exp(muv_log + 0.5 * sig_va_log**2) - LOG_EPS

#         tr_rmse_real = rmse(yt_real, mut_real)
#         tr_mae_real = mae(yt_real, mut_real)
#         va_rmse_real = rmse(yv_real, muv_real)
#         va_mae_real = mae(yv_real, muv_real)

#         # log history
#         history["epoch"].append(epoch)
#         history["train_nll"].append(tr_loss)
#         history["val_nll"].append(va_loss)

#         history["train_rmse_std"].append(tr_rmse_std)
#         history["val_rmse_std"].append(va_rmse_std)
#         history["train_mae_std"].append(tr_mae_std)
#         history["val_mae_std"].append(va_mae_std)

#         history["train_rmse_real"].append(tr_rmse_real)
#         history["val_rmse_real"].append(va_rmse_real)
#         history["train_mae_real"].append(tr_mae_real)
#         history["val_mae_real"].append(va_mae_real)

#         if epoch % 10 == 0 or epoch == 1:
#             print(
#                 f"Epoch {epoch:4d} | "
#                 f"train NLL {tr_loss:.4f} | val NLL {va_loss:.4f} | "
#                 f"val RMSE std {va_rmse_std:.4f} | val MAE std {va_mae_std:.4f} | "
#                 f"val RMSE real {va_rmse_real:.2f} | val MAE real {va_mae_real:.2f}"
#             )

#         # early stopping on val NLL
#         if va_loss < best_val - 1e-4:
#             best_val = va_loss
#             best_state = copy.deepcopy(model.state_dict())
#             bad = 0
#         else:
#             bad += 1
#             if bad >= patience:
#                 print(f"Early stopping at epoch {epoch}. Best val NLL = {best_val:.4f}")
#                 break

#     # load best
#     if best_state is not None:
#         model.load_state_dict(best_state)

#     # save best
#     os.makedirs("out", exist_ok=True)
#     torch.save(
#         {
#             "model_state": model.state_dict(),
#             "x_scaler_mean": x_scaler.mean_,
#             "x_scaler_scale": x_scaler.scale_,
#             "y_scaler_mean": y_scaler.mean_.ravel(),   # mean of log(DEL)
#             "y_scaler_scale": y_scaler.scale_.ravel(), # std of log(DEL)
#             "feature_cols": FEATURE_COLS,
#             "target_col": TARGET_COL,
#             "target_is_log": True,
#             "log_eps": LOG_EPS,
#             "logvar_min": LOGVAR_MIN,
#             "logvar_max": LOGVAR_MAX,
#         },
#         "out/del_blade_uncertainty_grouped_log.pt",
#     )
#     print("Saved: out/del_blade_uncertainty_grouped_log.pt")

#     # plots + sigma check (best model)
#     plot_curves(history, outdir="out")
#     _, yv_std_best, muv_std_best, logv_std_best = eval_loader(model, val_loader, DEVICE)

#     # --- sigma check in log-space (Gaussian, makes sense)
#     yv_log = yv_std_best * y_scale + y_mean
#     mu_log = muv_std_best * y_scale + y_mean
#     sigma_log = torch.sqrt(torch.exp(logv_std_best)) * y_scale

#     abs_err_log = torch.abs(yv_log - mu_log)
#     coverage_1sigma = torch.mean((abs_err_log <= 1.0 * sigma_log).float()).item()
#     coverage_2sigma = torch.mean((abs_err_log <= 2.0 * sigma_log).float()).item()

#     # --- also report sigma in DEL units as lognormal std (interpretation-friendly)
#     # std_lognormal = sqrt( (exp(s^2)-1) * exp(2m + s^2) )
#     sigma_del = torch.sqrt((torch.exp(sigma_log**2) - 1.0) * torch.exp(2.0 * mu_log + sigma_log**2))

#     print("\n--- SIGMA CHECK (validation, best model) ---")
#     print("Note: coverage computed in log-space (Gaussian assumption).")
#     print(f"sigma_mean_log:   {sigma_log.mean().item():.4f}")
#     print(f"sigma_median_log: {sigma_log.median().item():.4f}")
#     print(f"coverage_1sigma:  {coverage_1sigma:.3f}  (target ~0.68)")
#     print(f"coverage_2sigma:  {coverage_2sigma:.3f}  (target ~0.95)")
#     print("\n--- SIGMA (DEL units, lognormal std) ---")
#     print(f"sigma_mean_DEL:   {sigma_del.mean().item():.2f}")
#     print(f"sigma_median_DEL: {sigma_del.median().item():.2f}")

#     # parity plots
#     parity_plots_with_log(yv_std_best, muv_std_best, y_scaler, outdir="out", prefix="val", log_eps=LOG_EPS)

#     print("Saved plots in: out/")
#     print(" - curve_nll_blade_log.png")
#     print(" - curve_rmse_std_blade_log.png")
#     print(" - curve_mae_std_blade_log.png")
#     print(" - curve_rmse_real_blade_log.png")
#     print(" - curve_mae_real_blade_log.png")
#     print(" - parity_val_std_log.png")
#     print(" - parity_val_real_log.png")

# if __name__ == "__main__":
#     main()
