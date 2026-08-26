# ======================================================================
# GPR correction of NN farm DEL surrogate (ROW-SHUFFLE validation)
#
# You asked:
#  - normal (row) shuffle split is OK
#  - keep ALL features
#  - print BOTH:
#       (a) validation metrics (MAE/RMSE/P90, also %)
#       (b) the nice length_scale view per feature (like before)
#  - save a BIG CSV for ALL rows with:
#       real DEL, DEL_NN, DEL_GPR_corrected, abs/% errors (NN vs corrected)
#
# Outputs (all under ./out relative to this script):
#  - Models:    out/gpr_residual_<target>_wind_dir.joblib
#  - Summary:   out/DEL_GPR_validation_summary_wind_dir.csv
#  - BIG CSV:   out/DEL_recap_NN_vs_GPR_allrows_wind_dir.csv
#  - Test recaps per target: out/DEL_test_recap_<target>_wind_dir.csv
# ======================================================================

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
# 
import NN_function_farm_predictor_wind_dir as nn_predictor_wind_dir


# -------------------------
# Settings
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "out")
os.makedirs(OUT_DIR, exist_ok=True)

KEYS = ["tower", "blade", "bearing", "fairten1", "fairten2", "fairten3"]

# Keep ALL features

GPR_FEATURES = [
    "DEL_NN", "DD", "YD", "gamma_upstream", "yaw0_deg",
    "Hs", "Tp", "wvdir", "mean_wind", "TI_wind",
    "turb", "sin_wind_dir", "cos_wind_dir",
]

# GPR_FEATURES = [
#     "DEL_NN", "DD", "YD", "gamma_upstream", "yaw0_deg",
#     "Hs", "Tp", "wvdir", "mean_wind", "TI_wind",
#     "turb", "surge_f_peak", "surge_psd_peak", "pitch_f_peak", "pitch_psd_peak",
# ]


RANDOM_STATE = 42
TEST_SIZE = 0.20
EPS = 1e-6

# Kernel bounds for length_scale (for "near upper bound" display)
LS_UPPER = 1e2


# -------------------------
# Helpers
# -------------------------
import re

def build_case_id_from_columns(df: pd.DataFrame) -> pd.Series:
    needed = ["ws","DD","YD","TI","seed"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns to build case_id from columns: {missing}")

    # YD in tag: 0 -> 00, 0.5 -> 05, 1 -> 10  (oppure già 0/5/10)
    def fmt_YD(v):
        vi = int(round(float(v)))
        if vi < 0:
            return f"-{abs(vi):02d}"
        return f"{vi:02d}"
    
    return (
        "ws" + df["ws"].astype(int).astype(str) + "_" +
        "DD" + df["DD"].astype(int).astype(str) + "_" +
        "YD" + df["YD"].apply(fmt_YD) + "_" +
        "TI" + df["TI"].astype(int).astype(str) + "_" +
        "seed" + df["seed"].astype(int).astype(str)
    )


def add_gamma_upstream_from_caseid(df: pd.DataFrame, case_id_col="case_id") -> pd.DataFrame:
    df = df.copy()

    # enforce numeric
    df["turb"] = pd.to_numeric(df["turb"], errors="coerce")
    df["yaw0_deg"] = pd.to_numeric(df["yaw0_deg"], errors="coerce")

    if df["turb"].isna().any():
        raise ValueError("Found NaNs in 'turb' after numeric conversion.")
    if df["yaw0_deg"].isna().any():
        raise ValueError("Found NaNs in 'yaw0_deg' after numeric conversion.")

    # sort within case for shift
    df.sort_values([case_id_col, "turb"], inplace=True)

    df["gamma_upstream"] = df.groupby(case_id_col)["yaw0_deg"].shift(1)

    # turb==1 -> 0
    df.loc[df["turb"] == 1, "gamma_upstream"] = 0.0

    # safety: if anything left NaN (shouldn't), set 0
    df["gamma_upstream"] = df["gamma_upstream"].fillna(0.0)

    return df


def make_gpr_model(n_features: int):
    """
    Simple ARD RBF + WhiteKernel.
    We standardize X with StandardScaler.
    """
    kernel = (
        C(1.0, (1e-2, 1e2))
        * RBF(length_scale=np.ones(n_features), length_scale_bounds=(1e-2, LS_UPPER))
        + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-6, 1e1))
    )

    gpr = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-6,
        normalize_y=True,
        n_restarts_optimizer=5,
        random_state=RANDOM_STATE,
    )

    return Pipeline([
        ("scaler", StandardScaler()),
        ("gpr", gpr),
    ])


def metrics_table(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    abs_err = np.abs(y_pred - y_true)
    mae = float(abs_err.mean())
    rmse = float(np.sqrt((abs_err**2).mean()))
    p90 = float(np.percentile(abs_err, 90))

    pct_err = 100.0 * (y_pred - y_true) / (np.abs(y_true) + EPS)
    pct_abs = np.abs(pct_err)
    pct_mae = float(pct_abs.mean())
    pct_p90 = float(np.percentile(pct_abs, 90))

    return {
        "MAE": mae,
        "RMSE": rmse,
        "P90_abs_err": p90,
        "PctMAE": pct_mae,
        "PctP90": pct_p90,
    }


def print_metrics_block(k: str, m_nn: dict, m_corr: dict):
    print(f"\nTARGET: {k}")
    print("  TEST metrics (NN):    "
          f"MAE={m_nn['MAE']:.3f}  RMSE={m_nn['RMSE']:.3f}  P90|e|={m_nn['P90_abs_err']:.3f}   "
          f"|%e|MAE={m_nn['PctMAE']:.3f}  P90={m_nn['PctP90']:.3f}")
    print("  TEST metrics (NN+GP): "
          f"MAE={m_corr['MAE']:.3f}  RMSE={m_corr['RMSE']:.3f}  P90|e|={m_corr['P90_abs_err']:.3f}   "
          f"|%e|MAE={m_corr['PctMAE']:.3f}  P90={m_corr['PctP90']:.3f}")

    imp = 100.0 * (m_nn["MAE"] - m_corr["MAE"]) / (m_nn["MAE"] + 1e-12)
    print(f"  Improvement (MAE): {imp:.2f}%")


def print_lengthscales(model, feature_names, upper_bound=LS_UPPER):
    """
    Prints ARD length_scales aligned with feature_names, sorted by importance.
    smaller length_scale -> more important.
    """
    gpr = model.named_steps["gpr"]

    # kernel_ = (C * RBF) + WhiteKernel
    # access RBF: kernel_.k1 (Product) -> .k2 (RBF)
    rbf = gpr.kernel_.k1.k2
    ls = np.array(rbf.length_scale, dtype=float)

    df_ls = pd.DataFrame({
        "feature": feature_names,
        "length_scale": ls,
        "near_upper_bound": ls >= 0.95 * float(upper_bound),
    }).sort_values("length_scale", ascending=True)

    print("\n  Length_scales (sorted, smaller = more important):")
    print(df_ls.to_string(index=False))


# -------------------------
# Main
# -------------------------
def main():
    # 1) NN predictions + df features
    preds, df_X = nn_predictor_wind_dir.NN_prediction()

    # 2) real DELs aligned row-wise with df_X
    real_DELs = nn_predictor_wind_dir.load_farm_real_DEL_data()  # (N,6)
    if real_DELs.shape[0] != len(df_X):
        raise ValueError(f"Mismatch rows: real_DELs={real_DELs.shape[0]} vs df_X={len(df_X)}")

    df = df_X.copy()

    df["_orig_idx"] = np.arange(len(df))   

    df["sin_wind_dir"] = np.sin(np.deg2rad(df["wind_dir"]))
    df["cos_wind_dir"] = np.cos(np.deg2rad(df["wind_dir"]))

    # 1) build case_id from filename-based tag
    df["case_id"] = build_case_id_from_columns(df)
    df = add_gamma_upstream_from_caseid(df)

    # attach real columns
    orig_idx = df["_orig_idx"].to_numpy(dtype=int)
    df["real_tower"]    = real_DELs[orig_idx, 0]
    df["real_blade"]    = real_DELs[orig_idx, 1]
    df["real_bearing"]  = real_DELs[orig_idx, 2]
    df["real_fairten1"] = real_DELs[orig_idx, 3]
    df["real_fairten2"] = real_DELs[orig_idx, 4]
    df["real_fairten3"] = real_DELs[orig_idx, 5]

    print("\nSanity gamma_upstream (first 12 rows after sorting by case_id,turb):")
    print(df[["case_id", "turb", "yaw0_deg", "gamma_upstream"]].head(25))
    # cnt = df.groupby("case_id")["turb"].nunique()
    # print(cnt.value_counts().sort_index())

    
    metrics_rows = []

    # 4) Loop targets: train, validate, store corrected predictions
    for k in KEYS:
        # NN predictions for this target
        mu_raw = np.asarray(preds[k]["mu"], dtype=np.float32)   # ordine originale
        mu = mu_raw[orig_idx]                                    # riordinato come df dopo sort
        df[f"pred_nn_{k}"] = mu

        # true
        y_real = df[f"real_{k}"].to_numpy(dtype=np.float32)

        # residual target
        resid = (mu - y_real).astype(np.float32)

        # X features (update DEL_NN per target)
        df["DEL_NN"] = mu

        missing = [c for c in GPR_FEATURES if c not in df.columns]
        if missing:
            raise ValueError(f"Missing GPR features for {k}: {missing}")

        X = df[GPR_FEATURES].to_numpy(dtype=np.float32)

        # Drop non-finite rows (should be none)
        mask = np.isfinite(X).all(axis=1) & np.isfinite(resid) & np.isfinite(y_real) & np.isfinite(mu) & (y_real > 0)
        if np.sum(~mask) > 0:
            print(f"[{k}] Dropped {np.sum(~mask)} non-finite rows.")
        X_m = X[mask]
        resid_m = resid[mask]
        mu_m = mu[mask]
        y_real_m = y_real[mask]

        # ROW-SHUFFLE split
        idx = np.arange(X_m.shape[0])
        idx_tr, idx_te = train_test_split(
            idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True
        )

        Xtr, Xte = X_m[idx_tr], X_m[idx_te]
        ytr, yte = resid_m[idx_tr], resid_m[idx_te]
        mu_te = mu_m[idx_te]
        real_te = y_real_m[idx_te]

        # Train
        model = make_gpr_model(n_features=X_m.shape[1])
        model.fit(Xtr, ytr)

        Xte_s = model.named_steps["scaler"].transform(Xte)
        resid_hat_te, resid_std_te = model.named_steps["gpr"].predict(Xte_s, return_std=True)
        resid_hat_te = resid_hat_te.astype(np.float32)
        resid_std_te = resid_std_te.astype(np.float32)

        pred_corr_te = (mu_te - resid_hat_te).astype(np.float32)

        # Metrics on TEST
        m_nn = metrics_table(real_te, mu_te)
        m_corr = metrics_table(real_te, pred_corr_te)

        print_metrics_block(k, m_nn, m_corr)

        # 95% interval coverage on TEST (calibration check)
        lo95 = pred_corr_te - 1.96 * resid_std_te
        hi95 = pred_corr_te + 1.96 * resid_std_te
        coverage95 = ((real_te >= lo95) & (real_te <= hi95)).mean()
        print(f"  95% interval coverage (test): {coverage95:.3f}")
        lo68 = pred_corr_te - 1.0 * resid_std_te
        hi68 = pred_corr_te + 1.0 * resid_std_te
        coverage68 = ((real_te >= lo68) & (real_te <= hi68)).mean()
        print(f"  68% interval coverage (test): {coverage68:.3f}")

        # Print kernel and the nice length_scale table
        print("  Kernel fitted:", model.named_steps["gpr"].kernel_)
        print_lengthscales(model, GPR_FEATURES, upper_bound=LS_UPPER)

        # Save model
        model_path = os.path.join(OUT_DIR, f"gpr_residual_{k}_wind_dir.joblib")
        joblib.dump(model, model_path)

        # Predict residual on ALL (masked rows) to build all-rows corrected predictions
        Xm_s = model.named_steps["scaler"].transform(X_m)
        resid_hat_all, resid_std_all = model.named_steps["gpr"].predict(Xm_s, return_std=True)
        resid_hat_all = resid_hat_all.astype(np.float32)
        resid_std_all = resid_std_all.astype(np.float32)

        pred_corr_all = (mu_m - resid_hat_all).astype(np.float32)

        pred_corr_full = np.full_like(mu, fill_value=np.nan, dtype=np.float32)
        pred_corr_full[mask] = pred_corr_all
        df[f"pred_corr_{k}"] = pred_corr_full

        std_full = np.full_like(mu, fill_value=np.nan, dtype=np.float32)
        std_full[mask] = resid_std_all
        df[f"gp_std_{k}"] = std_full

        df[f"pred_corr_lo95_{k}"] = df[f"pred_corr_{k}"] - 1.96 * df[f"gp_std_{k}"]
        df[f"pred_corr_hi95_{k}"] = df[f"pred_corr_{k}"] + 1.96 * df[f"gp_std_{k}"]

        # Save per-target test recap
        test_df = pd.DataFrame({
            "target": k,
            "pred_nn": mu_te,
            "pred_corr": pred_corr_te,
            "real": real_te,
            "abs_err_nn": np.abs(mu_te - real_te),
            "abs_err_corr": np.abs(pred_corr_te - real_te),
            "pct_err_nn": 100.0 * (mu_te - real_te) / (np.abs(real_te) + EPS),
            "pct_err_corr": 100.0 * (pred_corr_te - real_te) / (np.abs(real_te) + EPS),
            "gp_std": resid_std_te,
            "lo95": pred_corr_te - 1.96 * resid_std_te,
            "hi95": pred_corr_te + 1.96 * resid_std_te,
            "lo68": pred_corr_te - 1.0 * resid_std_te,
            "hi68": pred_corr_te + 1.0 * resid_std_te,
        })
        test_path = os.path.join(OUT_DIR, f"DEL_test_recap_{k}_wind_dir.csv")
        test_df.to_csv(test_path, index=False)

        # Save summary row
        metrics_rows.append({
            "target": k,
            "test_rows": int(len(idx_te)),
            "MAE_NN": m_nn["MAE"],
            "RMSE_NN": m_nn["RMSE"],
            "P90_abs_NN": m_nn["P90_abs_err"],
            "PctMAE_NN": m_nn["PctMAE"],
            "PctP90_NN": m_nn["PctP90"],
            "MAE_NN_GPR": m_corr["MAE"],
            "RMSE_NN_GPR": m_corr["RMSE"],
            "P90_abs_NN_GPR": m_corr["P90_abs_err"],
            "PctMAE_NN_GPR": m_corr["PctMAE"],
            "PctP90_NN_GPR": m_corr["PctP90"],
            "MAE_improvement_percent": 100.0 * (m_nn["MAE"] - m_corr["MAE"]) / (m_nn["MAE"] + 1e-12),
            "kernel_fitted": str(model.named_steps["gpr"].kernel_),
            "model_path": model_path
        })

    # 5) BIG CSV: all rows with errors NN vs corrected
    for k in KEYS:
        y_real = df[f"real_{k}"].to_numpy(dtype=np.float32)
        pred_nn = df[f"pred_nn_{k}"].to_numpy(dtype=np.float32)
        pred_corr = df[f"pred_corr_{k}"].to_numpy(dtype=np.float32)

        df[f"abs_err_nn_{k}"] = np.abs(pred_nn - y_real)
        df[f"abs_err_corr_{k}"] = np.abs(pred_corr - y_real)

        df[f"pct_err_nn_{k}"] = 100.0 * (pred_nn - y_real) / (np.abs(y_real) + EPS)
        df[f"pct_err_corr_{k}"] = 100.0 * (pred_corr - y_real) / (np.abs(y_real) + EPS)

    big_csv = os.path.join(OUT_DIR, "DEL_recap_NN_vs_GPR_allrows_wind_dir.csv")
    # big_csv = os.path.join(OUT_DIR, "DEL_recap_NN_vs_GPR_allrows_platform_motions.csv")
    df.to_csv(big_csv, index=False)
    print("\nSaved BIG recap CSV:", big_csv)

    # 6) Summary CSV
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_csv = os.path.join(OUT_DIR, "DEL_GPR_validation_summary_wind_dir.csv")
    # metrics_csv = os.path.join(OUT_DIR, "DEL_GPR_validation_summary_platform_motions.csv")
    metrics_df.to_csv(metrics_csv, index=False)
    print("Saved metrics summary CSV:", metrics_csv)


if __name__ == "__main__":
    main()