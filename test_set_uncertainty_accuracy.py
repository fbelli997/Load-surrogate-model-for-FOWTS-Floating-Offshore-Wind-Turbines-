"""
Uncertainty calibration analysis across all test layouts.
Computes coverage at 1/2/3 sigma, calibration error, and reliability diagrams.
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time

# ============================================================
# CONSTANTS & MODEL (same as original)
# ============================================================
LOGVAR_MIN, LOGVAR_MAX, EPS = -12.0, 4.0, 1e-6

class MLPUncertainty(nn.Module):
    def __init__(self, n_in, hidden=(128, 128), dropout=0.0):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        self.backbone    = nn.Sequential(*layers)
        self.head_mu     = nn.Linear(prev, 1)
        self.head_logvar = nn.Linear(prev, 1)

    def forward(self, x):
        z      = self.backbone(x)
        mu     = self.head_mu(z)
        logvar = torch.clamp(self.head_logvar(z), LOGVAR_MIN, LOGVAR_MAX)
        return mu, logvar

# ============================================================
# PATHS & FEATURES (same as original)
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "out")
os.makedirs(MODEL_DIR, exist_ok=True)

NN_FEATURES = ["yaw0_deg", "Hs", "Tp", "wvdir", "mean_wind", "TI_wind", "wind_dir"]
GPR_FEATURES = [
    "DEL_NN", "DD", "YD", "gamma_upstream", "yaw0_deg",
    "Hs", "Tp", "wvdir", "mean_wind", "TI_wind", "turb",
    "sin_wind_dir", "cos_wind_dir",
]
TARGETS = ["tower", "blade", "bearing", "fairten1", "fairten2", "fairten3"]
REAL_COLS = {t: f"DEL_{t}" for t in TARGETS}

PT_FILES  = {t: f"del_{t}_uncertainty_grouped_wind_dir.pt"  for t in TARGETS}
GPR_FILES = {t: f"gpr_residual_{t}_wind_dir.joblib"         for t in TARGETS}

LAYOUTS = ["26d6", "34d6", "34d6_g", "34d6_s"]

# ============================================================
# DATA DICTS (copied from original)
# ============================================================
DATA_26D6 = dict(
    ws  = [8.010, 5.210, 5.780, 5.690, 8.210, 5.230, 5.760, 5.740,
           7.950, 5.040, 5.690, 5.780, 7.750, 5.010, 5.730, 5.800,
           7.980, 5.030, 5.760, 5.760, 7.910, 5.160, 5.850, 5.770,
           8.060, 5.010, 5.870, 5.720, 8.120, 5.270, 8.210, 5.260],
    TI  = [0.057, 0.112, 0.091, 0.093, 0.053, 0.102, 0.104, 0.119,
           0.053, 0.127, 0.104, 0.100, 0.058, 0.116, 0.093, 0.090,
           0.058, 0.080, 0.100, 0.107, 0.056, 0.116, 0.102, 0.090,
           0.052, 0.141, 0.094, 0.111, 0.048, 0.103, 0.055, 0.109],
    DEL_tower    = [31300., 29500., 31600., 32400., 32000., 27000., 31100., 32700.,
                    31400., 27100., 28800., 32700., 30500., 28700., 26100., 31000.,
                    30500., 27500., 28000., 29700., 31500., 28600., 29500., 27800.,
                    33200., 28400., 28200., 25400., 34100., 28100., 32600., 29000.],
    DEL_blade    = [18400., 15800., 15700., 15600., 18600., 15700., 15700., 15900.,
                    18300., 15500., 15800., 15800., 18000., 15700., 15900., 16000.,
                    18100., 15400., 15800., 15700., 18200., 15700., 15700., 15800.,
                    18500., 15400., 15800., 15700., 18800., 15800., 19300., 15700.],
    DEL_bearing  = [2120., 2650., 2430., 2490., 2220., 2660., 2490., 2480.,
                    2190., 2630., 2380., 2470., 2120., 2580., 2510., 2460.,
                    2290., 2650., 2360., 2300., 2160., 2560., 2490., 2520.,
                    2230., 2740., 2420., 2440., 2100., 2690., 2090., 2570.],
    DEL_fairten1 = [71700., 60000., 65800., 74600., 61100., 59500., 67200., 73700.,
                    63300., 71200., 66700., 79400., 60900., 68300., 56400., 59900.,
                    65700., 57700., 71600., 76000., 85600., 69000., 64300., 58900.,
                    70700., 56100., 59100., 60500., 64500., 60900., 68100., 66700.],
    DEL_fairten2 = [13500., 15100., 17400., 19900., 11800., 16900., 17000., 19600.,
                    13700., 21400., 16900., 20000., 16700., 17200., 16300., 16600.,
                    15400., 16600., 22900., 22300., 15500., 24500., 19300., 20200.,
                    14600., 17000., 19000., 18300., 12400., 19000., 15300., 17700.],
    DEL_fairten3 = [15500., 14300., 20600., 21300., 16100., 18000., 14600., 20100.,
                    12700., 21100., 18500., 20400., 12700., 22600., 15300., 15100.,
                    12100., 15700., 12600., 13800., 18000., 14800., 17300., 14900.,
                    15200., 16000., 19700., 17200., 14400., 18100., 14000., 19800.],
)

DATA_34D6 = dict(
    ws  = [8.12, 7.10, 7.25, 7.27, 8.05, 7.12, 7.36, 7.25,
           8.01, 7.10, 7.08, 7.00, 7.97, 6.95, 7.11, 6.82,
           7.87, 7.01, 6.97, 7.28, 7.96, 6.82, 7.24, 7.24,
           8.18, 7.45, 7.27, 7.27, 8.07, 7.11, 7.97, 7.33],
    TI  = [0.048, 0.125, 0.097, 0.110, 0.050, 0.113, 0.100, 0.082,
           0.050, 0.085, 0.076, 0.100, 0.056, 0.112, 0.102, 0.094,
           0.054, 0.079, 0.086, 0.066, 0.053, 0.085, 0.095, 0.087,
           0.056, 0.076, 0.057, 0.094, 0.049, 0.096, 0.051, 0.082],
    DEL_tower    = [32000., 34800., 36700., 33700., 28700., 36000., 34900., 33900.,
                    32100., 30300., 33200., 35200., 30000., 28600., 30900., 34000.,
                    31000., 31100., 28300., 34800., 30800., 29600., 32700., 30500.,
                    32800., 31400., 29900., 28600., 33600., 30400., 31100., 32600.],
    DEL_blade    = [17200., 16100., 16200., 16000., 16900., 16500., 16300., 15800.,
                    17100., 16200., 15900., 15600., 16800., 16300., 16100., 15500.,
                    17000., 16000., 15800., 16000., 17200., 16100., 16100., 15700.,
                    17900., 16800., 16000., 15800., 17000., 16300., 17000., 16400.],
    DEL_bearing  = [2250., 2640., 2610., 2520., 2020., 2670., 2670., 2670.,
                    2130., 2750., 2510., 2690., 2130., 2590., 2440., 2550.,
                    2050., 2530., 2600., 2480., 2070., 2470., 2450., 2630.,
                    2210., 2720., 2360., 2420., 2190., 2750., 2190., 2640.],
    DEL_fairten1 = [71900., 99700., 76400., 83500., 61700., 89600., 81600., 66800.,
                    64500., 64000., 72700., 71600., 55800., 82600., 66500., 74600.,
                    60300., 69900., 78900., 76200., 60000., 56900., 68400., 70900.,
                    68800., 65900., 72200., 72800., 61500., 70300., 62000., 75100.],
    DEL_fairten2 = [15300., 39900., 24000., 24200., 14300., 39800., 27800., 19800.,
                    13700., 18200., 22700., 26500., 16200., 29600., 29200., 24900.,
                    15400., 26900., 33800., 21500., 13200., 18400., 35100., 14400.,
                    23300., 13800., 26900., 22300., 17800., 24500., 17900., 22800.],
    DEL_fairten3 = [17700., 26000., 19600., 24700., 19600., 38400., 27000., 19800.,
                    15300., 14500., 29100., 25200., 20600., 28400., 25700., 18900.,
                    15200., 23800., 28300., 12800., 11100., 21500., 38200., 15300.,
                    31000., 18300., 28600., 24100., 19800., 26000., 25700., 20600.],
)

DATA_34D6_G = dict(
    ws  = [8.12, 6.72, 6.90, 6.97, 8.05, 6.70, 6.96, 6.94,
           8.01, 6.77, 6.72, 6.66, 7.97, 6.60, 6.74, 6.45,
           7.87, 6.69, 6.53, 6.95, 7.96, 6.42, 6.82, 6.93,
           8.18, 7.10, 6.88, 6.95, 8.07, 6.77, 7.97, 7.00],
    TI  = [0.048, 0.135, 0.097, 0.110, 0.050, 0.113, 0.110, 0.084,
           0.050, 0.086, 0.077, 0.106, 0.056, 0.112, 0.121, 0.115,
           0.054, 0.094, 0.106, 0.076, 0.053, 0.106, 0.117, 0.101,
           0.056, 0.085, 0.072, 0.110, 0.049, 0.114, 0.051, 0.097],
    DEL_tower    = [32200., 34100., 36100., 33200., 28800., 35000., 34700., 34000.,
                    32200., 29900., 32600., 33800., 30200., 28100., 30600., 34000.,
                    31100., 29800., 28300., 33600., 30800., 28400., 32500., 30500.,
                    32500., 30400., 29800., 28600., 33900., 31100., 30800., 31700.],
    DEL_blade    = [18600., 15700., 15500., 15700., 18500., 15800., 15700., 15400.,
                    18200., 15700., 15300., 15300., 18100., 15500., 15500., 15200.,
                    18300., 15500., 15200., 15600., 18400., 15400., 15400., 15400.,
                    19400., 16000., 15300., 15500., 18600., 15700., 18500., 16100.],
    DEL_bearing  = [2190., 2580., 2780., 2520., 2080., 2660., 2810., 2650.,
                    2120., 2760., 2640., 2570., 2240., 2630., 2560., 2560.,
                    2080., 2680., 2620., 2470., 2040., 2460., 2390., 2670.,
                    2250., 2770., 2360., 2480., 2260., 2880., 2180., 2650.],
    DEL_fairten1 = [75000., 104000., 76100., 83100., 64300., 88900., 87000., 65000.,
                    65200., 67900., 74400., 74300., 56500., 84600., 66800., 75300.,
                    62500., 67300., 80200., 75700., 61500., 60300., 77700., 72900.,
                    71600., 68200., 68100., 71500., 63500., 74900., 63100., 72400.],
    DEL_fairten2 = [17400., 40600., 21200., 24900., 10100., 34800., 24000., 19500.,
                    12900., 16000., 20600., 27800., 16900., 26800., 27600., 25100.,
                    13500., 23100., 32800., 21900., 12500., 16800., 32700., 15000.,
                    18100., 16000., 24400., 22300., 16300., 22600., 14800., 21200.],
    DEL_fairten3 = [17500., 23800., 16500., 25400., 12500., 24600., 20000., 19300.,
                    11800., 12800., 24500., 24900., 18800., 21500., 21600., 18600.,
                    13600., 18400., 20800., 13700., 11800., 16600., 30300., 16300.,
                    22600., 20400., 20500., 23200., 13300., 19300., 16900., 19700.],
)

DATA_34D6_S = dict(
    ws = [8.12, 7.11, 7.25, 7.27, 8.05, 7.13, 7.36,
          7.26, 8.01, 7.10, 7.09, 7.00, 7.97, 6.96,
          7.11, 6.82, 7.87, 7.02, 6.98, 7.28, 7.96,
          6.83, 7.24, 7.24, 8.18, 7.45, 7.27, 7.27,
          8.07, 7.12, 7.97, 7.34],
    TI = [0.048, 0.116, 0.081, 0.093, 0.050, 0.093, 0.086, 0.074,
          0.050, 0.072, 0.062, 0.093, 0.056, 0.092, 0.102, 0.097,
          0.054, 0.078, 0.085, 0.066, 0.053, 0.084, 0.095, 0.086,
          0.056, 0.075, 0.057, 0.094, 0.049, 0.095, 0.051, 0.082],
    DEL_tower = [46300, 54100, 54900, 52800, 49700, 52400, 54500, 53800,
                 50600, 46300, 51500, 54100, 49900, 44700, 47900, 52100,
                 50500, 47800, 43800, 54200, 51000, 47200, 48900, 48000,
                 53300, 49700, 49600, 43900, 57100, 50000, 50200, 48900],
    DEL_blade = [17200, 16200, 16300, 16200, 17100, 16600, 16500, 16000,
                 17200, 16300, 16100, 15800, 17000, 16300, 16200, 15700,
                 17300, 16100, 16000, 16100, 17400, 16200, 16200, 15800,
                 18200, 17000, 16100, 15900, 17200, 16500, 17200, 16500],
    DEL_bearing = [2880, 3400, 3490, 3290, 2970, 3410, 3640, 3420,
                   2920, 3310, 3200, 3480, 3030, 3270, 3200, 3380,
                   2910, 3210, 3170, 3440, 2980, 3190, 3130, 3180,
                   3170, 3490, 3200, 3050, 3350, 3390, 3000, 3290],
    DEL_fairten1 = [79400, 111000, 98100, 97400, 78700, 107000, 93700, 87900,
                    85400, 76000, 82300, 89900, 80700, 91400, 83200, 88500,
                    83300, 81200, 83700, 96700, 77900, 72500, 87100, 84200,
                    87400, 81100, 84000, 76100, 88900, 80000, 82400, 89500],
    DEL_fairten2 = [17200, 40200, 26000, 26300, 17600, 40800, 29400, 22200,
                    17600, 19700, 25200, 27600, 18000, 30800, 30500, 26100,
                    18300, 29000, 36200, 23300, 16800, 22000, 37800, 17700,
                    26500, 17600, 28300, 24200, 20100, 24900, 20600, 25500],
    DEL_fairten3 = [19500, 25700, 21400, 25200, 21400, 37900, 27300, 22000,
                    18100, 19200, 29000, 27500, 22600, 28700, 26100, 21000,
                    18600, 24500, 29600, 16300, 15500, 22200, 39800, 17500,
                    32200, 19300, 27900, 24300, 22400, 26300, 24900, 22100],
)

# ============================================================
# BUILD DATAFRAME (same logic as original)
# ============================================================
def build_df(layout):
    data_map = {"26d6": DATA_26D6, "34d6": DATA_34D6,
                "34d6_g": DATA_34D6_G, "34d6_s": DATA_34D6_S}
    data = data_map[layout]
    n = len(data["ws"])

    if layout == "26d6":
        wind_dir = np.zeros(n)
        yaw, gam_up = np.zeros(n), np.zeros(n)
        YD = np.zeros(n)
    elif layout == "34d6_g":
        wind_dir = np.zeros(n)
        yaw, gam_up = np.zeros(n), np.zeros(n)
        YD = np.ones(n) * 0.2
    else:  # 34d6 or 34d6_s
        wind_dir = np.ones(n) * 8.0
        yaw = [10.5, 0.0, 6.75, 0, 12, 9.5, 6.75, 0, 10.5, 9.75, 6.75, 0,
               10.5, 10.0, 6.75, 0, 10.5, 10, 7, 0, 10.5, 10, 7, 0,
               10.75, 10.25, 8, 0, 11.5, 10.75, 10.75, 0]
        gam_up = [0, 10.5, 9.5, 6.75, 0, 12, 9.75, 6.75, 0, 10.5, 10, 6.75,
                  0, 10.5, 10, 8.75, 0, 10.5, 10, 7, 0, 10.5, 10.25, 7,
                  0, 10.75, 10.75, 8, 0, 11.5, 0, 10.75]
        YD = np.ones(n) * 0.2

    turb = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4,
            1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 1, 2]

    is_s = (layout == "34d6_s")
    Hs    = np.ones(n) * (3.0 if is_s else 2.0)
    Tp    = np.ones(n) * (8.0 if is_s else 7.0)
    wvdir = np.ones(n) * (5.0 if is_s else 0.0)

    df = pd.DataFrame({
        "yaw0_deg": yaw, "Hs": Hs, "Tp": Tp, "wvdir": wvdir,
        "mean_wind": data["ws"], "TI_wind": data["TI"],
        "DD": np.ones(n) * 5.6, "YD": YD, "gamma_upstream": gam_up,
        "turb": turb, "wind_dir": wind_dir,
        "sin_wind_dir": np.sin(np.deg2rad(wind_dir)),
        "cos_wind_dir": np.cos(np.deg2rad(wind_dir)),
        **{REAL_COLS[t]: data[f"DEL_{t}"] for t in TARGETS},
    })
    return df

# ============================================================
# INFERENCE (same as original)
# ============================================================
def predict_nn(ckpt_path, X_raw):
    ckpt    = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    x_mean  = np.asarray(ckpt["x_scaler_mean"],  dtype=np.float32)
    x_scale = np.asarray(ckpt["x_scaler_scale"], dtype=np.float32)
    y_mean  = float(np.asarray(ckpt["y_scaler_mean"]).ravel()[0])
    y_scale = float(np.asarray(ckpt["y_scaler_scale"]).ravel()[0])
    X_t     = torch.from_numpy(((X_raw - x_mean) / x_scale).astype(np.float32))
    model   = MLPUncertainty(n_in=X_t.shape[1])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    with torch.no_grad():
        mu_std, logvar_std = model(X_t)
    mu_real    = mu_std.numpy().ravel() * y_scale + y_mean
    sigma_real = np.sqrt(np.exp(logvar_std.numpy().ravel())) * y_scale
    return mu_real.astype(np.float64), sigma_real.astype(np.float64)


def predict_gpr(gpr_path, X_raw):
    gpr_model = joblib.load(gpr_path)
    X_scaled  = gpr_model.named_steps["scaler"].transform(X_raw)
    resid_hat, resid_std = gpr_model.named_steps["gpr"].predict(X_scaled, return_std=True)
    return resid_hat.astype(np.float64), resid_std.astype(np.float64)

# ============================================================
# RUN INFERENCE ON ALL LAYOUTS
# ============================================================
def run_all_layouts():
    """Run NN + GPR inference on all 4 layouts, return combined results."""
    all_results = {t: {"DEL": [], "pred_nn": [], "pred_gpr": [],
                       "nn_sigma": [], "gpr_sigma": [], "total_sigma": [],
                       "layout": []}
                   for t in TARGETS}

    for layout in LAYOUTS:
        print(f"\n{'='*60}")
        print(f"  Layout: {layout}")
        print(f"{'='*60}")
        df = build_df(layout)
        X_nn = df[NN_FEATURES].to_numpy(dtype=np.float32)

        for target in TARGETS:
            # NN
            mu, sigma = predict_nn(os.path.join(MODEL_DIR, PT_FILES[target]), X_nn)
            df[f"pred_nn_{target}"]  = mu
            df[f"nn_sigma_{target}"] = sigma

            # GPR
            Xgpr_df = df[["DD", "YD", "gamma_upstream", "yaw0_deg", "Hs", "Tp",
                          "wvdir", "mean_wind", "TI_wind", "turb",
                          "sin_wind_dir", "cos_wind_dir"]].copy()
            Xgpr_df.insert(0, "DEL_NN", mu)
            X_gpr = Xgpr_df[GPR_FEATURES].to_numpy(dtype=np.float64)
            resid_hat, resid_std = predict_gpr(
                os.path.join(MODEL_DIR, GPR_FILES[target]), X_gpr)

            pred_corr  = mu - resid_hat
            total_sig  = np.sqrt(sigma**2 + resid_std**2)

            # Store
            real = df[REAL_COLS[target]].to_numpy(dtype=np.float64)
            all_results[target]["DEL"].append(real)
            all_results[target]["pred_nn"].append(mu)
            all_results[target]["pred_gpr"].append(pred_corr)
            all_results[target]["nn_sigma"].append(sigma)
            all_results[target]["gpr_sigma"].append(resid_std)
            all_results[target]["total_sigma"].append(total_sig)
            all_results[target]["layout"].append(np.full(len(real), layout))

            print(f"  {target}: done")

    # Concatenate
    for t in TARGETS:
        for k in all_results[t]:
            all_results[t][k] = np.concatenate(all_results[t][k])

    return all_results


# ============================================================
# CALIBRATION METRICS
# ============================================================
from scipy.stats import norm

def compute_calibration(results):
    """Compute calibration metrics for each target across all samples."""

    # Confidence levels to evaluate
    conf_levels = np.arange(0.05, 1.00, 0.05)  # 5%, 10%, ..., 95%
    z_values = norm.ppf(0.5 + conf_levels / 2)  # two-sided z-scores

    calib_data = {}

    print(f"\n{'#'*80}")
    print(f"  CALIBRATION ANALYSIS — {len(results['tower']['DEL'])} samples "
          f"({len(LAYOUTS)} layouts × 32 turbines)")
    print(f"{'#'*80}")

    for target in TARGETS:
        DEL       = results[target]["DEL"]
        pred_gpr  = results[target]["pred_gpr"]
        pred_nn   = results[target]["pred_nn"]
        nn_sig    = results[target]["nn_sigma"]
        gpr_sig   = results[target]["gpr_sigma"]
        total_sig = results[target]["total_sigma"]
        layouts   = results[target]["layout"]

        err_gpr  = pred_gpr - DEL
        err_nn   = pred_nn  - DEL
        abs_err  = np.abs(err_gpr)                 # used ONLY for coverage / reliability
        z_scores = err_gpr / (total_sig + EPS)     # SIGNED standardized residuals (for histogram)

        # ---- Coverage at key levels (two-sided => |err| <= k*sigma) ----
        cov_1s = np.mean(abs_err <= 1 * total_sig) * 100
        cov_2s = np.mean(abs_err <= 2 * total_sig) * 100
        cov_3s = np.mean(abs_err <= 3 * total_sig) * 100

        # ---- Reliability diagram data (two-sided coverage) ----
        observed_cov = []
        for z in z_values:
            observed_cov.append(np.mean(abs_err <= z * total_sig))
        observed_cov = np.array(observed_cov)

        # ---- Miscalibration area (MCE) ----
        #   = average |observed - expected| across confidence levels
        mce = np.mean(np.abs(observed_cov - conf_levels))

        # ---- Sharpness: mean total_sigma (lower = sharper) ----
        sharpness = np.mean(total_sig)
        sharpness_rel = sharpness / np.mean(DEL) * 100

        # ---- NLL (negative log-likelihood under Gaussian assumption) ----
        nll = 0.5 * np.mean(np.log(2 * np.pi * total_sig**2) + (err_gpr / total_sig)**2)

        # ---- MAE & bias ----
        mae_nn  = np.mean(np.abs(err_nn))
        mae_gpr = np.mean(abs_err)
        bias    = np.mean(err_gpr)

        # ---- Per-layout coverage ----
        unique_layouts = np.unique(layouts)

        calib_data[target] = {
            "conf_levels": conf_levels,
            "observed_cov": observed_cov,
            "z_scores": z_scores,   # SIGNED
        }

        print(f"\n{'='*60}")
        print(f"  {target.upper()}")
        print(f"{'='*60}")
        print(f"  N samples:          {len(DEL)}")
        print(f"  Mean DEL:           {np.mean(DEL):.0f}")
        print(f"  MAE (NN):           {mae_nn:.0f}  ({mae_nn/np.mean(DEL)*100:.1f}%)")
        print(f"  MAE (NN+GPR):       {mae_gpr:.0f}  ({mae_gpr/np.mean(DEL)*100:.1f}%)")
        print(f"  Bias (NN+GPR):      {bias:.0f}  ({bias/np.mean(DEL)*100:.1f}%)")
        print(f"  ---")
        print(f"  Mean nn_sigma:      {np.mean(nn_sig):.0f}  ({np.mean(nn_sig)/np.mean(DEL)*100:.1f}%)")
        print(f"  Mean gpr_sigma:     {np.mean(gpr_sig):.0f}  ({np.mean(gpr_sig)/np.mean(DEL)*100:.1f}%)")
        print(f"  Mean total_sigma:   {sharpness:.0f}  ({sharpness_rel:.1f}%)")
        print(f"  Ratio gpr/nn_sig:   {np.mean(gpr_sig/nn_sig):.1f}x")
        print(f"  ---")
        print(f"  Coverage (1σ):      {cov_1s:.1f}%  (ideal: 68.3%)")
        print(f"  Coverage (2σ):      {cov_2s:.1f}%  (ideal: 95.4%)")
        print(f"  Coverage (3σ):      {cov_3s:.1f}%  (ideal: 99.7%)")
        print(f"  MCE:                {mce:.3f}  (0 = perfect calibration)")
        print(f"  NLL (Gaussian):     {nll:.3f}")
        print(f"  ---")
        print(f"  Per-layout coverage (1σ / 2σ):")
        for lay in unique_layouts:
            mask = (layouts == lay)
            c1 = np.mean(abs_err[mask] <= total_sig[mask]) * 100
            c2 = np.mean(abs_err[mask] <= 2 * total_sig[mask]) * 100
            print(f"    {lay:8s}:  {c1:5.1f}%  /  {c2:5.1f}%")

    return calib_data


# ============================================================
# PLOTS
# ============================================================
FS_TITLE          = 24
FS_LABEL          = 22
FS_TICK           = 16
FS_LEGEND         = 16
FS_LEGEND_SMALL   = 12
FS_ANNOT          = 14
FS_SUPTITLE       = 26


def plot_reliability_diagrams(calib_data, out_path):
    """Reliability diagram: expected vs observed coverage for each target.
    Legend only on first subplot (all others identical).
    No inline annotations for 1sigma/2sigma coverage."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("Reliability Diagrams — NN+GPR Uncertainty Calibration",
                 fontsize=FS_SUPTITLE, y=0.98)

    for idx, target in enumerate(TARGETS):
        ax  = axes.flatten()[idx]
        row = idx // 3
        cd  = calib_data[target]
        conf = cd["conf_levels"]
        obs  = cd["observed_cov"]

        ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Perfect calibration', zorder=1)
        ax.fill_between(conf, conf, obs, alpha=0.2, color='C3', label='Miscalibration area')
        ax.plot(conf, obs, 'o-', color='C0', lw=2, markersize=5, label='Observed', zorder=2)

        # x-label solo sull'ultima riga
        if row == 1:
            ax.set_xlabel("Expected confidence level", fontsize=FS_LABEL)
        else:
            ax.set_xlabel("")
            ax.set_xticklabels([])

        ax.set_ylabel("Observed coverage", fontsize=FS_LABEL)
        ax.set_title(target, fontsize=FS_TITLE)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=FS_TICK)

        # Legenda solo sul primo subplot
        if idx == 0:
            ax.legend(fontsize=FS_LEGEND, loc='upper left')

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"\nReliability diagram saved: {out_path}")
    plt.show()


def plot_zscore_histograms(calib_data, out_path):
    """Histogram of SIGNED standardized residuals (z-scores) vs standard normal.
    z = (y_hat - y) / sigma_tot, so a shifted histogram reveals systematic bias.
    Fixed common bin edges across all subplots for direct comparison.
    Legend only on first subplot; x-label always on last row,
    expanded formula only on first column; y-label only on first column."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("Standardized Residuals (z-scores) — NN+GPR",
                 fontsize=FS_SUPTITLE, y=0.98)

    z_grid = np.linspace(-5, 5, 200)
    gauss_pdf = norm.pdf(z_grid)

    # Common, fixed bin edges so every subplot is directly comparable
    bin_edges = np.linspace(-5, 5, 41)  # 40 bins, width 0.25

    for idx, target in enumerate(TARGETS):
        ax  = axes.flatten()[idx]
        row = idx // 3
        col = idx %  3
        z   = calib_data[target]["z_scores"]   # SIGNED — do NOT symmetrize

        ax.hist(z, bins=bin_edges, density=True, alpha=0.6, color='C0',
                edgecolor='white', label='Observed')
        ax.plot(z_grid, gauss_pdf, 'k-', lw=2, label='N(0,1)')

        # Mean of the standardized residuals: highlights the bias direction
        z_mean = np.mean(z)
        ax.axvline(z_mean, color='C1', ls='-', lw=2,
                   label=fr'mean $z$ = {z_mean:+.2f}')

        ax.axvline(-2, color='C3', ls=':', lw=1)
        ax.axvline( 2, color='C3', ls=':', lw=1, label=r'$\pm 2\sigma$')
        ax.axvline(-1, color='C2', ls=':', lw=1)
        ax.axvline( 1, color='C2', ls=':', lw=1, label=r'$\pm 1\sigma$')

        # x-label sempre presente sull'ultima riga (formula estesa solo prima colonna)
        if row == 1:
            if col == 0:
                ax.set_xlabel(r"$z = (\hat{y} - y) / \sigma_\mathrm{tot}$",
                              fontsize=FS_LABEL)
            else:
                ax.set_xlabel(r"$z$", fontsize=FS_LABEL)

        # y-label solo sulla prima colonna
        if col == 0:
            ax.set_ylabel("Density", fontsize=FS_LABEL)
        else:
            ax.set_ylabel("")

        ax.set_title(target, fontsize=FS_TITLE)
        ax.set_xlim([-5, 5])
        ax.tick_params(labelsize=FS_TICK)
        ax.grid(True, alpha=0.3)

        # Legenda solo sul primo subplot
        if idx == 0:
            ax.legend(fontsize=FS_LEGEND_SMALL)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"Z-score histograms saved: {out_path}")
    plt.show()


def plot_sigma_vs_error(calib_data, results, out_path):
    """Scatter: predicted total_sigma vs actual |error|.
    Legend only on first subplot, top-right, smaller font.
    x-label always on last row; y-label only on first column.
    Scientific notation on both axes."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(r"Predicted $\sigma_\mathrm{tot}$ vs Actual $|\hat{y}-y|$ — NN+GPR",
                 fontsize=FS_SUPTITLE, y=0.98)

    layout_colors = {"26d6": "C0", "34d6": "C1", "34d6_g": "C2", "34d6_s": "C3"}

    for idx, target in enumerate(TARGETS):
        ax  = axes.flatten()[idx]
        row = idx // 3
        col = idx %  3
        r = results[target]
        abs_err   = np.abs(r["pred_gpr"] - r["DEL"])
        total_sig = r["total_sigma"]
        layouts   = r["layout"]

        for lay in LAYOUTS:
            mask = (layouts == lay)
            if mask.sum() > 0:
                ax.scatter(total_sig[mask], abs_err[mask], c=layout_colors[lay],
                          label=lay, s=40, alpha=0.7, edgecolors='k', linewidths=0.3)

        lim = max(total_sig.max(), abs_err.max()) * 1.1
        ax.plot([0, lim], [0, lim],     'k--', lw=1.5,
                label=r'$|\hat{y}-y| = \sigma_\mathrm{tot}$')
        ax.plot([0, lim], [0, 2 * lim], 'k:',  lw=1.0,
                label=r'$|\hat{y}-y| = 2\sigma_\mathrm{tot}$')

        # x-label sempre sull'ultima riga
        if row == 1:
            ax.set_xlabel(r"$\sigma_\mathrm{tot}$ (predicted)", fontsize=FS_LABEL)

        # y-label solo sulla prima colonna
        if col == 0:
            ax.set_ylabel(r"$|\hat{y} - y|$", fontsize=FS_LABEL)
        else:
            ax.set_ylabel("")

        ax.set_title(target, fontsize=FS_TITLE)
        ax.set_xlim([0, lim])
        ax.set_ylim([0, lim])
        ax.set_aspect('equal')
        ax.tick_params(labelsize=FS_TICK)
        ax.grid(True, alpha=0.3)

        # Notazione scientifica su entrambi gli assi
        ax.ticklabel_format(style='sci', axis='both', scilimits=(0, 0))
        ax.xaxis.get_offset_text().set_fontsize(FS_TICK)
        ax.yaxis.get_offset_text().set_fontsize(FS_TICK)

        # Legenda solo sul primo subplot, in alto a destra, più piccolina
        if idx == 0:
            ax.legend(fontsize=FS_LEGEND_SMALL, loc='upper right')

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"Sigma vs Error plot saved: {out_path}")
    plt.show()


# ============================================================
# MAIN
# ============================================================
def main():
    # 1. Run inference on all layouts
    results = run_all_layouts()

    # 2. Compute calibration metrics
    calib_data = compute_calibration(results)

    # 3. Plots
    plot_reliability_diagrams(calib_data,
        os.path.join(MODEL_DIR, "calibration_reliability_diagrams.png"))

    plot_zscore_histograms(calib_data,
        os.path.join(MODEL_DIR, "calibration_zscore_histograms.png"))

    plot_sigma_vs_error(calib_data, results,
        os.path.join(MODEL_DIR, "calibration_sigma_vs_error.png"))

    print("\n✓ Done!")


if __name__ == "__main__":
    main()