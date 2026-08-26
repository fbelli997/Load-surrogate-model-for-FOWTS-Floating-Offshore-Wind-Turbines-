import os
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import time

# ============================================================
# CONSTANTS
# ============================================================
LOGVAR_MIN = -12.0
LOGVAR_MAX =   4.0
EPS        =   1e-6

# ============================================================
# NN MODEL
# ============================================================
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
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "out")
os.makedirs(MODEL_DIR, exist_ok=True)

LAYOUT = "26d6"
# LAYOUT = "34d6"
# LAYOUT = "34d6_g"
# LAYOUT = "34d6_s"

OUT_CSV_DETAIL  = os.path.join(MODEL_DIR, f"comparison_new_sim_NN_GPR_detail_Total_control_{LAYOUT}.csv")
OUT_CSV_SUMMARY = os.path.join(MODEL_DIR, f"comparison_new_sim_NN_GPR_summary_Total_control_{LAYOUT}.csv")
OUT_PLOT_NN     = os.path.join(MODEL_DIR, f"error_map_{LAYOUT}_NN_baseline_gpr.png")
OUT_PLOT_GPR    = os.path.join(MODEL_DIR, f"error_map_{LAYOUT}_NN_GPR.png")

# ============================================================
# FEATURES
# ============================================================
NN_FEATURES = ["yaw0_deg", "Hs", "Tp", "wvdir", "mean_wind", "TI_wind", "wind_dir"]

GPR_FEATURES = [
    "DEL_NN", "DD", "YD", "gamma_upstream", "yaw0_deg",
    "Hs", "Tp", "wvdir", "mean_wind", "TI_wind", "turb", "sin_wind_dir", "cos_wind_dir",
]

TARGETS = ["tower", "blade", "bearing", "fairten1", "fairten2", "fairten3"]

REAL_COLS = {
    "tower":    "DEL_tower",
    "blade":    "DEL_blade",
    "bearing":  "DEL_bearing",
    "fairten1": "DEL_fairten1",
    "fairten2": "DEL_fairten2",
    "fairten3": "DEL_fairten3",
}

PT_FILES = {
    "tower":    "del_tower_uncertainty_grouped_wind_dir.pt",
    "blade":    "del_blade_uncertainty_grouped_wind_dir.pt",
    "bearing":  "del_bearing_uncertainty_grouped_wind_dir.pt",
    "fairten1": "del_fairten1_uncertainty_grouped_wind_dir.pt",
    "fairten2": "del_fairten2_uncertainty_grouped_wind_dir.pt",
    "fairten3": "del_fairten3_uncertainty_grouped_wind_dir.pt",
}

GPR_FILES = {
    "tower":    "gpr_residual_tower_wind_dir.joblib",
    "blade":    "gpr_residual_blade_wind_dir.joblib",
    "bearing":  "gpr_residual_bearing_wind_dir.joblib",
    "fairten1": "gpr_residual_fairten1_wind_dir.joblib",
    "fairten2": "gpr_residual_fairten2_wind_dir.joblib",
    "fairten3": "gpr_residual_fairten3_wind_dir.joblib",
}

# ============================================================
# LAYOUT COORDINATES
# ============================================================
COORDS_34D6 = [
    (5069.9, -4232.4), (6398.4, -4044.8), (7045.0, -2869.5), (8373.9, -2682.0),
    (4388.5, -3244.6), (5716.9, -3057.1), (6364.0, -1881.8), (7692.5, -1694.2),
    (3707.1, -2256.8), (5035.5, -2069.3), (5682.6,  -894.0), (7011.1,  -706.5),
    (3025.6, -1269.1), (4354.1, -1081.5), (5001.2,    93.8), (6329.6,   281.3),
    (2344.2,  -281.3), (3672.7,   -93.8), (4319.8,  1081.5), (5648.2,  1269.1),
    (1662.8,   706.5), (2991.3,   894.0), (3638.4,  2069.3), (4966.8,  2256.8),
    ( 981.4,  1694.2), (2309.9,  1881.8), (2956.9,  3057.1), (4285.4,  3244.6),
    ( 300.0,  2682.0), (1628.5,  2869.5), (2275.5,  4044.8), (3604.0,  4232.4),
]

COORDS_26D6 = [
    (4061.18, -4293.17), (5402.82, -4292.35), (6207.15, -3218.55), (7548.79, -3217.73),
    (3523.87, -3220.18), (4865.51, -3219.36), (5669.84, -2145.56), (7011.48, -2144.74),
    (2986.55, -2147.20), (4328.20, -2146.38), (5132.52, -1072.58), (6474.17, -1071.76),
    (2449.24, -1074.21), (3790.88, -1073.39), (4595.21,    0.41),  (5936.85,    1.23),
    (1911.93,   -1.23),  (3253.57,   -0.41),  (4057.90,  1073.39), (5399.54,  1074.21),
    (1374.62,  1071.76), (2716.26,  1072.58), (3520.59,  2146.38), (4862.23,  2147.20),
    ( 837.31,  2144.74), (2178.95,  2145.56), (2983.28,  3219.36), (4324.92,  3220.18),
    ( 300.00,  3217.73), (1641.64,  3218.55), (2445.97,  4292.35), (3787.61,  4293.17),
]

# ============================================================
# SIMULATION DATA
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
    ws = [
        8.12, 7.11, 7.25, 7.27, 8.05, 7.13, 7.36,
        7.26, 8.01, 7.10, 7.09, 7.00, 7.97, 6.96,
        7.11, 6.82, 7.87, 7.02, 6.98, 7.28, 7.96,
        6.83, 7.24, 7.24, 8.18, 7.45, 7.27, 7.27,
        8.07, 7.12, 7.97, 7.34],
    TI = [
        0.048, 0.116, 0.081, 0.093, 0.050, 0.093, 0.086, 0.074,
        0.050, 0.072, 0.062, 0.093, 0.056, 0.092, 0.102, 0.097,
        0.054, 0.078, 0.085, 0.066, 0.053, 0.084, 0.095, 0.086,
        0.056, 0.075, 0.057, 0.094, 0.049, 0.095, 0.051, 0.082],
    DEL_tower = [
        46300, 54100, 54900, 52800, 49700, 52400, 54500, 53800,
        50600, 46300, 51500, 54100, 49900, 44700, 47900, 52100,
        50500, 47800, 43800, 54200, 51000, 47200, 48900, 48000,
        53300, 49700, 49600, 43900, 57100, 50000, 50200, 48900],
    DEL_blade = [
        17200, 16200, 16300, 16200, 17100, 16600, 16500, 16000,
        17200, 16300, 16100, 15800, 17000, 16300, 16200, 15700,
        17300, 16100, 16000, 16100, 17400, 16200, 16200, 15800,
        18200, 17000, 16100, 15900, 17200, 16500, 17200, 16500],
    DEL_bearing = [
        2880, 3400, 3490, 3290, 2970, 3410, 3640, 3420,
        2920, 3310, 3200, 3480, 3030, 3270, 3200, 3380,
        2910, 3210, 3170, 3440, 2980, 3190, 3130, 3180,
        3170, 3490, 3200, 3050, 3350, 3390, 3000, 3290],
    DEL_fairten1 = [
        79400, 111000, 98100, 97400, 78700, 107000, 93700, 87900,
        85400,  76000, 82300, 89900, 80700,  91400, 83200, 88500,
        83300,  81200, 83700, 96700, 77900,  72500, 87100, 84200,
        87400,  81100, 84000, 76100, 88900,  80000, 82400, 89500],
    DEL_fairten2 = [
        17200, 40200, 26000, 26300, 17600, 40800, 29400, 22200,
        17600, 19700, 25200, 27600, 18000, 30800, 30500, 26100,
        18300, 29000, 36200, 23300, 16800, 22000, 37800, 17700,
        26500, 17600, 28300, 24200, 20100, 24900, 20600, 25500],
    DEL_fairten3 = [
        19500, 25700, 21400, 25200, 21400, 37900, 27300, 22000,
        18100, 19200, 29000, 27500, 22600, 28700, 26100, 21000,
        18600, 24500, 29600, 16300, 15500, 22200, 39800, 17500,
        32200, 19300, 27900, 24300, 22400, 26300, 24900, 22100],
)

# ============================================================
# BUILD DATAFRAME
# ============================================================
def build_df(layout):
    if layout == "26d6":
        data = DATA_26D6
    elif layout == "34d6_g":
        data = DATA_34D6_G
    elif layout == "34d6_s":
        data = DATA_34D6_S
    else:
        data = DATA_34D6

    n = len(data["ws"])

    if layout == "26d6":
        wind_dir = np.zeros(n)
        yaw      = np.zeros(n)
        gam_up   = np.zeros(n)
        YD       = np.zeros(n)
    elif layout == "34d6_g":
        wind_dir = np.zeros(n)
        yaw      = np.zeros(n)
        gam_up   = np.zeros(n)
        YD       = np.ones(n) * 0.2
    elif layout == "34d6_s":
        wind_dir = np.ones(n) * 8.0
        yaw      = [10.5, 0.0, 6.75, 0, 12, 9.5, 6.75,
                     0, 10.5, 9.75, 6.75, 0, 10.5, 10.0,
                    6.75, 0, 10.5, 10, 7, 0, 10.5, 10, 7, 0,
                    10.75, 10.25, 8, 0, 11.5, 10.75, 10.75, 0]
        gam_up   = [0, 10.5, 9.5, 6.75, 0, 12, 9.75,
                    6.75, 0, 10.5, 10, 6.75, 0, 10.5,
                    10, 8.75, 0, 10.5, 10, 7, 0, 10.5, 10.25, 7,
                    0, 10.75, 10.75, 8, 0, 11.5, 0, 10.75]
        YD       = np.ones(n) * 0.2
    else:  # 34d6
        wind_dir = np.ones(n) * 8.0
        yaw      = [10.5, 0.0, 6.75, 0, 12, 9.5, 6.75,
                     0, 10.5, 9.75, 6.75, 0, 10.5, 10.0,
                    6.75, 0, 10.5, 10, 7, 0, 10.5, 10, 7, 0,
                    10.75, 10.25, 8, 0, 11.5, 10.75, 10.75, 0]
        gam_up   = [0, 10.5, 9.5, 6.75, 0, 12, 9.75,
                    6.75, 0, 10.5, 10, 6.75, 0, 10.5,
                    10, 8.75, 0, 10.5, 10, 7, 0, 10.5, 10.25, 7,
                    0, 10.75, 10.75, 8, 0, 11.5, 0, 10.75]
        YD       = np.ones(n) * 0.2

    turb = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4,
            1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 1, 2]

    Hs    = np.ones(n) * (3.0 if layout == "34d6_s" else 2.0)
    Tp    = np.ones(n) * (8.0 if layout == "34d6_s" else 7.0)
    wvdir = np.ones(n) * (5.0 if layout == "34d6_s" else 0.0)

    df = pd.DataFrame({
        "yaw0_deg":       yaw,
        "Hs":             Hs,
        "Tp":             Tp,
        "wvdir":          wvdir,
        "mean_wind":      data["ws"],
        "TI_wind":        data["TI"],
        "DD":             np.ones(n) * 5.6,
        "YD":             YD,
        "gamma_upstream": gam_up,
        "turb":           turb,
        "wind_dir":       wind_dir,
        "sin_wind_dir":   np.sin(np.deg2rad(wind_dir)),
        "cos_wind_dir":   np.cos(np.deg2rad(wind_dir)),
        "DEL_tower":      data["DEL_tower"],
        "DEL_blade":      data["DEL_blade"],
        "DEL_bearing":    data["DEL_bearing"],
        "DEL_fairten1":   data["DEL_fairten1"],
        "DEL_fairten2":   data["DEL_fairten2"],
        "DEL_fairten3":   data["DEL_fairten3"],
    })
    if df.isna().any().any():
        raise ValueError("Valori mancanti nel dataframe.")
    return df

# ============================================================
# INFERENCE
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

    t0 = time.perf_counter()
    with torch.no_grad():
        mu_std, logvar_std = model(X_t)
    t1 = time.perf_counter()
    print(f"NN inference {len(X_t)} punti = {(t1-t0)*1e3:.2f} ms  "
          f"→ per turbina = {(t1-t0)/len(X_t)*1e3:.3f} ms")

    mu_real    = mu_std.numpy().ravel()    * y_scale + y_mean
    sigma_real = np.sqrt(np.exp(logvar_std.numpy().ravel())) * y_scale
    return mu_real.astype(np.float64), sigma_real.astype(np.float64)


def predict_gpr(gpr_path, X_raw):
    gpr_model = joblib.load(gpr_path)
    X_scaled  = gpr_model.named_steps["scaler"].transform(X_raw)

    t0 = time.perf_counter()
    resid_hat, resid_std = gpr_model.named_steps["gpr"].predict(X_scaled, return_std=True)
    t1 = time.perf_counter()
    print(f"GPR inference (mean+std) {len(X_scaled)} punti = {(t1-t0)*1e3:.2f} ms  "
          f"→ per turbina = {(t1-t0)/len(X_scaled)*1e3:.3f} ms")

    return resid_hat.astype(np.float64), resid_std.astype(np.float64)

# ============================================================
# METRICS
# ============================================================
def compute_metrics(real, pred):
    abs_err = np.abs(pred - real)
    pct_err = 100.0 * (pred - real) / (np.abs(real) + EPS)
    return {
        "MAE":     float(np.mean(abs_err)),
        "RMSE":    float(np.sqrt(np.mean((pred - real) ** 2))),
        "P90_abs": float(np.percentile(abs_err, 90)),
        "PctMAE":  float(np.mean(np.abs(pct_err))),
        "PctP90":  float(np.percentile(np.abs(pct_err), 90)),
    }

# ============================================================
# PLOT
# ============================================================
def plot_single_model(df, layout, model_label, pred_key_fmt, out_path):
    coords = COORDS_26D6 if layout == "26d6" else COORDS_34D6
    xs = np.array([c[0] for c in coords])
    ys = np.array([c[1] for c in coords])

    FS = 18

    fig, axes = plt.subplots(2, 3, figsize=(22, 14))
    fig.suptitle(f"Percentage Error — {model_label}", fontsize=24)
    axes_flat = axes.flatten()

    for idx, target in enumerate(TARGETS):
        ax   = axes_flat[idx]
        real = df[REAL_COLS[target]].to_numpy(dtype=np.float64)
        pred = df[pred_key_fmt.format(target)].to_numpy(dtype=np.float64)
        pct  = 100.0 * (pred - real) / (np.abs(real) + EPS)

        vmax = max(abs(pct.min()), abs(pct.max()), 5.0)
        norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        sc   = ax.scatter(xs, ys, c=pct, cmap=cm.RdBu_r, norm=norm,
                          s=300, edgecolors='k', linewidths=0.6, zorder=3)

        x_right = xs.max() - 0.05 * (xs.max() - xs.min())
        LBL_GAP = 10
        for i, (x, y) in enumerate(zip(xs, ys)):
            if x >= x_right:
                lbl_offset, lbl_ha, lbl_va = (0, LBL_GAP), 'center', 'bottom'
            else:
                lbl_offset, lbl_ha, lbl_va = (LBL_GAP, 0), 'left', 'center'
            ax.annotate(f"{pct[i]:+.0f}", (x, y),
                        textcoords="offset points", xytext=lbl_offset,
                        ha=lbl_ha, va=lbl_va, fontsize=16, color='black')

        cb = plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.04)
        cb.ax.tick_params(labelsize=FS)
        cb.set_label("err % (pred−real)/real", fontsize=FS)

        mae_pct = np.mean(np.abs(pct))
        ax.set_title(f"{target}  |  PctMAE = {mae_pct:.1f}%", fontsize=FS)
        ax.set_xlabel("X [m]", fontsize=FS)
        ax.set_ylabel("Y [m]", fontsize=FS, labelpad=-25)
        ax.tick_params(labelsize=FS)
        ax.set_aspect('equal')
        ax.grid(True, linestyle='--', alpha=0.4)

        x0 = xs.min()
        y0 = ys.max() - 200
        ax.annotate('', xy=(x0 + 600, y0), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='->', color='k', lw=2.0))
        ax.text(x0 + 300, y0 + 150, 'wind 0°', fontsize=11, color='k')

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    print(f"Plot salvato: {out_path}")
    plt.show()

# ============================================================
# MAIN
# ============================================================
def main():
    df = build_df(LAYOUT)

    # ------ 1. NN inference ------
    X_nn = df[NN_FEATURES].to_numpy(dtype=np.float32)
    for target in TARGETS:
        mu, sigma = predict_nn(os.path.join(MODEL_DIR, PT_FILES[target]), X_nn)
        df[f"pred_nn_{target}"]  = mu
        df[f"nn_sigma_{target}"] = sigma

    # ------ 2. GPR residual correction (+ uncertainty) ------
    summary_rows = []
    for target in TARGETS:
        Xgpr_df = df[["DD", "YD", "gamma_upstream", "yaw0_deg", "Hs", "Tp",
                       "wvdir", "mean_wind", "TI_wind", "turb",
                       "sin_wind_dir", "cos_wind_dir"]].copy()
        Xgpr_df.insert(0, "DEL_NN", df[f"pred_nn_{target}"].to_numpy(dtype=np.float64))
        X_gpr = Xgpr_df[GPR_FEATURES].to_numpy(dtype=np.float64)

        resid_hat, resid_std = predict_gpr(
            os.path.join(MODEL_DIR, GPR_FILES[target]), X_gpr
        )

        pred_nn   = df[f"pred_nn_{target}"].to_numpy(dtype=np.float64)
        real      = df[REAL_COLS[target]].to_numpy(dtype=np.float64)
        pred_corr = pred_nn - resid_hat
        df[f"pred_nn_gpr_{target}"] = pred_corr

        # ------ incertezza: NN (aleatoric) + GPR (epistemic) ------
        df[f"gpr_sigma_{target}"]   = resid_std
        df[f"total_sigma_{target}"] = np.sqrt(
            df[f"nn_sigma_{target}"].to_numpy(dtype=np.float64)**2 + resid_std**2
        )

        resid_reale = pred_nn - real
        print(f"\n{target}:")
        print(f"  residuo reale (pred_nn - real): {np.round(resid_reale, 1)}")
        print(f"  residuo predetto dal GPR:       {np.round(resid_hat, 1)}")
        print(f"  differenza:                     {np.round(resid_reale - resid_hat, 1)}")
        print(f"  incertezza NN (aleatoric):       {np.round(df[f'nn_sigma_{target}'].to_numpy(), 1)}")
        print(f"  incertezza GPR (epistemic):      {np.round(resid_std, 1)}")
        print(f"  incertezza totale:               {np.round(df[f'total_sigma_{target}'].to_numpy(), 1)}")

        m_nn   = compute_metrics(real, pred_nn)
        m_corr = compute_metrics(real, pred_corr)
        summary_rows.append({
            "target":                  target,
            "MAE_NN":                  m_nn["MAE"],
            "RMSE_NN":                 m_nn["RMSE"],
            "P90_abs_NN":              m_nn["P90_abs"],
            "PctMAE_NN":               m_nn["PctMAE"],
            "PctP90_NN":               m_nn["PctP90"],
            "MAE_NN_GPR":              m_corr["MAE"],
            "RMSE_NN_GPR":             m_corr["RMSE"],
            "P90_abs_NN_GPR":          m_corr["P90_abs"],
            "PctMAE_NN_GPR":           m_corr["PctMAE"],
            "PctP90_NN_GPR":           m_corr["PctP90"],
            "MAE_improvement_percent": 100.0 * (m_nn["MAE"] - m_corr["MAE"]) / (m_nn["MAE"] + 1e-12),
        })

    # ------ 3. Salva CSV ------
    summary_df  = pd.DataFrame(summary_rows)
    detail_cols = []
    for target in TARGETS:
        detail_cols += [
            REAL_COLS[target], f"pred_nn_{target}", f"pred_nn_gpr_{target}",
            f"nn_sigma_{target}", f"gpr_sigma_{target}", f"total_sigma_{target}",
        ]
    df[detail_cols].to_csv(OUT_CSV_DETAIL,  index=False)
    summary_df.to_csv(OUT_CSV_SUMMARY, index=False)

    print("\n=== SUMMARY NN vs NN+GPR ===")
    print(summary_df.to_string(index=False))
    print(f"\nDetail CSV:  {OUT_CSV_DETAIL}")
    print(f"Summary CSV: {OUT_CSV_SUMMARY}")
    print("\n=== DETAIL PREVIEW ===")
    print(df[detail_cols].to_string(index=False))

    # ------ 4. Plot mappe errore ------
    plot_single_model(df, LAYOUT, "NN",      "pred_nn_{}",     OUT_PLOT_NN)
    plot_single_model(df, LAYOUT, "NN+GPR",  "pred_nn_gpr_{}", OUT_PLOT_GPR)


if __name__ == "__main__":
    main()