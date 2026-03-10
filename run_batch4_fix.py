"""Rerun crashed LightGBM experiments from batch 4."""
import os, sys, time, traceback
import numpy as np, pandas as pd
import warnings
warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from run_experiments import load_data, log_experiment, BASELINE_PARAM, BASELINE_ROUNDS
from run_batch2 import build_features_v2
from run_batch4 import (run_lgbm_loso, run_ensemble_loso, BEST_V2)

LOG_FILE = os.path.join(SCRIPT_DIR, "experiments.tsv")

LGB_PARAMS = {
    "objective": "regression",
    "metric": "mse",
    "learning_rate": 0.01,
    "num_leaves": 31,
    "min_child_samples": 10,
    "subsample": 0.6,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "seed": 42,
    "verbose": -1,
}

# Remove crashed entries
if os.path.exists(LOG_FILE):
    df = pd.read_csv(LOG_FILE, sep="\t")
    crashed = df["experiment"].isin(["exp36_lgbm_isotonic", "exp37_lgbm_spline", "exp38_ensemble"])
    if crashed.any():
        df = df[~crashed]
        df.to_csv(LOG_FILE, sep="\t", index=False)
        print(f"Removed {crashed.sum()} crashed entries")

print("Loading data...")
t0 = time.time()
regular_results, tourney_results, seeds = load_data()
tourney_data, regular_data = build_features_v2(regular_results, tourney_results, seeds)
print(f"Features built in {time.time()-t0:.1f}s")

# Exp 36: LightGBM + isotonic
print("\n" + "="*60)
print("exp36_lgbm_isotonic: LightGBM + isotonic calibration")
print("="*60)
exp_t0 = time.time()
try:
    brier, season_briers = run_lgbm_loso(tourney_data, BEST_V2, LGB_PARAMS, 800, "isotonic")
    elapsed = time.time() - exp_t0
    print(f"  Brier: {brier:.6f} | Time: {elapsed:.1f}s")
    log_experiment("exp36_lgbm_isotonic", brier, 
                   "improved" if brier < 0.162657 else "no_improvement",
                   f"LightGBM + isotonic calibration | {elapsed:.0f}s | 35f")
except Exception as e:
    print(f"  CRASHED: {e}")
    traceback.print_exc()

# Exp 37: LightGBM + spline
print("\n" + "="*60)
print("exp37_lgbm_spline: LightGBM + spline calibration")
print("="*60)
exp_t0 = time.time()
try:
    brier, season_briers = run_lgbm_loso(tourney_data, BEST_V2, LGB_PARAMS, 800, "spline")
    elapsed = time.time() - exp_t0
    print(f"  Brier: {brier:.6f} | Time: {elapsed:.1f}s")
    log_experiment("exp37_lgbm_spline", brier,
                   "improved" if brier < 0.162657 else "no_improvement",
                   f"LightGBM + spline calibration | {elapsed:.0f}s | 35f")
except Exception as e:
    print(f"  CRASHED: {e}")
    traceback.print_exc()

# Exp 38: XGB+LGB ensemble
print("\n" + "="*60)
print("exp38_ensemble: XGBoost + LightGBM ensemble + isotonic")
print("="*60)
exp_t0 = time.time()
try:
    brier, season_briers = run_ensemble_loso(
        tourney_data, BEST_V2, BASELINE_PARAM, BASELINE_ROUNDS,
        LGB_PARAMS, 800, blend_weights=(0.5, 0.5))
    elapsed = time.time() - exp_t0
    print(f"  Brier: {brier:.6f} | Time: {elapsed:.1f}s")
    log_experiment("exp38_ensemble", brier,
                   "improved" if brier < 0.162657 else "no_improvement",
                   f"XGBoost + LightGBM ensemble | {elapsed:.0f}s | 35f")
except Exception as e:
    print(f"  CRASHED: {e}")
    traceback.print_exc()

print("\nDone!")
