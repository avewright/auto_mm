"""Standalone LightGBM experiments - no imports from batch4."""
import os, sys, time, traceback
import numpy as np, pandas as pd
import xgboost as xgb
import lightgbm as lgb
import warnings
from sklearn.metrics import brier_score_loss
from sklearn.isotonic import IsotonicRegression
from scipy.interpolate import UnivariateSpline

warnings.filterwarnings("ignore")
np.random.seed(42)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from run_experiments import load_data, log_experiment, BASELINE_PARAM, BASELINE_ROUNDS
from run_batch2 import build_features_v2

LOG_FILE = os.path.join(SCRIPT_DIR, "experiments.tsv")

BEST_V2 = [
    "men_women",
    "T1_seed", "T2_seed", "Seed_diff",
    "T1_avg_Score", "T1_avg_FGA", "T1_avg_OR", "T1_avg_DR", "T1_avg_Blk", "T1_avg_PF",
    "T1_avg_opponent_FGA", "T1_avg_opponent_Blk", "T1_avg_opponent_PF", "T1_avg_PointDiff",
    "T2_avg_Score", "T2_avg_FGA", "T2_avg_OR", "T2_avg_DR", "T2_avg_Blk", "T2_avg_PF",
    "T2_avg_opponent_FGA", "T2_avg_opponent_Blk", "T2_avg_opponent_PF", "T2_avg_PointDiff",
    "T1_elo", "T2_elo", "elo_diff",
    "T1_quality", "T2_quality",
    "T1_win_pct", "T2_win_pct", "diff_win_pct",
    "diff_quality", "diff_PointDiff",
    "diff_rank_mean",
]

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


def get_valid_data(tourney_data, features):
    valid_seasons = sorted(
        tourney_data.dropna(subset=features)
        .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
    )
    td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
    td[features] = td[features].fillna(0)
    return td, valid_seasons


def run_lgbm_loso(tourney_data, features, lgb_params, num_rounds, calibration="isotonic"):
    td, valid_seasons = get_valid_data(tourney_data, features)
    
    oof_preds, oof_targets, oof_seasons = [], [], []
    
    for i, oof_season in enumerate(valid_seasons):
        x_train = td.loc[td["Season"] != oof_season, features].values
        y_train = td.loc[td["Season"] != oof_season, "PointDiff"].values
        x_val = td.loc[td["Season"] == oof_season, features].values
        y_val = td.loc[td["Season"] == oof_season, "PointDiff"].values
        
        dtrain = lgb.Dataset(x_train, label=y_train, free_raw_data=False)
        model = lgb.train(lgb_params, dtrain, num_boost_round=num_rounds)
        preds = model.predict(x_val)
        
        oof_preds += list(preds)
        oof_targets += list(y_val)
        oof_seasons += [oof_season] * len(y_val)
        
        if (i+1) % 5 == 0:
            print(f"    LGB fold {i+1}/{len(valid_seasons)}", flush=True)
    
    oof_preds = np.array(oof_preds)
    oof_targets = np.array(oof_targets)
    oof_seasons = np.array(oof_seasons)
    oof_labels = (oof_targets > 0).astype(int)
    
    if calibration == "isotonic":
        iso = IsotonicRegression(out_of_bounds='clip')
        iso.fit(oof_preds, oof_labels)
        probs = np.clip(iso.predict(oof_preds), 0.01, 0.99)
    elif calibration == "spline":
        t = 25
        dat = sorted(zip(oof_preds, oof_labels), key=lambda x: x[0])
        pred_sorted, label_sorted = zip(*dat)
        spline = UnivariateSpline(np.clip(pred_sorted, -t, t), label_sorted, k=5)
        probs = np.clip(spline(np.clip(oof_preds, -t, t)), 0.01, 0.99)
    else:
        probs = 1 / (1 + np.exp(-oof_preds / 10))
    
    overall_brier = brier_score_loss(oof_labels, probs)
    season_briers = {}
    for s in valid_seasons:
        mask = oof_seasons == s
        if mask.sum() > 0:
            season_briers[s] = brier_score_loss(oof_labels[mask], probs[mask])
    
    return overall_brier, season_briers


def run_ensemble_loso(tourney_data, features, xgb_param, xgb_rounds, 
                      lgb_params, lgb_rounds, blend_weights=(0.5, 0.5)):
    td, valid_seasons = get_valid_data(tourney_data, features)
    
    oof_xgb, oof_lgb, oof_targets, oof_seasons = [], [], [], []
    
    for i, oof_season in enumerate(valid_seasons):
        x_train = td.loc[td["Season"] != oof_season, features].values
        y_train = td.loc[td["Season"] != oof_season, "PointDiff"].values
        x_val = td.loc[td["Season"] == oof_season, features].values
        y_val = td.loc[td["Season"] == oof_season, "PointDiff"].values
        
        # XGBoost
        dtrain = xgb.DMatrix(x_train, label=y_train)
        dval = xgb.DMatrix(x_val, label=y_val)
        xgb_model = xgb.train(params=xgb_param, dtrain=dtrain, num_boost_round=xgb_rounds)
        xgb_preds = xgb_model.predict(dval)
        
        # LightGBM
        lgb_dtrain = lgb.Dataset(x_train, label=y_train, free_raw_data=False)
        lgb_model = lgb.train(lgb_params, lgb_dtrain, num_boost_round=lgb_rounds)
        lgb_preds = lgb_model.predict(x_val)
        
        oof_xgb += list(xgb_preds)
        oof_lgb += list(lgb_preds)
        oof_targets += list(y_val)
        oof_seasons += [oof_season] * len(y_val)
        
        if (i+1) % 5 == 0:
            print(f"    Ensemble fold {i+1}/{len(valid_seasons)}", flush=True)
    
    oof_xgb = np.array(oof_xgb)
    oof_lgb = np.array(oof_lgb)
    oof_preds = blend_weights[0] * oof_xgb + blend_weights[1] * oof_lgb
    oof_targets = np.array(oof_targets)
    oof_seasons = np.array(oof_seasons)
    oof_labels = (oof_targets > 0).astype(int)
    
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(oof_preds, oof_labels)
    probs = np.clip(iso.predict(oof_preds), 0.01, 0.99)
    
    overall_brier = brier_score_loss(oof_labels, probs)
    season_briers = {}
    for s in valid_seasons:
        mask = oof_seasons == s
        if mask.sum() > 0:
            season_briers[s] = brier_score_loss(oof_labels[mask], probs[mask])
    
    return overall_brier, season_briers


if __name__ == "__main__":
    # Remove crashed entries  
    if os.path.exists(LOG_FILE):
        df = pd.read_csv(LOG_FILE, sep="\t")
        crashed = df["experiment"].isin(["exp36_lgbm_isotonic", "exp37_lgbm_spline", "exp38_ensemble"])
        if crashed.any():
            df = df[~crashed]
            df.to_csv(LOG_FILE, sep="\t", index=False)
            print(f"Removed {crashed.sum()} crashed entries")
    
    print("Loading data...", flush=True)
    t0 = time.time()
    regular_results, tourney_results, seeds = load_data()
    tourney_data, regular_data = build_features_v2(regular_results, tourney_results, seeds)
    print(f"Features built in {time.time()-t0:.1f}s", flush=True)
    print(f"LightGBM {lgb.__version__}", flush=True)
    
    # Exp 36
    print("\n" + "="*60, flush=True)
    print("exp36: LightGBM + isotonic", flush=True)
    print("="*60, flush=True)
    exp_t = time.time()
    try:
        brier, sb = run_lgbm_loso(tourney_data, BEST_V2, LGB_PARAMS, 800, "isotonic")
        el = time.time() - exp_t
        print(f"  Brier: {brier:.6f} | Time: {el:.1f}s", flush=True)
        log_experiment("exp36_lgbm_isotonic", brier,
                       "improved" if brier < 0.162657 else "no_improvement",
                       f"LightGBM + isotonic | {el:.0f}s | 35f")
    except Exception as e:
        print(f"  CRASHED: {e}", flush=True)
        traceback.print_exc()
        log_experiment("exp36_lgbm_isotonic", 1.0, "crash", str(e))
    
    # Exp 37
    print("\n" + "="*60, flush=True)
    print("exp37: LightGBM + spline", flush=True)
    print("="*60, flush=True)
    exp_t = time.time()
    try:
        brier, sb = run_lgbm_loso(tourney_data, BEST_V2, LGB_PARAMS, 800, "spline")
        el = time.time() - exp_t
        print(f"  Brier: {brier:.6f} | Time: {el:.1f}s", flush=True)
        log_experiment("exp37_lgbm_spline", brier,
                       "improved" if brier < 0.162657 else "no_improvement",
                       f"LightGBM + spline | {el:.0f}s | 35f")
    except Exception as e:
        print(f"  CRASHED: {e}", flush=True)
        traceback.print_exc()
        log_experiment("exp37_lgbm_spline", 1.0, "crash", str(e))
    
    # Exp 38
    print("\n" + "="*60, flush=True)
    print("exp38: XGB+LGB ensemble + isotonic", flush=True)
    print("="*60, flush=True)
    exp_t = time.time()
    try:
        brier, sb = run_ensemble_loso(
            tourney_data, BEST_V2, BASELINE_PARAM, BASELINE_ROUNDS,
            LGB_PARAMS, 800, blend_weights=(0.5, 0.5))
        el = time.time() - exp_t
        print(f"  Brier: {brier:.6f} | Time: {el:.1f}s", flush=True)
        log_experiment("exp38_ensemble", brier,
                       "improved" if brier < 0.162657 else "no_improvement",
                       f"XGB+LGB ensemble | {el:.0f}s | 35f")
    except Exception as e:
        print(f"  CRASHED: {e}", flush=True)
        traceback.print_exc()
        log_experiment("exp38_ensemble", 1.0, "crash", str(e))
    
    print(f"\nTotal: {time.time()-t0:.1f}s", flush=True)
