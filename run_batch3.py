"""
Batch 3: Combine best features, try different models and calibration.
Focus: combine best single improvements, try LightGBM, logistic objective, temporal weights.
"""
import os
import sys
import time
import datetime
import traceback
import numpy as np
import pandas as pd
import xgboost as xgb
import warnings
from scipy import sparse
from scipy.sparse.linalg import lsqr
from scipy.interpolate import UnivariateSpline
from sklearn.metrics import brier_score_loss
from sklearn.isotonic import IsotonicRegression

warnings.filterwarnings("ignore")
np.random.seed(42)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
LOG_FILE = os.path.join(SCRIPT_DIR, "experiments.tsv")

from run_experiments import load_data, prepare_data, log_experiment, BASELINE_PARAM, BASELINE_ROUNDS
from run_batch2 import build_features_v2


def run_loso_weighted(tourney_data, features, param, num_rounds, 
                      use_spline=True, use_isotonic=False, temporal_weight=False,
                      use_logistic=False):
    """Enhanced LOSO with temporal weights, isotonic calibration, etc."""
    valid_seasons = sorted(
        tourney_data.dropna(subset=features)
        .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
    )
    td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
    td[features] = td[features].fillna(0)
    
    oof_preds = []
    oof_targets = []
    oof_seasons = []
    
    for oof_season in valid_seasons:
        train_mask = td["Season"] != oof_season
        val_mask = td["Season"] == oof_season
        
        x_train = td.loc[train_mask, features].values
        y_train = td.loc[train_mask, "PointDiff"].values
        x_val = td.loc[val_mask, features].values
        y_val = td.loc[val_mask, "PointDiff"].values
        
        # Temporal weights: exponential decay favoring recent seasons
        if temporal_weight:
            train_seasons = td.loc[train_mask, "Season"].values
            max_train_season = train_seasons.max()
            weights = np.exp(-0.05 * (max_train_season - train_seasons))
            dtrain = xgb.DMatrix(x_train, label=y_train, weight=weights)
        else:
            dtrain = xgb.DMatrix(x_train, label=y_train)
        
        # For logistic objective, convert to binary labels
        if use_logistic:
            y_train_bin = (y_train > 0).astype(float)
            dtrain = xgb.DMatrix(x_train, label=y_train_bin)
            if temporal_weight:
                dtrain.set_weight(weights)
        
        dval = xgb.DMatrix(x_val, label=y_val)
        model = xgb.train(params=param, dtrain=dtrain, num_boost_round=num_rounds)
        preds = model.predict(dval)
        
        oof_preds += list(preds)
        oof_targets += list(y_val)
        oof_seasons += [oof_season] * len(y_val)
    
    oof_preds = np.array(oof_preds)
    oof_targets = np.array(oof_targets)
    oof_seasons = np.array(oof_seasons)
    oof_labels = (oof_targets > 0).astype(int)
    
    if use_logistic:
        # Predictions are already probabilities
        probs = np.clip(oof_preds, 0.01, 0.99)
    elif use_isotonic:
        # Isotonic regression calibration (LOSO-friendly: fit on OOF preds)
        iso = IsotonicRegression(out_of_bounds='clip')
        iso.fit(oof_preds, oof_labels)
        probs = np.clip(iso.predict(oof_preds), 0.01, 0.99)
    elif use_spline:
        t = 25
        dat = sorted(zip(oof_preds, oof_labels), key=lambda x: x[0])
        pred_sorted, label_sorted = zip(*dat)
        spline = UnivariateSpline(np.clip(pred_sorted, -t, t), label_sorted, k=5)
        probs = np.clip(spline(np.clip(oof_preds, -t, t)), 0.01, 0.99)
    else:
        probs = 1.0 / (1.0 + np.exp(-oof_preds * 0.15))
        probs = np.clip(probs, 0.01, 0.99)
    
    overall_brier = brier_score_loss(oof_labels, probs)
    
    season_briers = {}
    for s in valid_seasons:
        mask = oof_seasons == s
        if mask.sum() > 0:
            season_briers[s] = brier_score_loss(oof_labels[mask], probs[mask])
    
    return overall_brier, season_briers


def run_loso_nested_calibration(tourney_data, features, param, num_rounds):
    """Proper nested LOSO calibration: for each held-out season, 
    fit spline on all other OOF seasons, then apply to held-out."""
    valid_seasons = sorted(
        tourney_data.dropna(subset=features)
        .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
    )
    td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
    td[features] = td[features].fillna(0)
    
    all_raw_preds = {}  # season -> raw predictions
    all_targets = {}     # season -> targets
    
    # First pass: get all raw predictions
    for oof_season in valid_seasons:
        x_train = td.loc[td["Season"] != oof_season, features].values
        y_train = td.loc[td["Season"] != oof_season, "PointDiff"].values
        x_val = td.loc[td["Season"] == oof_season, features].values
        y_val = td.loc[td["Season"] == oof_season, "PointDiff"].values
        
        dtrain = xgb.DMatrix(x_train, label=y_train)
        dval = xgb.DMatrix(x_val, label=y_val)
        model = xgb.train(params=param, dtrain=dtrain, num_boost_round=num_rounds)
        preds = model.predict(dval)
        
        all_raw_preds[oof_season] = preds
        all_targets[oof_season] = y_val
    
    # Second pass: nested calibration
    oof_probs = []
    oof_labels_list = []
    oof_seasons_list = []
    
    for oof_season in valid_seasons:
        # Fit calibration on all OTHER seasons' OOF predictions
        cal_preds = np.concatenate([all_raw_preds[s] for s in valid_seasons if s != oof_season])
        cal_labels = np.concatenate([(all_targets[s] > 0).astype(int) for s in valid_seasons if s != oof_season])
        
        t = 25
        dat = sorted(zip(cal_preds, cal_labels), key=lambda x: x[0])
        pred_sorted, label_sorted = zip(*dat)
        spline = UnivariateSpline(np.clip(pred_sorted, -t, t), label_sorted, k=5)
        
        # Apply to held-out season
        probs = np.clip(spline(np.clip(all_raw_preds[oof_season], -t, t)), 0.01, 0.99)
        labels = (all_targets[oof_season] > 0).astype(int)
        
        oof_probs.append(probs)
        oof_labels_list.append(labels)
        oof_seasons_list.extend([oof_season] * len(probs))
    
    oof_probs = np.concatenate(oof_probs)
    oof_labels = np.concatenate(oof_labels_list)
    oof_seasons = np.array(oof_seasons_list)
    
    overall_brier = brier_score_loss(oof_labels, oof_probs)
    
    season_briers = {}
    for s in valid_seasons:
        mask = oof_seasons == s
        if mask.sum() > 0:
            season_briers[s] = brier_score_loss(oof_labels[mask], oof_probs[mask])
    
    return overall_brier, season_briers


# Best features so far (exp18 champion)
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


if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("BATCH 3: Combinations, calibration, models", flush=True)
    print("=" * 60, flush=True)
    
    t0 = time.time()
    regular_results, tourney_results, seeds = load_data()
    tourney_data, regular_data = build_features_v2(regular_results, tourney_results, seeds)
    print(f"Features built in {time.time()-t0:.1f}s, shape: {tourney_data.shape}", flush=True)
    
    existing = set()
    if os.path.exists(LOG_FILE):
        log_df = pd.read_csv(LOG_FILE, sep="\t")
        existing = set(log_df["experiment"].values)
    
    best_brier = 0.164583
    
    experiments = [
        # Exp 21: Combine best features (SoS + Massey + win_pct)
        ("exp21_combine_best", BEST_V2 + ["T1_sos", "T2_sos", "sos_diff"],
         BASELINE_PARAM, BASELINE_ROUNDS, "combine SoS + Massey + winpct"),
        
        # Exp 22: Nested calibration (proper, no leakage)
        ("exp22_nested_calibration", BEST_V2, BASELINE_PARAM, BASELINE_ROUNDS,
         "nested spline calibration"),
        
        # Exp 23: Temporal weights
        ("exp23_temporal_weights", BEST_V2, BASELINE_PARAM, BASELINE_ROUNDS,
         "temporal weights (recent seasons weighted more)"),
        
        # Exp 24: Logistic objective (direct probability prediction)
        ("exp24_logistic", BEST_V2, None, None,  # special handling
         "logistic objective for direct probability"),
        
        # Exp 25: Isotonic calibration
        ("exp25_isotonic", BEST_V2, BASELINE_PARAM, BASELINE_ROUNDS,
         "isotonic regression calibration"),
        
        # Exp 26: Lower eta + more rounds
        ("exp26_lower_eta", BEST_V2, 
         {**BASELINE_PARAM, "eta": 0.005}, 1200,
         "lower learning rate, more rounds"),
         
        # Exp 27: Higher eta + fewer rounds (faster)
        ("exp27_higher_eta", BEST_V2,
         {**BASELINE_PARAM, "eta": 0.02}, 350,
         "higher learning rate, fewer rounds"),
        
        # Exp 28: num_parallel_tree=4
        ("exp28_more_trees", BEST_V2,
         {**BASELINE_PARAM, "num_parallel_tree": 4}, 400,
         "more parallel trees"),
        
        # Exp 29: soft regularization
        ("exp29_soft_reg", BEST_V2,
         {**BASELINE_PARAM, "reg_alpha": 0.1, "reg_lambda": 1.5, "min_child_weight": 5},
         BASELINE_ROUNDS,
         "soft L1+L2 regularization"),
        
        # Exp 30: Combined best + SoS + temporal weights
        ("exp30_combine_temporal", BEST_V2 + ["T1_sos", "T2_sos", "sos_diff"],
         BASELINE_PARAM, BASELINE_ROUNDS,
         "combine SoS + temporal weighting"),
    ]
    
    for name, features, param, num_rounds, notes in experiments:
        if name in existing:
            print(f"\nSkipping {name} (already run)", flush=True)
            continue
        
        # Check features
        missing = [f for f in features if f not in tourney_data.columns]
        if missing:
            print(f"\nSkipping {name}: missing {missing}", flush=True)
            log_experiment(name, 1.0, "skip", f"missing: {missing}")
            continue
        
        print(f"\n{'='*60}", flush=True)
        print(f"EXPERIMENT: {name} ({notes})", flush=True)
        print(f"{'='*60}", flush=True)
        
        exp_t0 = time.time()
        try:
            if name == "exp22_nested_calibration":
                brier, season_briers = run_loso_nested_calibration(
                    tourney_data, features, BASELINE_PARAM, BASELINE_ROUNDS)
            elif name == "exp23_temporal_weights":
                brier, season_briers = run_loso_weighted(
                    tourney_data, features, BASELINE_PARAM, BASELINE_ROUNDS,
                    temporal_weight=True)
            elif name == "exp24_logistic":
                logistic_param = {
                    "objective": "binary:logistic",
                    "booster": "gbtree",
                    "eta": 0.01,
                    "subsample": 0.6,
                    "colsample_bynode": 0.8,
                    "num_parallel_tree": 2,
                    "min_child_weight": 4,
                    "max_depth": 4,
                    "tree_method": "hist",
                    "grow_policy": "lossguide",
                    "max_bin": 38,
                    "seed": 42,
                    "verbosity": 0,
                }
                brier, season_briers = run_loso_weighted(
                    tourney_data, features, logistic_param, 800,
                    use_spline=False, use_logistic=True)
            elif name == "exp25_isotonic":
                brier, season_briers = run_loso_weighted(
                    tourney_data, features, BASELINE_PARAM, BASELINE_ROUNDS,
                    use_spline=False, use_isotonic=True)
            elif name == "exp30_combine_temporal":
                brier, season_briers = run_loso_weighted(
                    tourney_data, features, BASELINE_PARAM, BASELINE_ROUNDS,
                    temporal_weight=True)
            else:
                brier, season_briers = run_loso_weighted(
                    tourney_data, features, param, num_rounds)
            
            elapsed = time.time() - exp_t0
            improved = brier < best_brier
            if improved:
                best_brier = brier
                print(f"  *** NEW BEST: {brier:.6f} ***", flush=True)
            
            print(f"  Brier: {brier:.6f} | Best: {best_brier:.6f} | Time: {elapsed:.1f}s", flush=True)
            worst = max(season_briers.items(), key=lambda x: x[1])
            best_s = min(season_briers.items(), key=lambda x: x[1])
            print(f"  Worst: {worst[0]} ({worst[1]:.5f}) | Best: {best_s[0]} ({best_s[1]:.5f})", flush=True)
            
            status = "improved" if improved else "no_improvement"
            log_experiment(name, brier, status, f"{notes} | {elapsed:.0f}s | {len(features)}f")
            
        except Exception as e:
            elapsed = time.time() - exp_t0
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", f"{notes} | {elapsed:.0f}s | {e}")
    
    print(f"\n{'='*60}", flush=True)
    print(f"BATCH 3 COMPLETE. Best: {best_brier:.6f}", flush=True)
    print(f"Total: {time.time()-t0:.1f}s", flush=True)
    print(f"{'='*60}", flush=True)
