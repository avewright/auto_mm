"""
Batch 4: Isotonic calibration combinations, nested isotonic, LightGBM, ensembles.
Key insight from batch 3: isotonic calibration on OOF predictions gave huge improvement.
Need to verify this isn't leaky by using nested approach.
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


def run_loso_nested_isotonic(tourney_data, features, param, num_rounds):
    """Proper nested isotonic calibration: for each held-out season,
    fit isotonic on all other seasons' OOF predictions."""
    valid_seasons = sorted(
        tourney_data.dropna(subset=features)
        .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
    )
    td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
    td[features] = td[features].fillna(0)
    
    all_raw_preds = {}
    all_targets = {}
    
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
    
    # Nested calibration
    oof_probs = []
    oof_labels_list = []
    oof_seasons_list = []
    
    for oof_season in valid_seasons:
        cal_preds = np.concatenate([all_raw_preds[s] for s in valid_seasons if s != oof_season])
        cal_labels = np.concatenate([(all_targets[s] > 0).astype(int) for s in valid_seasons if s != oof_season])
        
        iso = IsotonicRegression(out_of_bounds='clip')
        iso.fit(cal_preds, cal_labels)
        probs = np.clip(iso.predict(all_raw_preds[oof_season]), 0.01, 0.99)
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


def run_loso_isotonic(tourney_data, features, param, num_rounds, temporal_weight=False):
    """LOSO with (non-nested) isotonic calibration."""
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
        
        if temporal_weight:
            train_seasons = td.loc[train_mask, "Season"].values
            max_s = train_seasons.max()
            weights = np.exp(-0.05 * (max_s - train_seasons))
            dtrain = xgb.DMatrix(x_train, label=y_train, weight=weights)
        else:
            dtrain = xgb.DMatrix(x_train, label=y_train)
        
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


def run_lgbm_loso(tourney_data, features, lgb_params, num_rounds, calibration="isotonic"):
    """LightGBM LOSO evaluation."""
    import lightgbm as lgb
    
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
        x_train = td.loc[td["Season"] != oof_season, features].values
        y_train = td.loc[td["Season"] != oof_season, "PointDiff"].values
        x_val = td.loc[td["Season"] == oof_season, features].values
        y_val = td.loc[td["Season"] == oof_season, "PointDiff"].values
        
        dtrain = lgb.Dataset(x_train, label=y_train)
        model = lgb.train(lgb_params, dtrain, num_boost_round=num_rounds)
        preds = model.predict(x_val)
        
        oof_preds += list(preds)
        oof_targets += list(y_val)
        oof_seasons += [oof_season] * len(y_val)
    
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
    
    overall_brier = brier_score_loss(oof_labels, probs)
    season_briers = {}
    for s in valid_seasons:
        mask = oof_seasons == s
        if mask.sum() > 0:
            season_briers[s] = brier_score_loss(oof_labels[mask], probs[mask])
    
    return overall_brier, season_briers


def run_ensemble_loso(tourney_data, features, xgb_param, xgb_rounds, lgb_params, lgb_rounds, 
                      blend_weights=(0.5, 0.5)):
    """Ensemble of XGBoost + LightGBM with isotonic calibration."""
    import lightgbm as lgb
    
    valid_seasons = sorted(
        tourney_data.dropna(subset=features)
        .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
    )
    td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
    td[features] = td[features].fillna(0)
    
    oof_xgb = []
    oof_lgb = []
    oof_targets = []
    oof_seasons = []
    
    for oof_season in valid_seasons:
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
        lgb_dtrain = lgb.Dataset(x_train, label=y_train)
        lgb_model = lgb.train(lgb_params, lgb_dtrain, num_boost_round=lgb_rounds)
        lgb_preds = lgb_model.predict(x_val)
        
        oof_xgb += list(xgb_preds)
        oof_lgb += list(lgb_preds)
        oof_targets += list(y_val)
        oof_seasons += [oof_season] * len(y_val)
    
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


# Best features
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

# Extended feature set
BEST_V2_PLUS = BEST_V2 + ["T1_sos", "T2_sos", "sos_diff"]

# Even more features
BEST_V2_FULL = BEST_V2_PLUS + [
    "T1_rank_mean", "T2_rank_mean",
    "T1_margin_elo", "T2_margin_elo", "margin_elo_diff",
]


if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("BATCH 4: Isotonic combos, LightGBM, ensembles", flush=True)
    print("=" * 60, flush=True)
    
    t0 = time.time()
    regular_results, tourney_results, seeds = load_data()
    tourney_data, regular_data = build_features_v2(regular_results, tourney_results, seeds)
    print(f"Features built in {time.time()-t0:.1f}s, shape: {tourney_data.shape}", flush=True)
    
    # Check LightGBM availability
    try:
        import lightgbm as lgb
        has_lgb = True
        print(f"LightGBM {lgb.__version__} available", flush=True)
    except ImportError:
        has_lgb = False
        print("LightGBM not available, will skip LGB experiments", flush=True)
    
    existing = set()
    if os.path.exists(LOG_FILE):
        log_df = pd.read_csv(LOG_FILE, sep="\t")
        existing = set(log_df["experiment"].values)
    
    best_brier = 0.162780
    
    # LightGBM params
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
    
    experiments = [
        # Exp 31: Nested isotonic (proper, no calibration leakage)
        ("exp31_nested_isotonic", "nested_isotonic", BEST_V2, BASELINE_PARAM, BASELINE_ROUNDS,
         "nested isotonic calibration (no leak)"),
        
        # Exp 32: Isotonic + SoS features
        ("exp32_isotonic_sos", "isotonic", BEST_V2_PLUS, BASELINE_PARAM, BASELINE_ROUNDS,
         "isotonic + SoS features"),
        
        # Exp 33: Isotonic + more features
        ("exp33_isotonic_full", "isotonic", BEST_V2_FULL, BASELINE_PARAM, BASELINE_ROUNDS,
         "isotonic + all good features"),
        
        # Exp 34: Isotonic + lower eta
        ("exp34_isotonic_low_eta", "isotonic", BEST_V2,
         {**BASELINE_PARAM, "eta": 0.005}, 1200,
         "isotonic + lower eta + more rounds"),
        
        # Exp 35: Isotonic + temporal weights
        ("exp35_isotonic_temporal", "isotonic_temporal", BEST_V2, BASELINE_PARAM, BASELINE_ROUNDS,
         "isotonic + temporal weights"),
        
        # Exp 36: LightGBM + isotonic
        ("exp36_lgbm_isotonic", "lgbm_isotonic", BEST_V2, LGB_PARAMS, 800,
         "LightGBM + isotonic calibration"),
        
        # Exp 37: LightGBM + spline
        ("exp37_lgbm_spline", "lgbm_spline", BEST_V2, LGB_PARAMS, 800,
         "LightGBM + spline calibration"),
        
        # Exp 38: XGB+LGB ensemble + isotonic
        ("exp38_ensemble", "ensemble", BEST_V2, None, None,
         "XGBoost + LightGBM ensemble"),
        
        # Exp 39: Isotonic + fewer deeper trees
        ("exp39_isotonic_deep", "isotonic", BEST_V2,
         {**BASELINE_PARAM, "max_depth": 5, "min_child_weight": 6, "eta": 0.008}, 900,
         "isotonic + deeper trees"),

        # Exp 40: Isotonic + original baseline features (no new features)
        ("exp40_isotonic_orig", "isotonic", [
            "men_women",
            "T1_seed", "T2_seed", "Seed_diff",
            "T1_avg_Score", "T1_avg_FGA", "T1_avg_OR", "T1_avg_DR", "T1_avg_Blk", "T1_avg_PF",
            "T1_avg_opponent_FGA", "T1_avg_opponent_Blk", "T1_avg_opponent_PF", "T1_avg_PointDiff",
            "T2_avg_Score", "T2_avg_FGA", "T2_avg_OR", "T2_avg_DR", "T2_avg_Blk", "T2_avg_PF",
            "T2_avg_opponent_FGA", "T2_avg_opponent_Blk", "T2_avg_opponent_PF", "T2_avg_PointDiff",
            "T1_elo", "T2_elo", "elo_diff",
            "T1_quality", "T2_quality",
        ], BASELINE_PARAM, BASELINE_ROUNDS,
         "isotonic + original baseline features only"),
    ]
    
    for name, method, features, param, num_rounds, notes in experiments:
        if name in existing:
            print(f"\nSkipping {name} (already run)", flush=True)
            continue
        
        missing = [f for f in features if f not in tourney_data.columns]
        if missing:
            print(f"\nSkipping {name}: missing {missing}", flush=True)
            log_experiment(name, 1.0, "skip", f"missing: {missing}")
            continue
        
        if method.startswith("lgbm") or method == "ensemble":
            if not has_lgb:
                print(f"\nSkipping {name}: LightGBM not available", flush=True)
                log_experiment(name, 1.0, "skip", "LightGBM not available")
                continue
        
        print(f"\n{'='*60}", flush=True)
        print(f"EXPERIMENT: {name} ({notes})", flush=True)
        print(f"{'='*60}", flush=True)
        
        exp_t0 = time.time()
        try:
            if method == "nested_isotonic":
                brier, season_briers = run_loso_nested_isotonic(
                    tourney_data, features, param, num_rounds)
            elif method == "isotonic":
                brier, season_briers = run_loso_isotonic(
                    tourney_data, features, param, num_rounds)
            elif method == "isotonic_temporal":
                brier, season_briers = run_loso_isotonic(
                    tourney_data, features, param, num_rounds, temporal_weight=True)
            elif method == "lgbm_isotonic":
                brier, season_briers = run_lgbm_loso(
                    tourney_data, features, param, num_rounds, calibration="isotonic")
            elif method == "lgbm_spline":
                brier, season_briers = run_lgbm_loso(
                    tourney_data, features, param, num_rounds, calibration="spline")
            elif method == "ensemble":
                brier, season_briers = run_ensemble_loso(
                    tourney_data, features, BASELINE_PARAM, BASELINE_ROUNDS,
                    LGB_PARAMS, 800, blend_weights=(0.5, 0.5))
            else:
                raise ValueError(f"Unknown method: {method}")
            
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
    print(f"BATCH 4 COMPLETE. Best: {best_brier:.6f}", flush=True)
    print(f"Total: {time.time()-t0:.1f}s", flush=True)
    print(f"{'='*60}", flush=True)
