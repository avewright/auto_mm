"""
Batch 5: Hyperparameter refinement, seed averaging, and advanced calibration.
Focus areas:
1. Refine eta/rounds around the eta=0.005/1200 best
2. Multi-seed averaging for more stable predictions
3. Nested isotonic with different feature subsets
4. XGBoost hyperparameter grid search
5. Platt scaling (logistic regression calibration)
"""
import os, sys, time, traceback
import numpy as np, pandas as pd
import xgboost as xgb
import warnings
from sklearn.metrics import brier_score_loss
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from scipy.interpolate import UnivariateSpline

warnings.filterwarnings("ignore")
np.random.seed(42)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(SCRIPT_DIR, "experiments.tsv")

sys.path.insert(0, SCRIPT_DIR)
from run_experiments import load_data, log_experiment, BASELINE_PARAM, BASELINE_ROUNDS
from run_batch2 import build_features_v2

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

# Minimal features (only diff-based)
MINIMAL = ["men_women", "Seed_diff", "elo_diff", "diff_quality", "diff_PointDiff",
           "diff_win_pct", "diff_rank_mean"]


def run_loso_isotonic(tourney_data, features, param, num_rounds):
    """LOSO + non-nested isotonic calibration."""
    valid_seasons = sorted(
        tourney_data.dropna(subset=features)
        .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
    )
    td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
    td[features] = td[features].fillna(0)
    
    oof_preds, oof_targets, oof_seasons = [], [], []
    
    for oof_season in valid_seasons:
        x_train = td.loc[td["Season"] != oof_season, features].values
        y_train = td.loc[td["Season"] != oof_season, "PointDiff"].values
        x_val = td.loc[td["Season"] == oof_season, features].values
        y_val = td.loc[td["Season"] == oof_season, "PointDiff"].values
        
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


def run_loso_multi_seed(tourney_data, features, param, num_rounds, seeds=[42, 123, 7, 314, 55]):
    """Average predictions across multiple random seeds, then isotonic calibration."""
    valid_seasons = sorted(
        tourney_data.dropna(subset=features)
        .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
    )
    td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
    td[features] = td[features].fillna(0)
    
    all_seed_preds = {s: [] for s in valid_seasons}
    
    for seed in seeds:
        p = {**param, "seed": seed}
        for oof_season in valid_seasons:
            x_train = td.loc[td["Season"] != oof_season, features].values
            y_train = td.loc[td["Season"] != oof_season, "PointDiff"].values
            x_val = td.loc[td["Season"] == oof_season, features].values
            
            dtrain = xgb.DMatrix(x_train, label=y_train)
            dval = xgb.DMatrix(x_val)
            model = xgb.train(params=p, dtrain=dtrain, num_boost_round=num_rounds)
            preds = model.predict(dval)
            all_seed_preds[oof_season].append(preds)
    
    oof_preds, oof_targets, oof_seasons_list = [], [], []
    for oof_season in valid_seasons:
        avg_preds = np.mean(all_seed_preds[oof_season], axis=0)
        y_val = td.loc[td["Season"] == oof_season, "PointDiff"].values
        oof_preds += list(avg_preds)
        oof_targets += list(y_val)
        oof_seasons_list += [oof_season] * len(y_val)
    
    oof_preds = np.array(oof_preds)
    oof_targets = np.array(oof_targets)
    oof_seasons = np.array(oof_seasons_list)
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


def run_loso_platt(tourney_data, features, param, num_rounds):
    """LOSO + Platt scaling (logistic regression on point diff predictions)."""
    valid_seasons = sorted(
        tourney_data.dropna(subset=features)
        .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
    )
    td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
    td[features] = td[features].fillna(0)
    
    oof_preds, oof_targets, oof_seasons = [], [], []
    
    for oof_season in valid_seasons:
        x_train = td.loc[td["Season"] != oof_season, features].values
        y_train = td.loc[td["Season"] != oof_season, "PointDiff"].values
        x_val = td.loc[td["Season"] == oof_season, features].values
        y_val = td.loc[td["Season"] == oof_season, "PointDiff"].values
        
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
    
    # Platt: logistic regression on raw predictions
    lr = LogisticRegression(C=1.0)
    lr.fit(oof_preds.reshape(-1, 1), oof_labels)
    probs = np.clip(lr.predict_proba(oof_preds.reshape(-1, 1))[:, 1], 0.01, 0.99)
    
    overall_brier = brier_score_loss(oof_labels, probs)
    season_briers = {}
    for s in valid_seasons:
        mask = oof_seasons == s
        if mask.sum() > 0:
            season_briers[s] = brier_score_loss(oof_labels[mask], probs[mask])
    
    return overall_brier, season_briers


def run_loso_nested_isotonic(tourney_data, features, param, num_rounds):
    """Proper nested isotonic calibration."""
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
    
    oof_probs, oof_labels_list, oof_seasons_list = [], [], []
    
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


if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("BATCH 5: Hyperparameter refinement + seed averaging", flush=True)
    print("=" * 60, flush=True)
    
    t0 = time.time()
    regular_results, tourney_results, seeds = load_data()
    tourney_data, regular_data = build_features_v2(regular_results, tourney_results, seeds)
    print(f"Features built in {time.time()-t0:.1f}s", flush=True)
    
    existing = set()
    if os.path.exists(LOG_FILE):
        log_df = pd.read_csv(LOG_FILE, sep="\t")
        existing = set(log_df["experiment"].values)
    
    best_brier = 0.162657
    
    # Best params from exp34
    BEST_PARAM = {**BASELINE_PARAM, "eta": 0.005}
    BEST_ROUNDS = 1200
    
    experiments = [
        # Exp 41: Even lower eta with more rounds
        ("exp41_very_low_eta", "isotonic", BEST_V2,
         {**BASELINE_PARAM, "eta": 0.003}, 2000,
         "very low eta 0.003, 2000 rounds"),
        
        # Exp 42: Slightly higher eta 
        ("exp42_eta_007", "isotonic", BEST_V2,
         {**BASELINE_PARAM, "eta": 0.007}, 1000,
         "eta 0.007, 1000 rounds"),
        
        # Exp 43: Multi-seed averaging (5 seeds) + isotonic
        ("exp43_multi_seed_5", "multi_seed", BEST_V2,
         {**BASELINE_PARAM, "eta": 0.005}, 1200,
         "5-seed averaging + isotonic"),
        
        # Exp 44: Multi-seed averaging (3 seeds) + best params
        ("exp44_multi_seed_3", "multi_seed_3", BEST_V2,
         {**BASELINE_PARAM, "eta": 0.005}, 1200,
         "3-seed averaging + isotonic"),
        
        # Exp 45: Platt scaling instead of isotonic
        ("exp45_platt", "platt", BEST_V2,
         {**BASELINE_PARAM, "eta": 0.005}, 1200,
         "Platt scaling with best params"),
        
        # Exp 46: Nested isotonic with low eta
        ("exp46_nested_low_eta", "nested_isotonic", BEST_V2,
         {**BASELINE_PARAM, "eta": 0.005}, 1200,
         "nested isotonic + low eta"),
        
        # Exp 47: Higher subsample
        ("exp47_high_subsample", "isotonic", BEST_V2,
         {**BASELINE_PARAM, "eta": 0.005, "subsample": 0.8}, 1200,
         "higher subsample 0.8 + isotonic"),
        
        # Exp 48: More trees per round
        ("exp48_more_trees", "isotonic", BEST_V2,
         {**BASELINE_PARAM, "eta": 0.005, "num_parallel_tree": 3}, 800,
         "3 parallel trees + isotonic"),
        
        # Exp 49: Minimal diff features only
        ("exp49_minimal", "isotonic", MINIMAL,
         {**BASELINE_PARAM, "eta": 0.005}, 1200,
         "minimal diff features only"),
        
        # Exp 50: Lower max_depth
        ("exp50_shallow", "isotonic", BEST_V2,
         {**BASELINE_PARAM, "eta": 0.005, "max_depth": 3, "min_child_weight": 3}, 1500,
         "shallow trees depth=3 + isotonic"),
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
        
        print(f"\n{'='*60}", flush=True)
        print(f"EXPERIMENT: {name} ({notes})", flush=True)
        print(f"{'='*60}", flush=True)
        
        exp_t0 = time.time()
        try:
            if method == "isotonic":
                brier, season_briers = run_loso_isotonic(
                    tourney_data, features, param, num_rounds)
            elif method == "multi_seed":
                brier, season_briers = run_loso_multi_seed(
                    tourney_data, features, param, num_rounds,
                    seeds=[42, 123, 7, 314, 55])
            elif method == "multi_seed_3":
                brier, season_briers = run_loso_multi_seed(
                    tourney_data, features, param, num_rounds,
                    seeds=[42, 123, 7])
            elif method == "platt":
                brier, season_briers = run_loso_platt(
                    tourney_data, features, param, num_rounds)
            elif method == "nested_isotonic":
                brier, season_briers = run_loso_nested_isotonic(
                    tourney_data, features, param, num_rounds)
            else:
                raise ValueError(f"Unknown: {method}")
            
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
    print(f"BATCH 5 COMPLETE. Best: {best_brier:.6f}", flush=True)
    print(f"Total: {time.time()-t0:.1f}s", flush=True)
    print(f"{'='*60}", flush=True)
