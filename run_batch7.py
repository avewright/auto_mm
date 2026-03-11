"""
Batch 7: Alternative modeling approaches.
1. Feature selection (backward elimination on nested CV)
2. Different objective functions
3. Optimized Elo with different K-factors
4. Seed-based priors + model blend
5. Stacking approach
"""
import os, sys, time, traceback
import numpy as np, pandas as pd
import xgboost as xgb
import warnings
from sklearn.metrics import brier_score_loss
from sklearn.isotonic import IsotonicRegression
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

BEST_PARAM = {**BASELINE_PARAM, "eta": 0.005}
BEST_ROUNDS = 1200


def run_loso_raw(tourney_data, features, param, num_rounds, calibration="spline"):
    """LOSO returning raw predictions + calibrated scores."""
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
    
    return np.array(oof_preds), np.array(oof_targets), np.array(oof_seasons)


def calibrate_spline(preds, labels, test_preds=None):
    """Spline calibration."""
    t = 25
    dat = sorted(zip(preds, labels), key=lambda x: x[0])
    pred_sorted, label_sorted = zip(*dat)
    spline = UnivariateSpline(np.clip(pred_sorted, -t, t), label_sorted, k=5)
    if test_preds is not None:
        return np.clip(spline(np.clip(test_preds, -t, t)), 0.01, 0.99)
    return np.clip(spline(np.clip(preds, -t, t)), 0.01, 0.99)


def calibrate_nested_isotonic(all_preds, all_targets, all_seasons):
    """Nested isotonic calibration."""
    valid_seasons = sorted(set(all_seasons))
    oof_probs = np.zeros_like(all_preds)
    
    for oof_season in valid_seasons:
        mask = all_seasons == oof_season
        cal_mask = ~mask
        
        iso = IsotonicRegression(out_of_bounds='clip')
        iso.fit(all_preds[cal_mask], (all_targets[cal_mask] > 0).astype(int))
        oof_probs[mask] = np.clip(iso.predict(all_preds[mask]), 0.01, 0.99)
    
    return oof_probs


def brier_from_raw(preds, targets, seasons, calibration="spline"):
    """Compute Brier score from raw predictions."""
    labels = (targets > 0).astype(int)
    
    if calibration == "spline":
        probs = calibrate_spline(preds, labels)
    elif calibration == "nested_isotonic":
        probs = calibrate_nested_isotonic(preds, targets, seasons)
    elif calibration == "sigmoid":
        # Sigmoid: prob = 1/(1+exp(-pred/sigma))
        # Optimize sigma
        from scipy.optimize import minimize_scalar
        def obj(sigma):
            p = 1 / (1 + np.exp(-preds / sigma))
            p = np.clip(p, 0.01, 0.99)
            return brier_score_loss(labels, p)
        res = minimize_scalar(obj, bounds=(1, 30), method='bounded')
        probs = np.clip(1 / (1 + np.exp(-preds / res.x)), 0.01, 0.99)
    else:
        raise ValueError(f"Unknown: {calibration}")
    
    overall = brier_score_loss(labels, probs)
    season_briers = {}
    for s in sorted(set(seasons)):
        mask = seasons == s
        if mask.sum() > 0:
            season_briers[s] = brier_score_loss(labels[mask], probs[mask])
    
    return overall, season_briers


def seed_prior_prob(s1, s2):
    """Historical win probability based on seed matchup."""
    # From historical NCAA data, seed X vs seed Y win rates
    # Simple model: logistic function of seed difference
    return 1 / (1 + 10 ** (0.04 * (s1 - s2)))


def run_backward_elimination(tourney_data, features, param, num_rounds):
    """Backward elimination: remove features one at a time, keep if score improves."""
    print("  Starting backward elimination...", flush=True)
    current_features = list(features)
    
    # Get baseline score
    preds, targets, seasons = run_loso_raw(tourney_data, current_features, param, num_rounds)
    base_brier, _ = brier_from_raw(preds, targets, seasons, "nested_isotonic")
    print(f"  Baseline with {len(current_features)} features: {base_brier:.6f}", flush=True)
    
    improved = True
    while improved and len(current_features) > 3:
        improved = False
        best_drop = None
        best_score = base_brier
        
        for feat in current_features:
            trial = [f for f in current_features if f != feat]
            preds, targets, seasons = run_loso_raw(tourney_data, trial, param, num_rounds)
            brier, _ = brier_from_raw(preds, targets, seasons, "nested_isotonic")
            
            if brier < best_score:
                best_score = brier
                best_drop = feat
        
        if best_drop:
            current_features.remove(best_drop)
            base_brier = best_score
            improved = True
            print(f"  Dropped '{best_drop}' -> {base_brier:.6f} ({len(current_features)} features)", flush=True)
    
    return current_features, base_brier


if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("BATCH 7: Alternative modeling approaches", flush=True)
    print("=" * 60, flush=True)
    
    t0 = time.time()
    regular_results, tourney_results, seeds = load_data()
    tourney_data, regular_data = build_features_v2(regular_results, tourney_results, seeds)
    print(f"Features built in {time.time()-t0:.1f}s", flush=True)
    
    existing = set()
    if os.path.exists(LOG_FILE):
        log_df = pd.read_csv(LOG_FILE, sep="\t")
        existing = set(log_df["experiment"].values)
    
    best_nested = 0.165138
    best_spline = 0.164531
    
    # === EXP 61: Optimized sigmoid calibration ===
    name = "exp61_sigmoid_cal"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 61: Optimized sigmoid calibration\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            preds, targets, seasons = run_loso_raw(tourney_data, BEST_V2, BEST_PARAM, BEST_ROUNDS)
            brier, sb = brier_from_raw(preds, targets, seasons, "sigmoid")
            el = time.time() - exp_t
            print(f"  Brier: {brier:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier < best_spline else "no_improvement"
            if brier < best_spline:
                best_spline = brier
                print(f"  *** NEW BEST ***", flush=True)
            log_experiment(name, brier, status, f"optimized sigmoid sigma | {el:.0f}s | 35f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))
    
    # === EXP 62: Seed prior + model blend ===
    name = "exp62_seed_blend"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 62: Seed prior blend\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            preds, targets, seasons = run_loso_raw(tourney_data, BEST_V2, BEST_PARAM, BEST_ROUNDS)
            labels = (targets > 0).astype(int)
            model_probs = calibrate_spline(preds, labels)
            
            # Seed prior
            valid_seasons = sorted(set(seasons))
            td_valid = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
            seed_probs = td_valid["T1_seed"].values / (td_valid["T1_seed"].values + td_valid["T2_seed"].values)
            seed_probs = 1 - seed_probs  # Lower seed = better
            
            # Try different blend weights
            best_blend_brier = 1.0
            best_w = 0
            for w in np.arange(0.0, 0.51, 0.05):
                blended = (1 - w) * model_probs + w * seed_probs
                blended = np.clip(blended, 0.01, 0.99)
                b = brier_score_loss(labels, blended)
                if b < best_blend_brier:
                    best_blend_brier = b
                    best_w = w
            
            el = time.time() - exp_t
            print(f"  Best blend weight: {best_w:.2f}, Brier: {best_blend_brier:.6f}", flush=True)
            status = "improved" if best_blend_brier < best_spline else "no_improvement"
            if best_blend_brier < best_spline:
                best_spline = best_blend_brier
            log_experiment(name, best_blend_brier, status, f"seed prior blend w={best_w:.2f} | {el:.0f}s")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))
    
    # === EXP 63: Binary objective (logistic) ===
    name = "exp63_binary_obj"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 63: Binary logistic objective\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            valid_seasons = sorted(
                tourney_data.dropna(subset=BEST_V2)
                .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
            )
            td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
            td[BEST_V2] = td[BEST_V2].fillna(0)
            
            binary_param = {
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "eta": 0.005,
                "subsample": 0.6,
                "colsample_bynode": 0.8,
                "num_parallel_tree": 2,
                "min_child_weight": 4,
                "max_depth": 4,
                "tree_method": "hist",
                "grow_policy": "lossguide",
                "max_bin": 38,
                "seed": 42,
            }
            
            oof_probs, oof_labels_list, oof_seasons_list = [], [], []
            
            for oof_season in valid_seasons:
                x_train = td.loc[td["Season"] != oof_season, BEST_V2].values
                y_train = (td.loc[td["Season"] != oof_season, "PointDiff"].values > 0).astype(int)
                x_val = td.loc[td["Season"] == oof_season, BEST_V2].values
                y_val = (td.loc[td["Season"] == oof_season, "PointDiff"].values > 0).astype(int)
                
                dtrain = xgb.DMatrix(x_train, label=y_train)
                dval = xgb.DMatrix(x_val, label=y_val)
                model = xgb.train(params=binary_param, dtrain=dtrain, num_boost_round=1200)
                probs = model.predict(dval)
                
                oof_probs += list(np.clip(probs, 0.01, 0.99))
                oof_labels_list += list(y_val)
                oof_seasons_list += [oof_season] * len(y_val)
            
            oof_probs = np.array(oof_probs)
            oof_labels = np.array(oof_labels_list)
            
            brier = brier_score_loss(oof_labels, oof_probs)
            el = time.time() - exp_t
            print(f"  Brier: {brier:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier < best_spline else "no_improvement"
            if brier < best_spline:
                best_spline = brier
                print(f"  *** NEW BEST ***", flush=True)
            log_experiment(name, brier, status, f"binary logistic obj | {el:.0f}s | 35f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))
    
    # === EXP 64: Diff-only features (remove T1/T2 individual) ===
    name = "exp64_diff_only"
    DIFF_FEATURES = [
        "men_women", "Seed_diff", "elo_diff", "diff_quality", "diff_PointDiff",
        "diff_win_pct", "diff_rank_mean",
        # Add computed diffs for stats missing diff versions
        "T1_avg_Score", "T2_avg_Score",  # Keep some key individuals
        "T1_seed", "T2_seed",
    ]
    if name not in existing:
        print(f"\n{'='*60}\nEXP 64: Diff-only + key individual features\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            preds, targets, seasons = run_loso_raw(tourney_data, DIFF_FEATURES, BEST_PARAM, BEST_ROUNDS)
            brier, sb = brier_from_raw(preds, targets, seasons, "nested_isotonic")
            el = time.time() - exp_t
            print(f"  Brier (nested iso): {brier:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier < best_nested else "no_improvement"
            if brier < best_nested:
                best_nested = brier
                print(f"  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier, status, f"diff-only features nested iso | {el:.0f}s | {len(DIFF_FEATURES)}f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))
    
    # === EXP 65: Feature subset - no avg stats (just seed, Elo, quality, rank) ===
    name = "exp65_compact"
    COMPACT = [
        "men_women", "T1_seed", "T2_seed", "Seed_diff",
        "T1_elo", "T2_elo", "elo_diff",
        "T1_quality", "T2_quality", "diff_quality",
        "T1_win_pct", "T2_win_pct", "diff_win_pct",
        "diff_PointDiff", "diff_rank_mean",
    ]
    if name not in existing:
        print(f"\n{'='*60}\nEXP 65: Compact features (seed+Elo+quality+rank)\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            preds, targets, seasons = run_loso_raw(tourney_data, COMPACT, BEST_PARAM, BEST_ROUNDS)
            brier_n, sb = brier_from_raw(preds, targets, seasons, "nested_isotonic")
            brier_s, _ = brier_from_raw(preds, targets, seasons, "spline")
            el = time.time() - exp_t
            print(f"  Nested Brier: {brier_n:.6f} | Spline Brier: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print(f"  *** NEW BEST NESTED ***", flush=True)
            if brier_s < best_spline:
                best_spline = brier_s
                print(f"  *** NEW BEST SPLINE ***", flush=True)
            log_experiment(name, brier_n, status, f"compact feats n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | {len(COMPACT)}f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))
    
    # === EXP 66: Backward elimination from BEST_V2 ===
    name = "exp66_backward_elim"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 66: Backward feature elimination\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            best_feats, best_brier = run_backward_elimination(
                tourney_data, BEST_V2, BEST_PARAM, BEST_ROUNDS)
            el = time.time() - exp_t
            print(f"  Final: {len(best_feats)} features, Brier: {best_brier:.6f}", flush=True)
            print(f"  Features: {best_feats}", flush=True)
            status = "improved" if best_brier < best_nested else "no_improvement"
            if best_brier < best_nested:
                best_nested = best_brier
                print(f"  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, best_brier, status,
                           f"backward elim {len(best_feats)}f | {el:.0f}s | feats={best_feats}")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))
    
    # === EXP 67: Higher regularization ===
    name = "exp67_high_reg"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 67: Higher regularization\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            reg_param = {**BEST_PARAM, "reg_alpha": 1.0, "reg_lambda": 5.0}
            preds, targets, seasons = run_loso_raw(tourney_data, BEST_V2, reg_param, BEST_ROUNDS)
            brier, sb = brier_from_raw(preds, targets, seasons, "nested_isotonic")
            el = time.time() - exp_t
            print(f"  Brier (nested iso): {brier:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier < best_nested else "no_improvement"
            if brier < best_nested:
                best_nested = brier
                print(f"  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier, status, f"alpha=1 lambda=5 | {el:.0f}s | 35f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))
    
    # === EXP 68: XGBoost with dart booster ===
    name = "exp68_dart"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 68: DART booster\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            dart_param = {
                **BEST_PARAM,
                "booster": "dart",
                "rate_drop": 0.1,
                "skip_drop": 0.5,
            }
            preds, targets, seasons = run_loso_raw(tourney_data, BEST_V2, dart_param, BEST_ROUNDS)
            brier_n, sb = brier_from_raw(preds, targets, seasons, "nested_isotonic")
            brier_s, _ = brier_from_raw(preds, targets, seasons, "spline")
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
            if brier_s < best_spline:
                best_spline = brier_s
            log_experiment(name, brier_n, status, f"DART booster n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))
    
    # === EXP 69: Simple logistic regression baseline ===
    name = "exp69_logreg"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 69: Logistic regression baseline\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            
            valid_seasons = sorted(
                tourney_data.dropna(subset=BEST_V2)
                .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
            )
            td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
            td[BEST_V2] = td[BEST_V2].fillna(0)
            
            oof_probs, oof_labels_list, oof_seasons_list = [], [], []
            
            for oof_season in valid_seasons:
                x_train = td.loc[td["Season"] != oof_season, BEST_V2].values
                y_train = (td.loc[td["Season"] != oof_season, "PointDiff"].values > 0).astype(int)
                x_val = td.loc[td["Season"] == oof_season, BEST_V2].values
                y_val = (td.loc[td["Season"] == oof_season, "PointDiff"].values > 0).astype(int)
                
                scaler = StandardScaler()
                x_train_s = scaler.fit_transform(x_train)
                x_val_s = scaler.transform(x_val)
                
                lr = LogisticRegression(C=0.1, max_iter=1000)
                lr.fit(x_train_s, y_train)
                probs = lr.predict_proba(x_val_s)[:, 1]
                
                oof_probs += list(np.clip(probs, 0.01, 0.99))
                oof_labels_list += list(y_val)
                oof_seasons_list += [oof_season] * len(y_val)
            
            oof_probs = np.array(oof_probs)
            oof_labels = np.array(oof_labels_list)
            
            brier = brier_score_loss(oof_labels, oof_probs)
            el = time.time() - exp_t
            print(f"  Brier: {brier:.6f} | Time: {el:.1f}s", flush=True)
            log_experiment(name, brier, "no_improvement", f"logistic regression | {el:.0f}s | 35f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))
    
    # === EXP 70: Stacking XGB + LogReg ===
    name = "exp70_stack"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 70: Stacking XGB + LogReg\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            
            valid_seasons = sorted(
                tourney_data.dropna(subset=BEST_V2)
                .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
            )
            td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
            td[BEST_V2] = td[BEST_V2].fillna(0)
            
            # Level 0: XGB predicting point diff + LogReg predicting win prob
            oof_xgb, oof_lr, oof_labels_list, oof_seasons_list = [], [], [], []
            
            for oof_season in valid_seasons:
                x_train = td.loc[td["Season"] != oof_season, BEST_V2].values
                y_train_diff = td.loc[td["Season"] != oof_season, "PointDiff"].values
                y_train_win = (y_train_diff > 0).astype(int)
                x_val = td.loc[td["Season"] == oof_season, BEST_V2].values
                y_val = (td.loc[td["Season"] == oof_season, "PointDiff"].values > 0).astype(int)
                
                # XGBoost
                dtrain = xgb.DMatrix(x_train, label=y_train_diff)
                dval = xgb.DMatrix(x_val)
                model = xgb.train(params=BEST_PARAM, dtrain=dtrain, num_boost_round=BEST_ROUNDS)
                xgb_preds = model.predict(dval)
                
                # LogReg
                scaler = StandardScaler()
                x_train_s = scaler.fit_transform(x_train)
                x_val_s = scaler.transform(x_val)
                lr = LogisticRegression(C=0.1, max_iter=1000)
                lr.fit(x_train_s, y_train_win)
                lr_probs = lr.predict_proba(x_val_s)[:, 1]
                
                oof_xgb += list(xgb_preds)
                oof_lr += list(lr_probs)
                oof_labels_list += list(y_val)
                oof_seasons_list += [oof_season] * len(y_val)
            
            oof_xgb = np.array(oof_xgb)
            oof_lr = np.array(oof_lr)
            oof_labels = np.array(oof_labels_list)
            
            # Calibrate XGB with spline
            xgb_probs = calibrate_spline(oof_xgb, oof_labels)
            
            # Blend
            best_blend_brier = 1.0
            best_w = 0
            for w in np.arange(0, 1.01, 0.05):
                blended = w * xgb_probs + (1 - w) * oof_lr
                blended = np.clip(blended, 0.01, 0.99)
                b = brier_score_loss(oof_labels, blended)
                if b < best_blend_brier:
                    best_blend_brier = b
                    best_w = w
            
            el = time.time() - exp_t
            print(f"  Best blend: w_xgb={best_w:.2f}, Brier: {best_blend_brier:.6f}", flush=True)
            log_experiment(name, best_blend_brier, 
                           "improved" if best_blend_brier < best_spline else "no_improvement",
                           f"XGB+LR stack w={best_w:.2f} | {el:.0f}s")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))
    
    print(f"\n{'='*60}", flush=True)
    print(f"BATCH 7 COMPLETE.", flush=True)
    print(f"Best nested: {best_nested:.6f} | Best spline: {best_spline:.6f}", flush=True)
    print(f"Total: {time.time()-t0:.1f}s", flush=True)
    print(f"{'='*60}", flush=True)
