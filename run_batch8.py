"""
Batch 8: Finish batch 7 (exp69-70) + new experiments (exp71-80).
- exp68: logged as skip (DART too slow)
- exp69: Logistic Regression baseline
- exp70: Stacking XGB + LogReg
- exp71: Huber loss objective
- exp72: Data augmentation (double data by swapping T1/T2)
- exp73: XGBoost feature importance pruning (fast)
- exp74: CatBoost
- exp75: PyTorch MLP
- exp76: Random Forest
- exp77: Temporal sample weighting (recent seasons weighted more)
- exp78: Target clipping (winsorize extreme point diffs)
- exp79: Interaction features (seed*quality, elo*winpct)
- exp80: Ensemble of top 3 methods
"""
import os, sys, time, traceback, datetime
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


def get_existing():
    existing = set()
    if os.path.exists(LOG_FILE):
        log_df = pd.read_csv(LOG_FILE, sep="\t")
        existing = set(log_df["experiment"].values)
    return existing


def run_loso_raw(tourney_data, features, param, num_rounds):
    """LOSO returning raw predictions."""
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


def run_loso_raw_augmented(tourney_data, features, param, num_rounds):
    """LOSO with data augmentation: swap T1/T2 and negate target."""
    valid_seasons = sorted(
        tourney_data.dropna(subset=features)
        .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
    )
    td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
    td[features] = td[features].fillna(0)

    # Build feature index maps for swapping
    # T1 features -> T2 and vice versa
    t1_feats = [f for f in features if f.startswith("T1_")]
    t2_feats = [f for f in features if f.startswith("T2_")]
    diff_feats = [f for f in features if f.startswith("diff_") or f == "Seed_diff" or f == "elo_diff"]
    other_feats = [f for f in features if f not in t1_feats + t2_feats + diff_feats]

    oof_preds, oof_targets, oof_seasons = [], [], []

    for oof_season in valid_seasons:
        train_mask = td["Season"] != oof_season
        val_mask = td["Season"] == oof_season

        x_train_orig = td.loc[train_mask, features].values
        y_train_orig = td.loc[train_mask, "PointDiff"].values

        # Create swapped version
        swap_df = td.loc[train_mask].copy()
        for t1, t2 in zip(t1_feats, t2_feats):
            t2_name = t1.replace("T1_", "T2_")
            t1_name = t2.replace("T2_", "T1_")
            if t2_name in features and t1_name in features:
                swap_df[t1], swap_df[t2] = td.loc[train_mask, t2].values.copy(), td.loc[train_mask, t1].values.copy()
        for df in diff_feats:
            swap_df[df] = -swap_df[df]
        # Seed_diff and elo_diff are already in diff_feats

        x_train_swap = swap_df[features].values
        y_train_swap = -y_train_orig

        # Combine original + swapped
        x_train = np.vstack([x_train_orig, x_train_swap])
        y_train = np.concatenate([y_train_orig, y_train_swap])

        x_val = td.loc[val_mask, features].values
        y_val = td.loc[val_mask, "PointDiff"].values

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
    else:
        raise ValueError(f"Unknown: {calibration}")
    return brier_score_loss(labels, probs)


if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("BATCH 8: Finishing B7 + New Experiments", flush=True)
    print("=" * 60, flush=True)

    t0 = time.time()
    regular_results, tourney_results, seeds = load_data()
    tourney_data, regular_data = build_features_v2(regular_results, tourney_results, seeds)
    print(f"Features built in {time.time()-t0:.1f}s", flush=True)

    existing = get_existing()

    best_nested = 0.165138
    best_spline = 0.164531

    # === LOG EXP68 AS SKIP (DART too slow) ===
    name = "exp68_dart"
    if name not in existing:
        log_experiment(name, 1.0, "skip", "DART booster too slow, killed")
        print("Logged exp68_dart as skip.", flush=True)
        existing.add(name)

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
            status = "improved" if brier < best_nested else "no_improvement"
            if brier < best_nested:
                best_nested = brier
                print("  *** NEW BEST ***", flush=True)
            log_experiment(name, brier, status, f"logistic regression C=0.1 | {el:.0f}s | 35f")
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
            print(f"  Best blend: w_xgb={best_w:.2f}, Brier: {best_blend_brier:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if best_blend_brier < best_spline else "no_improvement"
            if best_blend_brier < best_spline:
                best_spline = best_blend_brier
                print("  *** NEW BEST SPLINE ***", flush=True)
            log_experiment(name, best_blend_brier, status,
                           f"XGB+LR stack w={best_w:.2f} | {el:.0f}s")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # ============================================================
    # BATCH 8: New Experiments
    # ============================================================

    # === EXP 71: Huber loss objective ===
    name = "exp71_huber"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 71: Huber loss objective\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            huber_param = {**BEST_PARAM, "objective": "reg:pseudohubererror", "huber_slope": 5.0}
            preds, targets, seasons = run_loso_raw(tourney_data, BEST_V2, huber_param, BEST_ROUNDS)
            brier_n = brier_from_raw(preds, targets, seasons, "nested_isotonic")
            brier_s = brier_from_raw(preds, targets, seasons, "spline")
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            if brier_s < best_spline:
                best_spline = brier_s
                print("  *** NEW BEST SPLINE ***", flush=True)
            log_experiment(name, brier_n, status, f"huber slope=5 n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | 35f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 72: Data augmentation (swap T1/T2) ===
    name = "exp72_augment"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 72: Data augmentation (swap T1/T2)\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            preds, targets, seasons = run_loso_raw_augmented(tourney_data, BEST_V2, BEST_PARAM, BEST_ROUNDS)
            brier_n = brier_from_raw(preds, targets, seasons, "nested_isotonic")
            brier_s = brier_from_raw(preds, targets, seasons, "spline")
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            if brier_s < best_spline:
                best_spline = brier_s
                print("  *** NEW BEST SPLINE ***", flush=True)
            log_experiment(name, brier_n, status, f"augment swap T1/T2 n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | 35f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 73: Feature importance pruning ===
    name = "exp73_importance_prune"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 73: Feature importance pruning\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            # Train one model on all data to get importance
            td = tourney_data.dropna(subset=BEST_V2).copy()
            td[BEST_V2] = td[BEST_V2].fillna(0)
            dtrain = xgb.DMatrix(td[BEST_V2].values, label=td["PointDiff"].values,
                                  feature_names=BEST_V2)
            model = xgb.train(params=BEST_PARAM, dtrain=dtrain, num_boost_round=BEST_ROUNDS)
            importance = model.get_score(importance_type='gain')
            
            # Sort by importance, keep top features
            sorted_feats = sorted(importance.items(), key=lambda x: x[1], reverse=True)
            print(f"  Feature importance (gain):", flush=True)
            for feat, score in sorted_feats:
                print(f"    {feat}: {score:.1f}", flush=True)
            
            # Try keeping top 20 features
            top20 = [f for f, _ in sorted_feats[:20]]
            print(f"\n  Testing top 20 features: {top20}", flush=True)
            
            preds, targets, seasons = run_loso_raw(tourney_data, top20, BEST_PARAM, BEST_ROUNDS)
            brier_n = brier_from_raw(preds, targets, seasons, "nested_isotonic")
            brier_s = brier_from_raw(preds, targets, seasons, "spline")
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            if brier_s < best_spline:
                best_spline = brier_s
                print("  *** NEW BEST SPLINE ***", flush=True)
            log_experiment(name, brier_n, status, f"top 20 features by gain n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | 20f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 74: CatBoost ===
    name = "exp74_catboost"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 74: CatBoost\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            from catboost import CatBoostRegressor

            valid_seasons = sorted(
                tourney_data.dropna(subset=BEST_V2)
                .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
            )
            td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
            td[BEST_V2] = td[BEST_V2].fillna(0)

            oof_preds, oof_targets, oof_seasons = [], [], []

            for oof_season in valid_seasons:
                x_train = td.loc[td["Season"] != oof_season, BEST_V2].values
                y_train = td.loc[td["Season"] != oof_season, "PointDiff"].values
                x_val = td.loc[td["Season"] == oof_season, BEST_V2].values
                y_val = td.loc[td["Season"] == oof_season, "PointDiff"].values

                model = CatBoostRegressor(
                    iterations=1200,
                    learning_rate=0.005,
                    depth=4,
                    l2_leaf_reg=3,
                    subsample=0.6,
                    random_seed=42,
                    verbose=0,
                )
                model.fit(x_train, y_train, verbose=0)
                preds = model.predict(x_val)

                oof_preds += list(preds)
                oof_targets += list(y_val)
                oof_seasons += [oof_season] * len(y_val)

            oof_preds = np.array(oof_preds)
            oof_targets = np.array(oof_targets)
            oof_seasons = np.array(oof_seasons)

            brier_n = brier_from_raw(oof_preds, oof_targets, oof_seasons, "nested_isotonic")
            brier_s = brier_from_raw(oof_preds, oof_targets, oof_seasons, "spline")
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            if brier_s < best_spline:
                best_spline = brier_s
                print("  *** NEW BEST SPLINE ***", flush=True)
            log_experiment(name, brier_n, status, f"catboost n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | 35f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 75: PyTorch MLP ===
    name = "exp75_mlp"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 75: PyTorch MLP\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            import torch
            import torch.nn as nn
            from sklearn.preprocessing import StandardScaler

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"  Using device: {device}", flush=True)

            class MLP(nn.Module):
                def __init__(self, n_features):
                    super().__init__()
                    self.net = nn.Sequential(
                        nn.Linear(n_features, 128),
                        nn.ReLU(),
                        nn.Dropout(0.3),
                        nn.Linear(128, 64),
                        nn.ReLU(),
                        nn.Dropout(0.2),
                        nn.Linear(64, 1),
                    )
                def forward(self, x):
                    return self.net(x).squeeze(-1)

            valid_seasons = sorted(
                tourney_data.dropna(subset=BEST_V2)
                .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
            )
            td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
            td[BEST_V2] = td[BEST_V2].fillna(0)

            oof_preds, oof_targets, oof_seasons = [], [], []

            for oof_season in valid_seasons:
                x_train = td.loc[td["Season"] != oof_season, BEST_V2].values
                y_train = td.loc[td["Season"] != oof_season, "PointDiff"].values
                x_val = td.loc[td["Season"] == oof_season, BEST_V2].values
                y_val = td.loc[td["Season"] == oof_season, "PointDiff"].values

                scaler = StandardScaler()
                x_train_s = scaler.fit_transform(x_train)
                x_val_s = scaler.transform(x_val)

                x_t = torch.FloatTensor(x_train_s).to(device)
                y_t = torch.FloatTensor(y_train).to(device)
                x_v = torch.FloatTensor(x_val_s).to(device)

                model = MLP(len(BEST_V2)).to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=20, factor=0.5)

                # Train
                best_loss = float('inf')
                patience_counter = 0
                for epoch in range(500):
                    model.train()
                    optimizer.zero_grad()
                    pred = model(x_t)
                    loss = nn.MSELoss()(pred, y_t)
                    loss.backward()
                    optimizer.step()
                    scheduler.step(loss.item())

                    if loss.item() < best_loss - 0.001:
                        best_loss = loss.item()
                        patience_counter = 0
                        best_state = {k: v.clone() for k, v in model.state_dict().items()}
                    else:
                        patience_counter += 1
                    if patience_counter >= 50:
                        break

                model.load_state_dict(best_state)
                model.eval()
                with torch.no_grad():
                    preds = model(x_v).cpu().numpy()

                oof_preds += list(preds)
                oof_targets += list(y_val)
                oof_seasons += [oof_season] * len(y_val)

            oof_preds = np.array(oof_preds)
            oof_targets = np.array(oof_targets)
            oof_seasons = np.array(oof_seasons)

            brier_n = brier_from_raw(oof_preds, oof_targets, oof_seasons, "nested_isotonic")
            brier_s = brier_from_raw(oof_preds, oof_targets, oof_seasons, "spline")
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            if brier_s < best_spline:
                best_spline = brier_s
                print("  *** NEW BEST SPLINE ***", flush=True)
            log_experiment(name, brier_n, status, f"MLP 128-64 n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | 35f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 76: Random Forest ===
    name = "exp76_rf"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 76: Random Forest\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            from sklearn.ensemble import RandomForestRegressor

            valid_seasons = sorted(
                tourney_data.dropna(subset=BEST_V2)
                .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
            )
            td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
            td[BEST_V2] = td[BEST_V2].fillna(0)

            oof_preds, oof_targets, oof_seasons = [], [], []

            for oof_season in valid_seasons:
                x_train = td.loc[td["Season"] != oof_season, BEST_V2].values
                y_train = td.loc[td["Season"] != oof_season, "PointDiff"].values
                x_val = td.loc[td["Season"] == oof_season, BEST_V2].values
                y_val = td.loc[td["Season"] == oof_season, "PointDiff"].values

                rf = RandomForestRegressor(
                    n_estimators=500, max_depth=6, min_samples_leaf=10,
                    max_features=0.6, random_state=42, n_jobs=-1
                )
                rf.fit(x_train, y_train)
                preds = rf.predict(x_val)

                oof_preds += list(preds)
                oof_targets += list(y_val)
                oof_seasons += [oof_season] * len(y_val)

            oof_preds = np.array(oof_preds)
            oof_targets = np.array(oof_targets)
            oof_seasons = np.array(oof_seasons)

            brier_n = brier_from_raw(oof_preds, oof_targets, oof_seasons, "nested_isotonic")
            brier_s = brier_from_raw(oof_preds, oof_targets, oof_seasons, "spline")
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            if brier_s < best_spline:
                best_spline = brier_s
                print("  *** NEW BEST SPLINE ***", flush=True)
            log_experiment(name, brier_n, status, f"RF 500 trees n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | 35f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 77: Temporal sample weighting ===
    name = "exp77_temporal_weight"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 77: Temporal sample weighting\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            valid_seasons = sorted(
                tourney_data.dropna(subset=BEST_V2)
                .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
            )
            td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
            td[BEST_V2] = td[BEST_V2].fillna(0)

            oof_preds, oof_targets, oof_seasons = [], [], []

            for oof_season in valid_seasons:
                train_mask = td["Season"] != oof_season
                x_train = td.loc[train_mask, BEST_V2].values
                y_train = td.loc[train_mask, "PointDiff"].values
                train_seasons = td.loc[train_mask, "Season"].values.astype(float)
                x_val = td.loc[td["Season"] == oof_season, BEST_V2].values
                y_val = td.loc[td["Season"] == oof_season, "PointDiff"].values

                # Weight = exp decay based on how old the season is relative to oof_season
                season_age = float(oof_season) - train_seasons
                weights = np.exp(-0.05 * season_age)  # half-life ~14 years
                weights = weights / weights.mean()  # normalize so mean weight = 1

                dtrain = xgb.DMatrix(x_train, label=y_train, weight=weights)
                dval = xgb.DMatrix(x_val, label=y_val)
                model = xgb.train(params=BEST_PARAM, dtrain=dtrain, num_boost_round=BEST_ROUNDS)
                preds = model.predict(dval)

                oof_preds += list(preds)
                oof_targets += list(y_val)
                oof_seasons += [oof_season] * len(y_val)

            oof_preds = np.array(oof_preds)
            oof_targets = np.array(oof_targets)
            oof_seasons = np.array(oof_seasons)

            brier_n = brier_from_raw(oof_preds, oof_targets, oof_seasons, "nested_isotonic")
            brier_s = brier_from_raw(oof_preds, oof_targets, oof_seasons, "spline")
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            if brier_s < best_spline:
                best_spline = brier_s
                print("  *** NEW BEST SPLINE ***", flush=True)
            log_experiment(name, brier_n, status, f"temporal weights decay=0.05 n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | 35f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 78: Target clipping (winsorize extreme point diffs) ===
    name = "exp78_target_clip"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 78: Target clipping (winsorize extremes)\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            valid_seasons = sorted(
                tourney_data.dropna(subset=BEST_V2)
                .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
            )
            td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
            td[BEST_V2] = td[BEST_V2].fillna(0)

            oof_preds, oof_targets, oof_seasons = [], [], []

            for oof_season in valid_seasons:
                x_train = td.loc[td["Season"] != oof_season, BEST_V2].values
                y_train = td.loc[td["Season"] != oof_season, "PointDiff"].values
                x_val = td.loc[td["Season"] == oof_season, BEST_V2].values
                y_val = td.loc[td["Season"] == oof_season, "PointDiff"].values

                # Clip training targets to [-25, 25]
                y_train_clipped = np.clip(y_train, -25, 25)

                dtrain = xgb.DMatrix(x_train, label=y_train_clipped)
                dval = xgb.DMatrix(x_val, label=y_val)
                model = xgb.train(params=BEST_PARAM, dtrain=dtrain, num_boost_round=BEST_ROUNDS)
                preds = model.predict(dval)

                oof_preds += list(preds)
                oof_targets += list(y_val)
                oof_seasons += [oof_season] * len(y_val)

            oof_preds = np.array(oof_preds)
            oof_targets = np.array(oof_targets)
            oof_seasons = np.array(oof_seasons)

            brier_n = brier_from_raw(oof_preds, oof_targets, oof_seasons, "nested_isotonic")
            brier_s = brier_from_raw(oof_preds, oof_targets, oof_seasons, "spline")
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            if brier_s < best_spline:
                best_spline = brier_s
                print("  *** NEW BEST SPLINE ***", flush=True)
            log_experiment(name, brier_n, status, f"target clip [-25,25] n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | 35f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 79: Interaction features ===
    name = "exp79_interactions"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 79: Interaction features\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            td = tourney_data.copy()
            # Create interaction features
            td["seed_x_quality_1"] = td["T1_seed"] * td["T1_quality"]
            td["seed_x_quality_2"] = td["T2_seed"] * td["T2_quality"]
            td["elo_x_seed_diff"] = td["elo_diff"] * td["Seed_diff"]
            td["quality_x_winpct_1"] = td["T1_quality"] * td["T1_win_pct"]
            td["quality_x_winpct_2"] = td["T2_quality"] * td["T2_win_pct"]
            td["diff_seed_x_elo"] = td["Seed_diff"] * td["elo_diff"]

            interaction_feats = BEST_V2 + [
                "seed_x_quality_1", "seed_x_quality_2",
                "elo_x_seed_diff",
                "quality_x_winpct_1", "quality_x_winpct_2",
            ]

            preds, targets, seasons = run_loso_raw(td, interaction_feats, BEST_PARAM, BEST_ROUNDS)
            brier_n = brier_from_raw(preds, targets, seasons, "nested_isotonic")
            brier_s = brier_from_raw(preds, targets, seasons, "spline")
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            if brier_s < best_spline:
                best_spline = brier_s
                print("  *** NEW BEST SPLINE ***", flush=True)
            log_experiment(name, brier_n, status, f"interaction feats n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | {len(interaction_feats)}f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 80: Multi-model ensemble (XGB + CatBoost + RF) ===
    name = "exp80_triple_ensemble"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 80: Triple ensemble (XGB + CatBoost + RF)\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            from catboost import CatBoostRegressor
            from sklearn.ensemble import RandomForestRegressor

            valid_seasons = sorted(
                tourney_data.dropna(subset=BEST_V2)
                .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
            )
            td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
            td[BEST_V2] = td[BEST_V2].fillna(0)

            oof_xgb, oof_cb, oof_rf = [], [], []
            oof_targets_list, oof_seasons_list = [], []

            for oof_season in valid_seasons:
                x_train = td.loc[td["Season"] != oof_season, BEST_V2].values
                y_train = td.loc[td["Season"] != oof_season, "PointDiff"].values
                x_val = td.loc[td["Season"] == oof_season, BEST_V2].values
                y_val = td.loc[td["Season"] == oof_season, "PointDiff"].values

                # XGBoost
                dtrain = xgb.DMatrix(x_train, label=y_train)
                dval = xgb.DMatrix(x_val)
                xgb_model = xgb.train(params=BEST_PARAM, dtrain=dtrain, num_boost_round=BEST_ROUNDS)
                xgb_preds = xgb_model.predict(dval)

                # CatBoost
                cb_model = CatBoostRegressor(
                    iterations=1200, learning_rate=0.005, depth=4,
                    l2_leaf_reg=3, subsample=0.6, random_seed=42, verbose=0
                )
                cb_model.fit(x_train, y_train, verbose=0)
                cb_preds = cb_model.predict(x_val)

                # Random Forest
                rf_model = RandomForestRegressor(
                    n_estimators=500, max_depth=6, min_samples_leaf=10,
                    max_features=0.6, random_state=42, n_jobs=-1
                )
                rf_model.fit(x_train, y_train)
                rf_preds = rf_model.predict(x_val)

                oof_xgb += list(xgb_preds)
                oof_cb += list(cb_preds)
                oof_rf += list(rf_preds)
                oof_targets_list += list(y_val)
                oof_seasons_list += [oof_season] * len(y_val)

            oof_xgb = np.array(oof_xgb)
            oof_cb = np.array(oof_cb)
            oof_rf = np.array(oof_rf)
            oof_targets = np.array(oof_targets_list)
            oof_seasons = np.array(oof_seasons_list)
            labels = (oof_targets > 0).astype(int)

            # Try different blending weights
            best_brier = 1.0
            best_weights = (1, 0, 0)
            for w_xgb in np.arange(0.3, 1.01, 0.1):
                for w_cb in np.arange(0, 1.01 - w_xgb, 0.1):
                    w_rf = 1.0 - w_xgb - w_cb
                    if w_rf < -0.01:
                        continue
                    w_rf = max(0, w_rf)
                    blended = w_xgb * oof_xgb + w_cb * oof_cb + w_rf * oof_rf
                    probs = calibrate_spline(blended, labels)
                    b = brier_score_loss(labels, probs)
                    if b < best_brier:
                        best_brier = b
                        best_weights = (w_xgb, w_cb, w_rf)

            # Also do nested isotonic on best blend
            blended_best = best_weights[0] * oof_xgb + best_weights[1] * oof_cb + best_weights[2] * oof_rf
            probs_n = calibrate_nested_isotonic(blended_best, oof_targets, oof_seasons)
            brier_n = brier_score_loss(labels, probs_n)

            el = time.time() - exp_t
            print(f"  Best weights: XGB={best_weights[0]:.1f} CB={best_weights[1]:.1f} RF={best_weights[2]:.1f}", flush=True)
            print(f"  Spline: {best_brier:.6f} | Nested: {brier_n:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            if best_brier < best_spline:
                best_spline = best_brier
                print("  *** NEW BEST SPLINE ***", flush=True)
            log_experiment(name, brier_n, status,
                           f"XGB+CB+RF w={best_weights} n={brier_n:.6f} s={best_brier:.6f} | {el:.0f}s")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    print(f"\n{'='*60}", flush=True)
    print(f"BATCH 8 COMPLETE.", flush=True)
    print(f"Best nested: {best_nested:.6f} | Best spline: {best_spline:.6f}", flush=True)
    print(f"Total: {time.time()-t0:.1f}s", flush=True)
    print(f"{'='*60}", flush=True)
