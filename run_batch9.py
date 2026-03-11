"""
Batch 9: Follow up on interaction features breakthrough (exp79 -> 0.164755 nested).
All experiments report honest nested isotonic Brier.

- exp81: More interaction features (ratio features, more combinations)
- exp82: Only diff-based interactions (no paired T1/T2 interactions)
- exp83: Interactions + temporal weighting (combine two near-misses)
- exp84: Interactions + target clipping
- exp85: Interactions + data augmentation
- exp86: Elo K-factor tuning (sweep K={50,75,125,150})
- exp87: Elo base=1500, width=600 (chess-style)
- exp88: XGB + per-season analysis (find worst seasons, diagnose)
- exp89: Quantile regression (predict median instead of mean)
- exp90: Interactions + lower eta (0.003) + 2000 rounds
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

# Interaction features from exp79
INTERACTION_V1 = BEST_V2 + [
    "seed_x_quality_1", "seed_x_quality_2",
    "elo_x_seed_diff",
    "quality_x_winpct_1", "quality_x_winpct_2",
]

BEST_PARAM = {**BASELINE_PARAM, "eta": 0.005}
BEST_ROUNDS = 1200


def get_existing():
    existing = set()
    if os.path.exists(LOG_FILE):
        log_df = pd.read_csv(LOG_FILE, sep="\t")
        existing = set(log_df["experiment"].values)
    return existing


def add_interaction_features_v1(td):
    """Add the interaction features from exp79."""
    td["seed_x_quality_1"] = td["T1_seed"] * td["T1_quality"]
    td["seed_x_quality_2"] = td["T2_seed"] * td["T2_quality"]
    td["elo_x_seed_diff"] = td["elo_diff"] * td["Seed_diff"]
    td["quality_x_winpct_1"] = td["T1_quality"] * td["T1_win_pct"]
    td["quality_x_winpct_2"] = td["T2_quality"] * td["T2_win_pct"]
    return td


def add_interaction_features_v2(td):
    """Extended interaction features."""
    # V1 interactions
    td = add_interaction_features_v1(td)
    # Ratios (quality/seed, elo/rank)
    td["quality_per_seed_1"] = td["T1_quality"] / (td["T1_seed"].clip(lower=1))
    td["quality_per_seed_2"] = td["T2_quality"] / (td["T2_seed"].clip(lower=1))
    # Elo x PointDiff
    td["elo_x_pdiff_1"] = td["T1_elo"] * td["T1_avg_PointDiff"]
    td["elo_x_pdiff_2"] = td["T2_elo"] * td["T2_avg_PointDiff"]
    # Seed x win_pct
    td["seed_x_winpct_diff"] = td["Seed_diff"] * td["diff_win_pct"]
    # Quality x PointDiff diff
    td["quality_x_pdiff_diff"] = td["diff_quality"] * td["diff_PointDiff"]
    return td


INTERACTION_V2_EXTRA = [
    "quality_per_seed_1", "quality_per_seed_2",
    "elo_x_pdiff_1", "elo_x_pdiff_2",
    "seed_x_winpct_diff",
    "quality_x_pdiff_diff",
]


def add_diff_interactions(td):
    """Only diff-based interactions (no paired T1/T2)."""
    td["elo_x_seed_diff"] = td["elo_diff"] * td["Seed_diff"]
    td["quality_x_pdiff_diff"] = td["diff_quality"] * td["diff_PointDiff"]
    td["seed_x_winpct_diff"] = td["Seed_diff"] * td["diff_win_pct"]
    td["elo_x_quality_diff"] = td["elo_diff"] * td["diff_quality"]
    td["rank_x_seed_diff"] = td["diff_rank_mean"] * td["Seed_diff"]
    return td


DIFF_INTERACTIONS = [
    "elo_x_seed_diff", "quality_x_pdiff_diff",
    "seed_x_winpct_diff", "elo_x_quality_diff", "rank_x_seed_diff",
]


def run_loso_raw(tourney_data, features, param, num_rounds, sample_weights=None):
    """LOSO returning raw predictions. Optional sample_weights dict {season: weights_array}."""
    valid_seasons = sorted(
        tourney_data.dropna(subset=features)
        .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
    )
    td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
    td[features] = td[features].fillna(0)

    oof_preds, oof_targets, oof_seasons = [], [], []

    for oof_season in valid_seasons:
        train_mask = td["Season"] != oof_season
        x_train = td.loc[train_mask, features].values
        y_train = td.loc[train_mask, "PointDiff"].values
        x_val = td.loc[td["Season"] == oof_season, features].values
        y_val = td.loc[td["Season"] == oof_season, "PointDiff"].values

        dtrain_kwargs = {"data": x_train, "label": y_train}
        if sample_weights == "temporal":
            train_seasons = td.loc[train_mask, "Season"].values.astype(float)
            season_age = float(oof_season) - train_seasons
            weights = np.exp(-0.05 * season_age)
            weights = weights / weights.mean()
            dtrain_kwargs["weight"] = weights

        dtrain = xgb.DMatrix(**dtrain_kwargs)
        dval = xgb.DMatrix(x_val, label=y_val)
        model = xgb.train(params=param, dtrain=dtrain, num_boost_round=num_rounds)
        preds = model.predict(dval)

        oof_preds += list(preds)
        oof_targets += list(y_val)
        oof_seasons += [oof_season] * len(y_val)

    return np.array(oof_preds), np.array(oof_targets), np.array(oof_seasons)


def run_loso_raw_augmented(tourney_data, features, param, num_rounds):
    """LOSO with data augmentation: swap T1/T2."""
    valid_seasons = sorted(
        tourney_data.dropna(subset=features)
        .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
    )
    td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
    td[features] = td[features].fillna(0)

    t1_feats = [f for f in features if f.startswith("T1_")]
    t2_feats = [f for f in features if f.startswith("T2_")]
    diff_feats = [f for f in features if f.startswith("diff_") or f in ("Seed_diff", "elo_diff")]
    # Identify paired interaction features containing _1/_2
    pair1_feats = [f for f in features if f.endswith("_1") and f not in t1_feats + t2_feats]
    pair2_feats = [f for f in features if f.endswith("_2") and f not in t1_feats + t2_feats]
    # Other interaction features that are diff-based
    other_diff = [f for f in features if f not in t1_feats + t2_feats + diff_feats + pair1_feats + pair2_feats
                  and f not in ("men_women",)]

    oof_preds, oof_targets, oof_seasons = [], [], []

    for oof_season in valid_seasons:
        train_mask = td["Season"] != oof_season
        val_mask = td["Season"] == oof_season

        x_train_orig = td.loc[train_mask, features].values
        y_train_orig = td.loc[train_mask, "PointDiff"].values

        # Create swapped version
        swap_df = td.loc[train_mask].copy()
        # Swap T1<->T2 features
        for t1f in t1_feats:
            t2f = t1f.replace("T1_", "T2_")
            if t2f in features:
                swap_df[t1f], swap_df[t2f] = td.loc[train_mask, t2f].values.copy(), td.loc[train_mask, t1f].values.copy()
        # Negate diff features
        for df in diff_feats:
            swap_df[df] = -swap_df[df]
        # Swap paired _1/_2 interaction features
        for p1, p2 in zip(pair1_feats, pair2_feats):
            swap_df[p1], swap_df[p2] = td.loc[train_mask, p2].values.copy(), td.loc[train_mask, p1].values.copy()
        # Negate other diff-like interactions
        for f in other_diff:
            swap_df[f] = -swap_df[f]

        x_train_swap = swap_df[features].values
        y_train_swap = -y_train_orig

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


def run_loso_raw_clipped(tourney_data, features, param, num_rounds, clip_val=25):
    """LOSO with target clipping."""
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

        y_train_clipped = np.clip(y_train, -clip_val, clip_val)
        dtrain = xgb.DMatrix(x_train, label=y_train_clipped)
        dval = xgb.DMatrix(x_val, label=y_val)
        model = xgb.train(params=param, dtrain=dtrain, num_boost_round=num_rounds)
        preds = model.predict(dval)

        oof_preds += list(preds)
        oof_targets += list(y_val)
        oof_seasons += [oof_season] * len(y_val)

    return np.array(oof_preds), np.array(oof_targets), np.array(oof_seasons)


def calibrate_spline(preds, labels, test_preds=None):
    t = 25
    dat = sorted(zip(preds, labels), key=lambda x: x[0])
    pred_sorted, label_sorted = zip(*dat)
    spline = UnivariateSpline(np.clip(pred_sorted, -t, t), label_sorted, k=5)
    if test_preds is not None:
        return np.clip(spline(np.clip(test_preds, -t, t)), 0.01, 0.99)
    return np.clip(spline(np.clip(preds, -t, t)), 0.01, 0.99)


def calibrate_nested_isotonic(all_preds, all_targets, all_seasons):
    valid_seasons = sorted(set(all_seasons))
    oof_probs = np.zeros_like(all_preds)
    for oof_season in valid_seasons:
        mask = all_seasons == oof_season
        cal_mask = ~mask
        iso = IsotonicRegression(out_of_bounds='clip')
        iso.fit(all_preds[cal_mask], (all_targets[cal_mask] > 0).astype(int))
        oof_probs[mask] = np.clip(iso.predict(all_preds[mask]), 0.01, 0.99)
    return oof_probs


def brier_nested(preds, targets, seasons):
    """Compute honest nested isotonic Brier."""
    labels = (targets > 0).astype(int)
    probs = calibrate_nested_isotonic(preds, targets, seasons)
    return brier_score_loss(labels, probs)


def brier_spline(preds, targets, seasons):
    labels = (targets > 0).astype(int)
    probs = calibrate_spline(preds, labels)
    return brier_score_loss(labels, probs)


def per_season_brier(preds, targets, seasons):
    """Return dict of per-season Brier scores (nested isotonic)."""
    labels = (targets > 0).astype(int)
    probs = calibrate_nested_isotonic(preds, targets, seasons)
    result = {}
    for s in sorted(set(seasons)):
        mask = seasons == s
        if mask.sum() > 0:
            result[s] = brier_score_loss(labels[mask], probs[mask])
    return result


def build_features_with_elo(regular_results, tourney_results, seeds,
                            k_factor=100, base_elo=1000, elo_width=400):
    """Rebuild features with custom Elo parameters."""
    from run_experiments import prepare_data
    regular_data = prepare_data(regular_results)
    tourney_data = prepare_data(tourney_results)

    # Seeds
    seeds_proc = seeds.copy()
    seeds_proc["seed"] = seeds_proc["Seed"].apply(lambda x: int(x[1:3]))
    seeds_T1 = seeds_proc[["Season", "TeamID", "seed"]].copy()
    seeds_T2 = seeds_proc[["Season", "TeamID", "seed"]].copy()
    seeds_T1.columns = ["Season", "T1_TeamID", "T1_seed"]
    seeds_T2.columns = ["Season", "T2_TeamID", "T2_seed"]

    tourney_data = tourney_data[["Season", "T1_TeamID", "T2_TeamID", "PointDiff", "win", "men_women"]].copy()
    tourney_data = pd.merge(tourney_data, seeds_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, seeds_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["Seed_diff"] = tourney_data["T2_seed"] - tourney_data["T1_seed"]

    # Season averages
    boxcols = [
        "T1_Score", "T1_FGM", "T1_FGA", "T1_FGM3", "T1_FGA3", "T1_FTM", "T1_FTA",
        "T1_OR", "T1_DR", "T1_Ast", "T1_TO", "T1_Stl", "T1_Blk", "T1_PF",
        "T2_Score", "T2_FGM", "T2_FGA", "T2_FGM3", "T2_FGA3", "T2_FTM", "T2_FTA",
        "T2_OR", "T2_DR", "T2_Ast", "T2_TO", "T2_Stl", "T2_Blk", "T2_PF",
        "PointDiff",
    ]
    ss = regular_data.groupby(["Season", "T1_TeamID"])[boxcols].agg("mean").reset_index()
    ss_T1 = ss.copy()
    ss_T1.columns = ["T1_avg_" + x.replace("T1_", "").replace("T2_", "opponent_") for x in list(ss_T1.columns)]
    ss_T1 = ss_T1.rename({"T1_avg_Season": "Season", "T1_avg_TeamID": "T1_TeamID"}, axis=1)
    ss_T2 = ss.copy()
    ss_T2.columns = ["T2_avg_" + x.replace("T1_", "").replace("T2_", "opponent_") for x in list(ss_T2.columns)]
    ss_T2 = ss_T2.rename({"T2_avg_Season": "Season", "T2_avg_TeamID": "T2_TeamID"}, axis=1)
    tourney_data = pd.merge(tourney_data, ss_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, ss_T2, on=["Season", "T2_TeamID"], how="left")

    # Win pct
    win_pct = regular_data.groupby(["Season", "T1_TeamID"])["win"].agg(["mean", "count"]).reset_index()
    win_pct.columns = ["Season", "T1_TeamID", "win_pct", "n_games"]
    wp_T1 = win_pct.copy(); wp_T1.columns = ["Season", "T1_TeamID", "T1_win_pct", "T1_n_games"]
    wp_T2 = win_pct.copy(); wp_T2.columns = ["Season", "T2_TeamID", "T2_win_pct", "T2_n_games"]
    tourney_data = pd.merge(tourney_data, wp_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, wp_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["diff_win_pct"] = tourney_data["T1_win_pct"] - tourney_data["T2_win_pct"]

    # Custom Elo
    elos = []
    for season in sorted(set(seeds_proc["Season"])):
        ss_r = regular_data.loc[regular_data["Season"] == season]
        ss_r = ss_r.loc[ss_r["win"] == 1].reset_index(drop=True)
        teams = set(ss_r["T1_TeamID"]) | set(ss_r["T2_TeamID"])
        elo = dict(zip(teams, [base_elo] * len(teams)))
        for i in range(ss_r.shape[0]):
            w, l = ss_r.loc[i, "T1_TeamID"], ss_r.loc[i, "T2_TeamID"]
            exp_win = 1.0 / (1 + 10 ** ((elo[l] - elo[w]) / elo_width))
            change = k_factor * (1 - exp_win)
            elo[w] += change
            elo[l] -= change
        elo_df = pd.DataFrame.from_dict(elo, orient="index").reset_index()
        elo_df = elo_df.rename({"index": "TeamID", 0: "elo"}, axis=1)
        elo_df["Season"] = season
        elos.append(elo_df)
    elos = pd.concat(elos)
    elos_T1 = elos.copy().rename({"TeamID": "T1_TeamID", "elo": "T1_elo"}, axis=1)
    elos_T2 = elos.copy().rename({"TeamID": "T2_TeamID", "elo": "T2_elo"}, axis=1)
    tourney_data = pd.merge(tourney_data, elos_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, elos_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["elo_diff"] = tourney_data["T1_elo"] - tourney_data["T2_elo"]

    # GLM quality  
    print("  Computing GLM quality...", flush=True)
    rd = regular_data.copy()
    rd["ST1"] = rd["Season"].astype(str) + "/" + rd["T1_TeamID"].astype(str)
    rd["ST2"] = rd["Season"].astype(str) + "/" + rd["T2_TeamID"].astype(str)
    seeds_st1 = seeds_proc[["Season", "TeamID"]].copy()
    seeds_st1["ST"] = seeds_st1["Season"].astype(str) + "/" + seeds_st1["TeamID"].astype(str)
    st = set(seeds_st1["ST"])
    st = st | set(rd.loc[(rd["T1_Score"] > rd["T2_Score"]) & (rd["ST2"].isin(st)), "ST1"])
    dt = rd.loc[rd["ST1"].isin(st) | rd["ST2"].isin(st)].copy()
    dt["T1_TID_str"] = dt["T1_TeamID"].astype(str)
    dt["T2_TID_str"] = dt["T2_TeamID"].astype(str)
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr as sparse_lsqr
    qualites = []
    for season in sorted(set(seeds_proc["Season"])):
        ds = dt[dt["Season"] == season]
        teams = sorted(set(ds["T1_TID_str"]) | set(ds["T2_TID_str"]))
        t2i = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        rows, cols, vals, y = [], [], [], []
        for _, r in ds.iterrows():
            idx = len(y)
            rows += [idx, idx]; cols += [t2i[r["T1_TID_str"]], t2i[r["T2_TID_str"]]]; vals += [1, -1]
            y.append(r["T1_Score"] - r["T2_Score"])
        A = coo_matrix((vals, (rows, cols)), shape=(len(y), n)).tocsr()
        result = sparse_lsqr(A, np.array(y))
        coefs = result[0]
        for t, i in t2i.items():
            qualites.append({"Season": season, "TeamID": int(t), "quality": coefs[i]})
    q_df = pd.DataFrame(qualites)
    q_T1 = q_df.copy().rename({"TeamID": "T1_TeamID", "quality": "T1_quality"}, axis=1)
    q_T2 = q_df.copy().rename({"TeamID": "T2_TeamID", "quality": "T2_quality"}, axis=1)
    tourney_data = pd.merge(tourney_data, q_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, q_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["diff_quality"] = tourney_data["T1_quality"] - tourney_data["T2_quality"]
    tourney_data["diff_PointDiff"] = tourney_data["T1_avg_PointDiff"] - tourney_data["T2_avg_PointDiff"]

    # Massey ordinals  
    print("  Loading Massey ordinals...", flush=True)
    massey = pd.read_csv(os.path.join(SCRIPT_DIR, "data", "MMasseyOrdinals.csv"))
    last_day = massey.groupby(["Season", "SystemName"])["RankingDayNum"].max().reset_index()
    last_day.columns = ["Season", "SystemName", "MaxDay"]
    massey = pd.merge(massey, last_day, on=["Season", "SystemName"])
    massey = massey[massey["RankingDayNum"] == massey["MaxDay"]]
    systems = massey["SystemName"].unique()
    print(f"  Using {len(systems)} ranking systems", flush=True)
    team_ranks = massey.groupby(["Season", "TeamID"])["OrdinalRank"].agg(["mean","median","min","max","std"]).reset_index()
    team_ranks.columns = ["Season", "TeamID", "rank_mean", "rank_median", "rank_min", "rank_max", "rank_std"]
    r_T1 = team_ranks.copy(); r_T1.columns = ["Season", "T1_TeamID"] + ["T1_" + c for c in team_ranks.columns[2:]]
    r_T2 = team_ranks.copy(); r_T2.columns = ["Season", "T2_TeamID"] + ["T2_" + c for c in team_ranks.columns[2:]]
    tourney_data = pd.merge(tourney_data, r_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, r_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["diff_rank_mean"] = tourney_data["T1_rank_mean"] - tourney_data["T2_rank_mean"]

    return tourney_data, regular_data


if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("BATCH 9: Interaction features deep dive", flush=True)
    print("=" * 60, flush=True)

    t0 = time.time()
    regular_results, tourney_results, seeds = load_data()
    tourney_data, regular_data = build_features_v2(regular_results, tourney_results, seeds)
    print(f"Features built in {time.time()-t0:.1f}s", flush=True)

    existing = get_existing()

    best_nested = 0.164755  # exp79

    # === EXP 81: Extended interaction features ===
    name = "exp81_interactions_v2"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 81: Extended interaction features\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            td = add_interaction_features_v2(tourney_data.copy())
            feats = INTERACTION_V1 + INTERACTION_V2_EXTRA
            preds, targets, seasons = run_loso_raw(td, feats, BEST_PARAM, BEST_ROUNDS)
            brier_n = brier_nested(preds, targets, seasons)
            brier_s = brier_spline(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier_n, status, f"extended interactions n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | {len(feats)}f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 82: Only diff-based interactions ===
    name = "exp82_diff_interactions"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 82: Diff-based interactions only\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            td = add_diff_interactions(tourney_data.copy())
            feats = BEST_V2 + DIFF_INTERACTIONS
            preds, targets, seasons = run_loso_raw(td, feats, BEST_PARAM, BEST_ROUNDS)
            brier_n = brier_nested(preds, targets, seasons)
            brier_s = brier_spline(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier_n, status, f"diff interactions n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | {len(feats)}f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 83: Interactions + temporal weighting ===
    name = "exp83_interact_temporal"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 83: Interactions + temporal weighting\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            td = add_interaction_features_v1(tourney_data.copy())
            preds, targets, seasons = run_loso_raw(td, INTERACTION_V1, BEST_PARAM, BEST_ROUNDS,
                                                    sample_weights="temporal")
            brier_n = brier_nested(preds, targets, seasons)
            brier_s = brier_spline(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier_n, status, f"interact+temporal n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | 40f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 84: Interactions + target clipping ===
    name = "exp84_interact_clip"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 84: Interactions + target clipping\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            td = add_interaction_features_v1(tourney_data.copy())
            preds, targets, seasons = run_loso_raw_clipped(td, INTERACTION_V1, BEST_PARAM, BEST_ROUNDS, clip_val=25)
            brier_n = brier_nested(preds, targets, seasons)
            brier_s = brier_spline(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier_n, status, f"interact+clip25 n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | 40f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 85: Interactions + data augmentation ===
    name = "exp85_interact_augment"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 85: Interactions + augmentation\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            td = add_interaction_features_v1(tourney_data.copy())
            preds, targets, seasons = run_loso_raw_augmented(td, INTERACTION_V1, BEST_PARAM, BEST_ROUNDS)
            brier_n = brier_nested(preds, targets, seasons)
            brier_s = brier_spline(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier_n, status, f"interact+augment n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | 40f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 86: Elo K-factor sweep ===
    name = "exp86_elo_kfactor"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 86: Elo K-factor sweep\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            best_k_brier = 1.0
            best_k = 100
            for k in [50, 75, 125, 150, 200]:
                print(f"  K={k}...", end="", flush=True)
                td_k, _ = build_features_with_elo(regular_results, tourney_results, seeds,
                                                   k_factor=k, base_elo=1000, elo_width=400)
                td_k = add_interaction_features_v1(td_k)
                p, t, s = run_loso_raw(td_k, INTERACTION_V1, BEST_PARAM, BEST_ROUNDS)
                bn = brier_nested(p, t, s)
                print(f" nested={bn:.6f}", flush=True)
                if bn < best_k_brier:
                    best_k_brier = bn
                    best_k = k

            el = time.time() - exp_t
            print(f"  Best K={best_k}, Brier={best_k_brier:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if best_k_brier < best_nested else "no_improvement"
            if best_k_brier < best_nested:
                best_nested = best_k_brier
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, best_k_brier, status, f"Elo K={best_k} best={best_k_brier:.6f} | {el:.0f}s | 40f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 87: Elo base=1500, width=600 ===
    name = "exp87_elo_chess"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 87: Chess-style Elo (base=1500, width=600)\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            td_c, _ = build_features_with_elo(regular_results, tourney_results, seeds,
                                               k_factor=100, base_elo=1500, elo_width=600)
            td_c = add_interaction_features_v1(td_c)
            preds, targets, seasons = run_loso_raw(td_c, INTERACTION_V1, BEST_PARAM, BEST_ROUNDS)
            brier_n = brier_nested(preds, targets, seasons)
            brier_s = brier_spline(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier_n, status, f"chess Elo 1500/600 n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | 40f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 88: Per-season analysis + interactions ===
    name = "exp88_per_season"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 88: Per-season Brier analysis\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            td = add_interaction_features_v1(tourney_data.copy())
            preds, targets, seasons = run_loso_raw(td, INTERACTION_V1, BEST_PARAM, BEST_ROUNDS)
            brier_n = brier_nested(preds, targets, seasons)
            ps = per_season_brier(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Overall nested: {brier_n:.6f} | Time: {el:.1f}s", flush=True)
            print("  Per-season Brier:", flush=True)
            worst_seasons = sorted(ps.items(), key=lambda x: x[1], reverse=True)
            for s, b in worst_seasons:
                marker = " <<<" if b > 0.20 else ""
                print(f"    {int(s)}: {b:.6f}{marker}", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            log_experiment(name, brier_n, status,
                           f"per-season analysis, worst={worst_seasons[0][0]:.0f}:{worst_seasons[0][1]:.4f} | {el:.0f}s | 40f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 89: Quantile regression (median) ===
    name = "exp89_quantile"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 89: Quantile regression (median)\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            q_param = {**BEST_PARAM, "objective": "reg:quantileerror", "quantile_alpha": 0.5}
            td = add_interaction_features_v1(tourney_data.copy())
            preds, targets, seasons = run_loso_raw(td, INTERACTION_V1, q_param, BEST_ROUNDS)
            brier_n = brier_nested(preds, targets, seasons)
            brier_s = brier_spline(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier_n, status, f"quantile median n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | 40f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 90: Interactions + lower eta ===
    name = "exp90_interact_low_eta"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 90: Interactions + very low eta (0.003)\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            slow_param = {**BEST_PARAM, "eta": 0.003}
            td = add_interaction_features_v1(tourney_data.copy())
            preds, targets, seasons = run_loso_raw(td, INTERACTION_V1, slow_param, 2000)
            brier_n = brier_nested(preds, targets, seasons)
            brier_s = brier_spline(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier_n, status, f"interact+eta0.003+2000r n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | 40f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    print(f"\n{'='*60}", flush=True)
    print(f"BATCH 9 COMPLETE.", flush=True)
    print(f"Best nested: {best_nested:.6f}", flush=True)
    print(f"Total: {time.time()-t0:.1f}s", flush=True)
    print(f"{'='*60}", flush=True)
