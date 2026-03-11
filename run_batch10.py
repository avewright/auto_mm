"""
Batch 10: Push past nested 0.164023 with new features & combinations.
Focus: K=150 Elo as new default, possession-based efficiency features,
variance/consistency features, better ensembles, calibration combos.

Experiments:
- exp91: K=150 Elo + isotonic calibration (combine two best ideas)
- exp92: Possession-based tempo/efficiency features  
- exp93: Variance/consistency features (std dev of game scores)
- exp94: K=150 Elo + variance + interactions
- exp95: Multi-seed (3) with K=150 Elo
- exp96: XGB + Ridge regression blend
- exp97: Recency-weighted season stats (exp decay recent games)
- exp98: Opponent-adjusted net efficiency 
- exp99: K=150 Elo + all promising new features
- exp100: Bayesian-optimized hyperparams via random sweep
"""
import os, sys, time, traceback, datetime
import numpy as np, pandas as pd
import xgboost as xgb
import warnings
from sklearn.metrics import brier_score_loss
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from scipy.interpolate import UnivariateSpline
from scipy import sparse
from scipy.sparse.linalg import lsqr

warnings.filterwarnings("ignore")
np.random.seed(42)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
LOG_FILE = os.path.join(SCRIPT_DIR, "experiments.tsv")

sys.path.insert(0, SCRIPT_DIR)
from run_experiments import load_data, prepare_data, log_experiment, BASELINE_PARAM, BASELINE_ROUNDS

BEST_PARAM = {**BASELINE_PARAM, "eta": 0.005}
BEST_ROUNDS = 1200
BEST_NESTED = 0.164023  # exp86 K=150


def get_existing():
    existing = set()
    if os.path.exists(LOG_FILE):
        log_df = pd.read_csv(LOG_FILE, sep="\t")
        existing = set(log_df["experiment"].values)
    return existing


# ══════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════

def build_features_v3(regular_results, tourney_results, seeds, k_factor=150):
    """Build features with K=150 Elo + possession stats + variance + Massey."""
    regular_data = prepare_data(regular_results)
    tourney_data = prepare_data(tourney_results)

    # ── Seeds ──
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

    # ── Season averages ──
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

    # ── Win percentage ──
    win_pct = regular_data.groupby(["Season", "T1_TeamID"])["win"].agg(["mean", "count"]).reset_index()
    win_pct.columns = ["Season", "T1_TeamID", "win_pct", "n_games"]
    wp_T1 = win_pct.copy(); wp_T1.columns = ["Season", "T1_TeamID", "T1_win_pct", "T1_n_games"]
    wp_T2 = win_pct.copy(); wp_T2.columns = ["Season", "T2_TeamID", "T2_win_pct", "T2_n_games"]
    tourney_data = pd.merge(tourney_data, wp_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, wp_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["diff_win_pct"] = tourney_data["T1_win_pct"] - tourney_data["T2_win_pct"]

    # ── Elo with K=150 ──
    base_elo, elo_width = 1000, 400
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

    # ── GLM quality ──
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
    dt.loc[~dt["ST1"].isin(st), "T1_TID_str"] = "0000"
    dt.loc[~dt["ST2"].isin(st), "T2_TID_str"] = "0000"
    glm_quality = []
    for s in sorted(set(seeds_proc["Season"])):
        for mw, min_s in [(0, 2010), (1, 2003)]:
            if s < min_s: continue
            subset = dt.loc[(dt["Season"] == s) & (dt["men_women"] == mw)].reset_index(drop=True)
            if len(subset) < 10: continue
            try:
                teams = sorted(set(subset["T1_TID_str"]) | set(subset["T2_TID_str"]))
                ti = {t: i for i, t in enumerate(teams)}
                n_t, n_g = len(teams), len(subset)
                rows = np.arange(n_g)
                c1 = subset["T1_TID_str"].map(ti).values
                c2 = subset["T2_TID_str"].map(ti).values
                y_glm = subset["PointDiff"].values.astype(np.float64)
                data = np.concatenate([np.ones(n_g), -np.ones(n_g)])
                X = sparse.csr_matrix((data, (np.concatenate([rows, rows]), np.concatenate([c1, c2]))), shape=(n_g, n_t))
                q = lsqr(X, y_glm)[0]
                qdf = pd.DataFrame({"TeamID": teams, "quality": q, "Season": s})
                qdf = qdf[qdf["TeamID"] != "0000"].copy()
                qdf["TeamID"] = qdf["TeamID"].astype(int)
                glm_quality.append(qdf)
            except: pass
    glm_quality = pd.concat(glm_quality).reset_index(drop=True)
    gq_T1 = glm_quality.rename(columns={"TeamID": "T1_TeamID", "quality": "T1_quality"})
    gq_T2 = glm_quality.rename(columns={"TeamID": "T2_TeamID", "quality": "T2_quality"})
    tourney_data = pd.merge(tourney_data, gq_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, gq_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["diff_quality"] = tourney_data["T1_quality"] - tourney_data["T2_quality"]
    tourney_data["diff_PointDiff"] = tourney_data["T1_avg_PointDiff"] - tourney_data["T2_avg_PointDiff"]

    # ── Massey Ordinals ──
    print("  Loading Massey ordinals...", flush=True)
    mo = pd.read_csv(f"{DATA_DIR}/MMasseyOrdinals.csv")
    system_coverage = mo.groupby("SystemName")["Season"].nunique()
    good_systems = system_coverage[system_coverage >= 18].index.tolist()
    good_systems = [s for s in good_systems if s not in ['AP', 'USA']]
    mo_final = mo[mo.SystemName.isin(good_systems)].copy()
    mo_final = mo_final[mo_final.RankingDayNum <= 133].copy()
    mo_final = mo_final.sort_values("RankingDayNum").groupby(["Season", "SystemName", "TeamID"]).tail(1)
    team_ranks = mo_final.groupby(["Season", "TeamID"])["OrdinalRank"].agg(["mean", "median", "min", "max", "std"]).reset_index()
    team_ranks.columns = ["Season", "TeamID", "rank_mean", "rank_median", "rank_min", "rank_max", "rank_std"]
    team_ranks["rank_std"] = team_ranks["rank_std"].fillna(0)
    r_T1 = team_ranks.copy(); r_T1.columns = ["Season", "T1_TeamID"] + ["T1_" + c for c in team_ranks.columns[2:]]
    r_T2 = team_ranks.copy(); r_T2.columns = ["Season", "T2_TeamID"] + ["T2_" + c for c in team_ranks.columns[2:]]
    tourney_data = pd.merge(tourney_data, r_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, r_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["diff_rank_mean"] = tourney_data["T1_rank_mean"] - tourney_data["T2_rank_mean"]

    # ── Strength of Schedule ──
    rd_all = regular_data[["Season", "T1_TeamID", "T2_TeamID"]].copy()
    rd_all = pd.merge(rd_all, elos.rename(columns={"TeamID": "T2_TeamID", "elo": "opp_elo"}),
                      on=["Season", "T2_TeamID"], how="left")
    sos = rd_all.groupby(["Season", "T1_TeamID"])["opp_elo"].mean().reset_index()
    sos.columns = ["Season", "T1_TeamID", "T1_sos"]
    sos_T2 = sos.copy(); sos_T2.columns = ["Season", "T2_TeamID", "T2_sos"]
    tourney_data = pd.merge(tourney_data, sos, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, sos_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["sos_diff"] = tourney_data["T1_sos"] - tourney_data["T2_sos"]

    # ══════ NEW FEATURES ══════

    # ── Possession-based efficiency ──
    # Possessions ≈ FGA - OR + TO + 0.475*FTA (Dean Oliver formula)
    # We compute from team averages
    for prefix in ["T1", "T2"]:
        fga = tourney_data[f"{prefix}_avg_FGA"]
        orb = tourney_data[f"{prefix}_avg_OR"]
        to = tourney_data[f"{prefix}_avg_TO"]
        fta = tourney_data[f"{prefix}_avg_FTA"]
        poss = fga - orb + to + 0.475 * fta
        tourney_data[f"{prefix}_poss"] = poss
        tourney_data[f"{prefix}_off_eff"] = tourney_data[f"{prefix}_avg_Score"] / poss.clip(1) * 100
        # Defensive efficiency: opponent score per own possession estimate
        opp_score = tourney_data[f"{prefix}_avg_opponent_Score"] if f"{prefix}_avg_opponent_Score" in tourney_data.columns else None
        if opp_score is not None:
            tourney_data[f"{prefix}_def_eff"] = opp_score / poss.clip(1) * 100
            tourney_data[f"{prefix}_net_eff"] = tourney_data[f"{prefix}_off_eff"] - tourney_data[f"{prefix}_def_eff"]
    if "T1_net_eff" in tourney_data.columns:
        tourney_data["diff_off_eff"] = tourney_data["T1_off_eff"] - tourney_data["T2_off_eff"]
        tourney_data["diff_def_eff"] = tourney_data["T1_def_eff"] - tourney_data["T2_def_eff"]
        tourney_data["diff_net_eff"] = tourney_data["T1_net_eff"] - tourney_data["T2_net_eff"]
        tourney_data["diff_poss"] = tourney_data["T1_poss"] - tourney_data["T2_poss"]

    # ── Variance / consistency features ──
    # Std dev of PointDiff across regular season games
    pd_std = regular_data.groupby(["Season", "T1_TeamID"])["PointDiff"].std().reset_index()
    pd_std.columns = ["Season", "T1_TeamID", "pdiff_std"]
    std_T1 = pd_std.copy(); std_T1.columns = ["Season", "T1_TeamID", "T1_pdiff_std"]
    std_T2 = pd_std.copy(); std_T2.columns = ["Season", "T2_TeamID", "T2_pdiff_std"]
    tourney_data = pd.merge(tourney_data, std_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, std_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["diff_pdiff_std"] = tourney_data["T1_pdiff_std"] - tourney_data["T2_pdiff_std"]

    # Win streak / close games ratio
    regular_data["close_game"] = (regular_data["PointDiff"].abs() <= 5).astype(int)
    close_pct = regular_data.groupby(["Season", "T1_TeamID"])["close_game"].mean().reset_index()
    close_pct.columns = ["Season", "T1_TeamID", "close_pct"]
    # Win% in close games
    close_wins = regular_data[regular_data["close_game"] == 1].groupby(["Season", "T1_TeamID"])["win"].mean().reset_index()
    close_wins.columns = ["Season", "T1_TeamID", "close_win_pct"]
    cp_T1 = close_pct.copy(); cp_T1.columns = ["Season", "T1_TeamID", "T1_close_pct"]
    cp_T2 = close_pct.copy(); cp_T2.columns = ["Season", "T2_TeamID", "T2_close_pct"]
    cw_T1 = close_wins.copy(); cw_T1.columns = ["Season", "T1_TeamID", "T1_close_win_pct"]
    cw_T2 = close_wins.copy(); cw_T2.columns = ["Season", "T2_TeamID", "T2_close_win_pct"]
    tourney_data = pd.merge(tourney_data, cp_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, cp_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, cw_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, cw_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["diff_close_pct"] = tourney_data["T1_close_pct"] - tourney_data["T2_close_pct"]

    # ── Recency-weighted season stats (exponential decay) ──
    # Weight recent games more heavily. Decay = exp(-0.02 * (max_day - day))
    rec_stats = []
    for season in sorted(regular_data["Season"].unique()):
        sd = regular_data[regular_data["Season"] == season].copy()
        max_day = sd["DayNum"].max()
        sd["weight"] = np.exp(-0.02 * (max_day - sd["DayNum"]))
        for tid in sd["T1_TeamID"].unique():
            tm = sd[sd["T1_TeamID"] == tid]
            w = tm["weight"].values
            wsum = w.sum()
            if wsum < 1e-9: continue
            rec_pdiff = np.average(tm["PointDiff"].values, weights=w)
            rec_score = np.average(tm["T1_Score"].values, weights=w)
            rec_stats.append({"Season": season, "T1_TeamID": tid,
                            "rec_pdiff": rec_pdiff, "rec_score": rec_score})
    rec_df = pd.DataFrame(rec_stats)
    rec_T1 = rec_df.copy(); rec_T1.columns = ["Season", "T1_TeamID", "T1_rec_pdiff", "T1_rec_score"]
    rec_T2 = rec_df.copy(); rec_T2.columns = ["Season", "T2_TeamID", "T2_rec_pdiff", "T2_rec_score"]
    tourney_data = pd.merge(tourney_data, rec_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, rec_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["diff_rec_pdiff"] = tourney_data["T1_rec_pdiff"] - tourney_data["T2_rec_pdiff"]

    return tourney_data, regular_data


# ══════════════════════════════════════════════════════════════
# LOSO + CALIBRATION UTILITIES
# ══════════════════════════════════════════════════════════════

def run_loso_raw(tourney_data, features, param, num_rounds):
    """LOSO returning raw point-diff predictions."""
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
        dtrain = xgb.DMatrix(x_train, label=y_train)
        dval = xgb.DMatrix(x_val, label=y_val)
        model = xgb.train(params=param, dtrain=dtrain, num_boost_round=num_rounds)
        preds = model.predict(dval)
        oof_preds += list(preds)
        oof_targets += list(y_val)
        oof_seasons += [oof_season] * len(y_val)
    return np.array(oof_preds), np.array(oof_targets), np.array(oof_seasons)


def run_loso_raw_multiseed(tourney_data, features, param, num_rounds, n_seeds=3):
    """LOSO with multi-seed averaging."""
    valid_seasons = sorted(
        tourney_data.dropna(subset=features)
        .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
    )
    td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
    td[features] = td[features].fillna(0)
    oof_preds_total = None
    oof_targets, oof_seasons = None, None
    for seed_i in range(n_seeds):
        seed_param = {**param, "seed": 42 + seed_i * 17}
        oof_preds, oof_tgt, oof_ssn = [], [], []
        for oof_season in valid_seasons:
            train_mask = td["Season"] != oof_season
            x_train = td.loc[train_mask, features].values
            y_train = td.loc[train_mask, "PointDiff"].values
            x_val = td.loc[td["Season"] == oof_season, features].values
            y_val = td.loc[td["Season"] == oof_season, "PointDiff"].values
            dtrain = xgb.DMatrix(x_train, label=y_train)
            dval = xgb.DMatrix(x_val, label=y_val)
            model = xgb.train(params=seed_param, dtrain=dtrain, num_boost_round=num_rounds)
            preds = model.predict(dval)
            oof_preds += list(preds)
            oof_tgt += list(y_val)
            oof_ssn += [oof_season] * len(y_val)
        p = np.array(oof_preds)
        if oof_preds_total is None:
            oof_preds_total = p
            oof_targets = np.array(oof_tgt)
            oof_seasons = np.array(oof_ssn)
        else:
            oof_preds_total += p
    oof_preds_total /= n_seeds
    return oof_preds_total, oof_targets, oof_seasons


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


def calibrate_spline(preds, labels):
    t = 25
    dat = sorted(zip(preds, labels), key=lambda x: x[0])
    pred_sorted, label_sorted = zip(*dat)
    spline = UnivariateSpline(np.clip(pred_sorted, -t, t), label_sorted, k=5)
    return np.clip(spline(np.clip(preds, -t, t)), 0.01, 0.99)


def brier_nested(preds, targets, seasons):
    labels = (targets > 0).astype(int)
    probs = calibrate_nested_isotonic(preds, targets, seasons)
    return brier_score_loss(labels, probs)


def brier_spline(preds, targets, seasons):
    labels = (targets > 0).astype(int)
    probs = calibrate_spline(preds, labels)
    return brier_score_loss(labels, probs)


# ══════════════════════════════════════════════════════════════
# FEATURE SETS
# ══════════════════════════════════════════════════════════════

CORE_FEATURES = [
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

INTERACTION_FEATURES = [
    "seed_x_quality_1", "seed_x_quality_2",
    "elo_x_seed_diff",
    "quality_x_winpct_1", "quality_x_winpct_2",
]

POSSESSION_FEATURES = [
    "T1_poss", "T2_poss", "diff_poss",
    "T1_off_eff", "T2_off_eff", "diff_off_eff",
    "T1_def_eff", "T2_def_eff", "diff_def_eff",
    "T1_net_eff", "T2_net_eff", "diff_net_eff",
]

VARIANCE_FEATURES = [
    "T1_pdiff_std", "T2_pdiff_std", "diff_pdiff_std",
    "T1_close_pct", "T2_close_pct", "diff_close_pct",
]

RECENCY_FEATURES = [
    "T1_rec_pdiff", "T2_rec_pdiff", "diff_rec_pdiff",
]

SOS_FEATURES = [
    "T1_sos", "T2_sos", "sos_diff",
]


def add_interactions(td):
    td["seed_x_quality_1"] = td["T1_seed"] * td["T1_quality"]
    td["seed_x_quality_2"] = td["T2_seed"] * td["T2_quality"]
    td["elo_x_seed_diff"] = td["elo_diff"] * td["Seed_diff"]
    td["quality_x_winpct_1"] = td["T1_quality"] * td["T1_win_pct"]
    td["quality_x_winpct_2"] = td["T2_quality"] * td["T2_win_pct"]
    return td


# ══════════════════════════════════════════════════════════════
# EXPERIMENTS
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("BATCH 10: New features + K=150 Elo combos", flush=True)
    print("=" * 60, flush=True)

    t0 = time.time()
    regular_results, tourney_results, seeds = load_data()
    tourney_data, regular_data = build_features_v3(regular_results, tourney_results, seeds, k_factor=150)
    tourney_data = add_interactions(tourney_data)
    print(f"Features built in {time.time()-t0:.1f}s", flush=True)

    existing = get_existing()
    best_nested = BEST_NESTED

    # === EXP 91: K=150 Elo + interactions (reproduce exp86 but with full v3 features) ===
    name = "exp91_k150_interact"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 91: K=150 Elo + interactions (v3 features)\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            feats = CORE_FEATURES + INTERACTION_FEATURES
            preds, targets, seasons = run_loso_raw(tourney_data, feats, BEST_PARAM, BEST_ROUNDS)
            brier_n = brier_nested(preds, targets, seasons)
            brier_s = brier_spline(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier_n, status, f"K=150+interact n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | {len(feats)}f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 92: Add possession-based efficiency features ===
    name = "exp92_possession"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 92: Possession-based efficiency features\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            feats = CORE_FEATURES + INTERACTION_FEATURES + POSSESSION_FEATURES
            preds, targets, seasons = run_loso_raw(tourney_data, feats, BEST_PARAM, BEST_ROUNDS)
            brier_n = brier_nested(preds, targets, seasons)
            brier_s = brier_spline(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier_n, status, f"possession eff n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | {len(feats)}f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 93: Variance / consistency features ===
    name = "exp93_variance"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 93: Variance / consistency features\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            feats = CORE_FEATURES + INTERACTION_FEATURES + VARIANCE_FEATURES
            preds, targets, seasons = run_loso_raw(tourney_data, feats, BEST_PARAM, BEST_ROUNDS)
            brier_n = brier_nested(preds, targets, seasons)
            brier_s = brier_spline(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier_n, status, f"variance feats n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | {len(feats)}f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 94: Recency-weighted features ===
    name = "exp94_recency"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 94: Recency-weighted season stats\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            feats = CORE_FEATURES + INTERACTION_FEATURES + RECENCY_FEATURES
            preds, targets, seasons = run_loso_raw(tourney_data, feats, BEST_PARAM, BEST_ROUNDS)
            brier_n = brier_nested(preds, targets, seasons)
            brier_s = brier_spline(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier_n, status, f"recency feats n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | {len(feats)}f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 95: All new features combined ===
    name = "exp95_all_new_v3"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 95: All new features (possession+variance+recency+SoS)\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            feats = CORE_FEATURES + INTERACTION_FEATURES + POSSESSION_FEATURES + VARIANCE_FEATURES + RECENCY_FEATURES + SOS_FEATURES
            preds, targets, seasons = run_loso_raw(tourney_data, feats, BEST_PARAM, BEST_ROUNDS)
            brier_n = brier_nested(preds, targets, seasons)
            brier_s = brier_spline(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier_n, status, f"all new v3 n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | {len(feats)}f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 96: Multi-seed (3) with K=150 + interactions ===
    name = "exp96_multiseed_k150"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 96: Multi-seed (3) with K=150 Elo\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            feats = CORE_FEATURES + INTERACTION_FEATURES
            preds, targets, seasons = run_loso_raw_multiseed(tourney_data, feats, BEST_PARAM, BEST_ROUNDS, n_seeds=3)
            brier_n = brier_nested(preds, targets, seasons)
            brier_s = brier_spline(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier_n, status, f"3-seed K=150 n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | {len(feats)}f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 97: XGB + Ridge regression blend ===
    name = "exp97_xgb_ridge"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 97: XGB + Ridge regression blend\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            feats = CORE_FEATURES + INTERACTION_FEATURES
            # Get XGB predictions
            xgb_preds, targets, seasons = run_loso_raw(tourney_data, feats, BEST_PARAM, BEST_ROUNDS)

            # Get Ridge predictions via LOSO
            valid_seasons = sorted(set(seasons))
            td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
            td[feats] = td[feats].fillna(0)
            ridge_preds = np.zeros_like(xgb_preds)
            idx = 0
            for oof_season in valid_seasons:
                train_mask = td["Season"] != oof_season
                val_mask = td["Season"] == oof_season
                x_train = td.loc[train_mask, feats].values
                y_train = td.loc[train_mask, "PointDiff"].values
                x_val = td.loc[val_mask, feats].values
                ridge = Ridge(alpha=1.0)
                ridge.fit(x_train, y_train)
                p = ridge.predict(x_val)
                n = val_mask.sum()
                ridge_preds[idx:idx+n] = p
                idx += n

            # Sweep blend weights
            best_w, best_b = 1.0, 1.0
            for w in np.arange(0.5, 1.01, 0.05):
                blended = w * xgb_preds + (1 - w) * ridge_preds
                b = brier_nested(blended, targets, seasons)
                if b < best_b:
                    best_b = b
                    best_w = w

            el = time.time() - exp_t
            print(f"  Best w={best_w:.2f}, Nested: {best_b:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if best_b < best_nested else "no_improvement"
            if best_b < best_nested:
                best_nested = best_b
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, best_b, status, f"XGB+Ridge w={best_w:.2f} n={best_b:.6f} | {el:.0f}s")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 98: Only diff features (net efficiency diffs) ===
    name = "exp98_net_eff_diff"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 98: Net efficiency diff features only\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            feats = CORE_FEATURES + INTERACTION_FEATURES + ["diff_net_eff", "diff_off_eff", "diff_def_eff"]
            preds, targets, seasons = run_loso_raw(tourney_data, feats, BEST_PARAM, BEST_ROUNDS)
            brier_n = brier_nested(preds, targets, seasons)
            brier_s = brier_spline(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier_n, status, f"net eff diff n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | {len(feats)}f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 99: Hyperparam random sweep (10 random combos) ===
    name = "exp99_hyperparam_sweep"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 99: Hyperparameter random sweep\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            feats = CORE_FEATURES + INTERACTION_FEATURES
            rng = np.random.RandomState(42)
            best_hp_brier = 1.0
            best_hp_cfg = None
            for trial in range(12):
                eta = rng.choice([0.003, 0.005, 0.007, 0.01])
                max_depth = rng.choice([3, 4, 5, 6])
                subsample = rng.choice([0.5, 0.6, 0.7, 0.8])
                colsample = rng.choice([0.6, 0.7, 0.8, 0.9])
                min_child = rng.choice([2, 4, 6, 8])
                npt = rng.choice([1, 2])
                n_rounds = int(1200 * 0.005 / eta)  # Scale rounds inversely w/ eta
                n_rounds = min(n_rounds, 2000)

                trial_param = {
                    "objective": "reg:squarederror",
                    "booster": "gbtree", "eta": eta,
                    "subsample": subsample, "colsample_bynode": colsample,
                    "num_parallel_tree": npt, "min_child_weight": min_child,
                    "max_depth": max_depth, "tree_method": "hist",
                    "grow_policy": "lossguide", "max_bin": 38,
                    "seed": 42, "verbosity": 0,
                }
                print(f"  Trial {trial+1}: eta={eta} d={max_depth} ss={subsample} cs={colsample} mcw={min_child} npt={npt} r={n_rounds}...", end="", flush=True)
                p, t, s = run_loso_raw(tourney_data, feats, trial_param, n_rounds)
                bn = brier_nested(p, t, s)
                print(f" {bn:.6f}", flush=True)
                if bn < best_hp_brier:
                    best_hp_brier = bn
                    best_hp_cfg = f"eta={eta} d={max_depth} ss={subsample} cs={colsample} mcw={min_child} npt={npt} r={n_rounds}"

            el = time.time() - exp_t
            print(f"  Best: {best_hp_cfg} -> {best_hp_brier:.6f} | {el:.1f}s", flush=True)
            status = "improved" if best_hp_brier < best_nested else "no_improvement"
            if best_hp_brier < best_nested:
                best_nested = best_hp_brier
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, best_hp_brier, status, f"hp sweep best={best_hp_cfg} n={best_hp_brier:.6f} | {el:.0f}s")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    # === EXP 100: SoS + recency diffs only (minimal addition) ===
    name = "exp100_sos_recency"
    if name not in existing:
        print(f"\n{'='*60}\nEXP 100: SoS + recency diff features\n{'='*60}", flush=True)
        exp_t = time.time()
        try:
            feats = CORE_FEATURES + INTERACTION_FEATURES + SOS_FEATURES + RECENCY_FEATURES
            preds, targets, seasons = run_loso_raw(tourney_data, feats, BEST_PARAM, BEST_ROUNDS)
            brier_n = brier_nested(preds, targets, seasons)
            brier_s = brier_spline(preds, targets, seasons)
            el = time.time() - exp_t
            print(f"  Nested: {brier_n:.6f} | Spline: {brier_s:.6f} | Time: {el:.1f}s", flush=True)
            status = "improved" if brier_n < best_nested else "no_improvement"
            if brier_n < best_nested:
                best_nested = brier_n
                print("  *** NEW BEST NESTED ***", flush=True)
            log_experiment(name, brier_n, status, f"SoS+recency n={brier_n:.6f} s={brier_s:.6f} | {el:.0f}s | {len(feats)}f")
        except Exception as e:
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", str(e))

    print(f"\n{'='*60}", flush=True)
    print(f"BATCH 10 COMPLETE.", flush=True)
    print(f"Best nested: {best_nested:.6f}", flush=True)
    print(f"Total: {time.time()-t0:.1f}s", flush=True)
    print(f"{'='*60}", flush=True)
