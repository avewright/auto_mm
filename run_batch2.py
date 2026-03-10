"""
Batch 2 experiments: Massey ordinals, improved Elo, SoS, and combinations.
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

warnings.filterwarnings("ignore")
np.random.seed(42)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
LOG_FILE = os.path.join(SCRIPT_DIR, "experiments.tsv")

# ── Reuse core functions from run_experiments.py ──
from run_experiments import load_data, prepare_data, run_loso, log_experiment, BASELINE_PARAM, BASELINE_ROUNDS


def build_features_v2(regular_results, tourney_results, seeds):
    """Build features including Massey ordinals, improved Elo, and SoS."""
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
    
    # Win percentage
    win_pct = regular_data.groupby(["Season", "T1_TeamID"])["win"].agg(["mean", "count"]).reset_index()
    win_pct.columns = ["Season", "T1_TeamID", "win_pct", "n_games"]
    wp_T1 = win_pct.copy(); wp_T1.columns = ["Season", "T1_TeamID", "T1_win_pct", "T1_n_games"]
    wp_T2 = win_pct.copy(); wp_T2.columns = ["Season", "T2_TeamID", "T2_win_pct", "T2_n_games"]
    tourney_data = pd.merge(tourney_data, wp_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, wp_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["diff_win_pct"] = tourney_data["T1_win_pct"] - tourney_data["T2_win_pct"]
    
    # ── Elo (standard) ──
    base_elo = 1000
    k_factor = 100
    elo_width = 400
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
    
    # ── Margin-based Elo ──
    margin_elos = []
    for season in sorted(set(seeds_proc["Season"])):
        ss_r = regular_data.loc[regular_data["Season"] == season]
        ss_r = ss_r.loc[ss_r["win"] == 1].reset_index(drop=True)
        teams = set(ss_r["T1_TeamID"]) | set(ss_r["T2_TeamID"])
        elo = dict(zip(teams, [base_elo] * len(teams)))
        for i in range(ss_r.shape[0]):
            w, l = ss_r.loc[i, "T1_TeamID"], ss_r.loc[i, "T2_TeamID"]
            margin = ss_r.loc[i, "T1_Score"] - ss_r.loc[i, "T2_Score"]
            # Margin multiplier (log, capped)
            margin_mult = np.log1p(min(abs(margin), 30)) / np.log1p(10)
            exp_win = 1.0 / (1 + 10 ** ((elo[l] - elo[w]) / elo_width))
            change = k_factor * margin_mult * (1 - exp_win)
            elo[w] += change
            elo[l] -= change
        elo_df = pd.DataFrame.from_dict(elo, orient="index").reset_index()
        elo_df = elo_df.rename({"index": "TeamID", 0: "margin_elo"}, axis=1)
        elo_df["Season"] = season
        margin_elos.append(elo_df)
    margin_elos = pd.concat(margin_elos)
    me_T1 = margin_elos.copy().rename({"TeamID": "T1_TeamID", "margin_elo": "T1_margin_elo"}, axis=1)
    me_T2 = margin_elos.copy().rename({"TeamID": "T2_TeamID", "margin_elo": "T2_margin_elo"}, axis=1)
    tourney_data = pd.merge(tourney_data, me_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, me_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["margin_elo_diff"] = tourney_data["T1_margin_elo"] - tourney_data["T2_margin_elo"]
    
    # ── Strength of Schedule (avg opponent elo) ──
    # For each team-season, compute average Elo of opponents
    rd_wins = regular_data[regular_data["win"] == 1].copy()
    # T1 is winner, T2 is loser in wins
    # To get all games from T1's perspective:
    rd_all = regular_data[["Season", "T1_TeamID", "T2_TeamID"]].copy()
    rd_all = pd.merge(rd_all, elos.rename(columns={"TeamID": "T2_TeamID", "elo": "opp_elo"}),
                      on=["Season", "T2_TeamID"], how="left")
    sos = rd_all.groupby(["Season", "T1_TeamID"])["opp_elo"].mean().reset_index()
    sos.columns = ["Season", "T1_TeamID", "T1_sos"]
    sos_T1 = sos.copy()
    sos_T2 = sos.copy()
    sos_T2.columns = ["Season", "T2_TeamID", "T2_sos"]
    tourney_data = pd.merge(tourney_data, sos_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, sos_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["sos_diff"] = tourney_data["T1_sos"] - tourney_data["T2_sos"]
    
    # ── GLM quality (fast sparse solver) ──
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
            if s < min_s:
                continue
            subset = dt.loc[(dt["Season"] == s) & (dt["men_women"] == mw)].reset_index(drop=True)
            if len(subset) < 10:
                continue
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
            except:
                pass
    glm_quality = pd.concat(glm_quality).reset_index(drop=True)
    gq_T1 = glm_quality.rename(columns={"TeamID": "T1_TeamID", "quality": "T1_quality"})
    gq_T2 = glm_quality.rename(columns={"TeamID": "T2_TeamID", "quality": "T2_quality"})
    tourney_data = pd.merge(tourney_data, gq_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, gq_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["diff_quality"] = tourney_data["T1_quality"] - tourney_data["T2_quality"]
    
    # ── Massey Ordinals (aggregate rankings) ──
    print("  Loading Massey ordinals...", flush=True)
    mo = pd.read_csv(f"{DATA_DIR}/MMasseyOrdinals.csv")
    
    # Use final pre-tournament rankings (DayNum 128-133) for each system
    # Only use systems available in majority of seasons
    system_coverage = mo.groupby("SystemName")["Season"].nunique()
    good_systems = system_coverage[system_coverage >= 18].index.tolist()
    # Remove AP (only ranks top 25)
    good_systems = [s for s in good_systems if s not in ['AP', 'USA']]
    print(f"  Using {len(good_systems)} ranking systems", flush=True)
    
    mo_final = mo[mo.SystemName.isin(good_systems)].copy()
    # For each season-system-team, get the latest ranking before DayNum 134
    mo_final = mo_final[mo_final.RankingDayNum <= 133].copy()
    mo_final = mo_final.sort_values("RankingDayNum").groupby(["Season", "SystemName", "TeamID"]).tail(1)
    
    # Compute aggregate rank stats per team-season
    team_ranks = mo_final.groupby(["Season", "TeamID"])["OrdinalRank"].agg(
        ["mean", "median", "min", "max", "std"]
    ).reset_index()
    team_ranks.columns = ["Season", "TeamID", "rank_mean", "rank_median", "rank_min", "rank_max", "rank_std"]
    team_ranks["rank_std"] = team_ranks["rank_std"].fillna(0)
    
    # T1 features
    tr_T1 = team_ranks.copy()
    tr_T1.columns = ["Season", "T1_TeamID", "T1_rank_mean", "T1_rank_median", "T1_rank_min", "T1_rank_max", "T1_rank_std"]
    tr_T2 = team_ranks.copy()
    tr_T2.columns = ["Season", "T2_TeamID", "T2_rank_mean", "T2_rank_median", "T2_rank_min", "T2_rank_max", "T2_rank_std"]
    tourney_data = pd.merge(tourney_data, tr_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, tr_T2, on=["Season", "T2_TeamID"], how="left")
    
    tourney_data["diff_rank_mean"] = tourney_data["T2_rank_mean"] - tourney_data["T1_rank_mean"]  # Positive = T1 better
    tourney_data["diff_rank_median"] = tourney_data["T2_rank_median"] - tourney_data["T1_rank_median"]
    
    # Also add specific systems as individual features (POM, SAG, MOR are classic)
    for sys_name in ["POM", "SAG", "MOR", "COL", "DOL", "WOL"]:
        sys_data = mo_final[mo_final.SystemName == sys_name][["Season", "TeamID", "OrdinalRank"]].copy()
        sys_data.columns = ["Season", "TeamID", f"{sys_name}_rank"]
        sys_T1 = sys_data.copy()
        sys_T1.columns = ["Season", "T1_TeamID", f"T1_{sys_name}_rank"]
        sys_T2 = sys_data.copy()
        sys_T2.columns = ["Season", "T2_TeamID", f"T2_{sys_name}_rank"]
        tourney_data = pd.merge(tourney_data, sys_T1, on=["Season", "T1_TeamID"], how="left")
        tourney_data = pd.merge(tourney_data, sys_T2, on=["Season", "T2_TeamID"], how="left")
        tourney_data[f"diff_{sys_name}_rank"] = tourney_data[f"T2_{sys_name}_rank"] - tourney_data[f"T1_{sys_name}_rank"]
    
    # ── Diff features for key stats ──
    tourney_data["diff_PointDiff"] = tourney_data["T1_avg_PointDiff"] - tourney_data["T2_avg_PointDiff"]
    
    return tourney_data, regular_data


# ══════════════════════════════════════════════════════════════
# EXPERIMENT DEFINITIONS
# ══════════════════════════════════════════════════════════════

# Best features from batch 1
BEST_FEATURES = [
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
]


def get_experiments():
    experiments = []
    
    # Exp 11: Add aggregate Massey rankings
    exp11 = BEST_FEATURES + [
        "T1_rank_mean", "T2_rank_mean", "diff_rank_mean",
        "T1_rank_median", "T2_rank_median", "diff_rank_median",
    ]
    experiments.append(("exp11_massey_agg", exp11, BASELINE_PARAM, BASELINE_ROUNDS,
                       "add aggregate Massey rankings"))
    
    # Exp 12: Add individual system rankings
    exp12 = BEST_FEATURES + [
        "T1_POM_rank", "T2_POM_rank", "diff_POM_rank",
        "T1_SAG_rank", "T2_SAG_rank", "diff_SAG_rank",
        "T1_MOR_rank", "T2_MOR_rank", "diff_MOR_rank",
    ]
    experiments.append(("exp12_massey_individual", exp12, BASELINE_PARAM, BASELINE_ROUNDS,
                       "add POM, SAG, MOR rankings"))
    
    # Exp 13: Massey aggregate + individual
    exp13 = BEST_FEATURES + [
        "T1_rank_mean", "T2_rank_mean", "diff_rank_mean",
        "T1_rank_median", "T2_rank_median", "diff_rank_median",
        "T1_POM_rank", "T2_POM_rank", "diff_POM_rank",
        "T1_SAG_rank", "T2_SAG_rank", "diff_SAG_rank",
    ]
    experiments.append(("exp13_massey_combo", exp13, BASELINE_PARAM, BASELINE_ROUNDS,
                       "aggregate + POM + SAG"))
    
    # Exp 14: Add margin-based Elo
    exp14 = BEST_FEATURES + [
        "T1_margin_elo", "T2_margin_elo", "margin_elo_diff",
    ]
    experiments.append(("exp14_margin_elo", exp14, BASELINE_PARAM, BASELINE_ROUNDS,
                       "add margin-based Elo"))
    
    # Exp 15: Add SoS
    exp15 = BEST_FEATURES + [
        "T1_sos", "T2_sos", "sos_diff",
    ]
    experiments.append(("exp15_sos", exp15, BASELINE_PARAM, BASELINE_ROUNDS,
                       "add strength of schedule"))
    
    # Exp 16: Massey + margin Elo + SoS (comprehensive)
    exp16 = BEST_FEATURES + [
        "T1_rank_mean", "T2_rank_mean", "diff_rank_mean",
        "T1_margin_elo", "T2_margin_elo", "margin_elo_diff",
        "T1_sos", "T2_sos", "sos_diff",
    ]
    experiments.append(("exp16_comprehensive", exp16, BASELINE_PARAM, BASELINE_ROUNDS,
                       "Massey + margin Elo + SoS"))
    
    # Exp 17: Full Massey + all extras
    exp17 = BEST_FEATURES + [
        "T1_rank_mean", "T2_rank_mean", "diff_rank_mean",
        "T1_rank_median", "T2_rank_median", "diff_rank_median",
        "T1_rank_min", "T2_rank_min",
        "T1_rank_std", "T2_rank_std",
        "T1_POM_rank", "T2_POM_rank", "diff_POM_rank",
        "T1_SAG_rank", "T2_SAG_rank", "diff_SAG_rank",
        "T1_margin_elo", "T2_margin_elo", "margin_elo_diff",
        "T1_sos", "T2_sos", "sos_diff",
    ]
    experiments.append(("exp17_all_new", exp17, BASELINE_PARAM, BASELINE_ROUNDS,
                       "all new features combined"))
    
    # Exp 18: Just Massey mean diff (minimal)
    exp18 = BEST_FEATURES + ["diff_rank_mean"]
    experiments.append(("exp18_massey_diff_only", exp18, BASELINE_PARAM, BASELINE_ROUNDS,
                       "just add aggregate rank diff"))
    
    # Exp 19: Massey + margin_elo_diff only (minimal combo)
    exp19 = BEST_FEATURES + ["diff_rank_mean", "margin_elo_diff"]
    experiments.append(("exp19_massey_margin_diff", exp19, BASELINE_PARAM, BASELINE_ROUNDS,
                       "rank diff + margin elo diff"))
    
    # Exp 20: Replace seed with rank (Massey as alternative to seeds)
    exp20 = [
        "men_women",
        "T1_rank_mean", "T2_rank_mean", "diff_rank_mean",
        "T1_avg_Score", "T1_avg_FGA", "T1_avg_OR", "T1_avg_DR", "T1_avg_Blk", "T1_avg_PF",
        "T1_avg_opponent_FGA", "T1_avg_opponent_Blk", "T1_avg_opponent_PF", "T1_avg_PointDiff",
        "T2_avg_Score", "T2_avg_FGA", "T2_avg_OR", "T2_avg_DR", "T2_avg_Blk", "T2_avg_PF",
        "T2_avg_opponent_FGA", "T2_avg_opponent_Blk", "T2_avg_opponent_PF", "T2_avg_PointDiff",
        "T1_elo", "T2_elo", "elo_diff",
        "T1_quality", "T2_quality",
        "T1_win_pct", "T2_win_pct", "diff_win_pct",
        "diff_quality", "diff_PointDiff",
    ]
    experiments.append(("exp20_rank_instead_seed", exp20, BASELINE_PARAM, BASELINE_ROUNDS,
                       "replace seeds with Massey ranks"))
    
    return experiments


if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("BATCH 2: Massey Ordinals + Elo + SoS", flush=True)
    print("=" * 60, flush=True)
    
    t0 = time.time()
    print("\nLoading data and building features...", flush=True)
    regular_results, tourney_results, seeds = load_data()
    tourney_data, regular_data = build_features_v2(regular_results, tourney_results, seeds)
    print(f"Feature building done in {time.time()-t0:.1f}s", flush=True)
    print(f"Tourney data shape: {tourney_data.shape}", flush=True)
    
    # NaN check for Massey features
    for c in tourney_data.columns:
        n = tourney_data[c].isna().sum()
        if n > 0 and "rank" in c.lower():
            print(f"  NaN: {c} = {n}/{len(tourney_data)}", flush=True)
    
    existing = set()
    if os.path.exists(LOG_FILE):
        log_df = pd.read_csv(LOG_FILE, sep="\t")
        existing = set(log_df["experiment"].values)
    
    experiments = get_experiments()
    best_brier = 0.164621  # from batch 1
    
    for name, features, param, num_rounds, notes in experiments:
        if name in existing:
            print(f"\nSkipping {name} (already run)", flush=True)
            continue
        
        missing = [f for f in features if f not in tourney_data.columns]
        if missing:
            print(f"\nSkipping {name}: missing features {missing}", flush=True)
            log_experiment(name, 1.0, "skip", f"missing: {missing}")
            continue
        
        print(f"\n{'='*60}", flush=True)
        print(f"EXPERIMENT: {name}", flush=True)
        print(f"  Features: {len(features)}, Notes: {notes}", flush=True)
        print(f"{'='*60}", flush=True)
        
        exp_t0 = time.time()
        try:
            brier, season_briers = run_loso(tourney_data, features, param, num_rounds)
            elapsed = time.time() - exp_t0
            
            improved = brier < best_brier
            status = "improved" if improved else "no_improvement"
            if improved:
                best_brier = brier
                print(f"  *** NEW BEST: {brier:.6f} ***", flush=True)
            
            print(f"  Brier: {brier:.6f} | Best: {best_brier:.6f} | Time: {elapsed:.1f}s", flush=True)
            worst = max(season_briers.items(), key=lambda x: x[1])
            best_s = min(season_briers.items(), key=lambda x: x[1])
            print(f"  Worst: {worst[0]} ({worst[1]:.5f}) | Best: {best_s[0]} ({best_s[1]:.5f})", flush=True)
            
            log_experiment(name, brier, status, f"{notes} | {elapsed:.0f}s | {len(features)}f")
            
        except Exception as e:
            elapsed = time.time() - exp_t0
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", f"{notes} | {elapsed:.0f}s | {e}")
    
    print(f"\n{'='*60}", flush=True)
    print(f"BATCH 2 COMPLETE. Best Brier: {best_brier:.6f}", flush=True)
    print(f"Total time: {time.time()-t0:.1f}s", flush=True)
    print(f"{'='*60}", flush=True)
