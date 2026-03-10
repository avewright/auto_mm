"""
Autonomous experiment runner for March Machine Learning Mania 2026.
Runs experiments in a loop, logs results, commits improvements.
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

# ══════════════════════════════════════════════════════════════
# DATA LOADING & FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════

def load_data():
    M_regular = pd.read_csv(f"{DATA_DIR}/MRegularSeasonDetailedResults.csv")
    M_tourney = pd.read_csv(f"{DATA_DIR}/MNCAATourneyDetailedResults.csv")
    M_seeds = pd.read_csv(f"{DATA_DIR}/MNCAATourneySeeds.csv")
    W_regular = pd.read_csv(f"{DATA_DIR}/WRegularSeasonDetailedResults.csv")
    W_tourney = pd.read_csv(f"{DATA_DIR}/WNCAATourneyDetailedResults.csv")
    W_seeds = pd.read_csv(f"{DATA_DIR}/WNCAATourneySeeds.csv")
    
    regular = pd.concat([M_regular, W_regular])
    tourney = pd.concat([M_tourney, W_tourney])
    seeds = pd.concat([M_seeds, W_seeds])
    
    cutoff = 2003
    regular = regular.loc[regular["Season"] >= cutoff]
    tourney = tourney.loc[tourney["Season"] >= cutoff]
    seeds = seeds.loc[seeds["Season"] >= cutoff]
    return regular, tourney, seeds


def prepare_data(df):
    df = df[["Season", "DayNum", "LTeamID", "LScore", "WTeamID", "WScore", "NumOT",
            "LFGM", "LFGA", "LFGM3", "LFGA3", "LFTM", "LFTA", "LOR", "LDR", "LAst", "LTO", "LStl", "LBlk", "LPF",
            "WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA", "WOR", "WDR", "WAst", "WTO", "WStl", "WBlk", "WPF"]].copy()
    adjot = (40 + 5 * df["NumOT"]) / 40
    adjcols = ["LScore", "WScore",
               "LFGM", "LFGA", "LFGM3", "LFGA3", "LFTM", "LFTA", "LOR", "LDR", "LAst", "LTO", "LStl", "LBlk", "LPF",
               "WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA", "WOR", "WDR", "WAst", "WTO", "WStl", "WBlk", "WPF"]
    for col in adjcols:
        df[col] = df[col] / adjot
    dfswap = df.copy()
    df.columns = [x.replace("W", "T1_").replace("L", "T2_") for x in list(df.columns)]
    dfswap.columns = [x.replace("L", "T1_").replace("W", "T2_") for x in list(dfswap.columns)]
    output = pd.concat([df, dfswap]).reset_index(drop=True)
    output["PointDiff"] = output["T1_Score"] - output["T2_Score"]
    output["win"] = (output["PointDiff"] > 0) * 1
    output["men_women"] = (output["T1_TeamID"].apply(lambda t: str(t).startswith("1"))) * 1
    return output


def build_all_features(regular_results, tourney_results, seeds):
    """Build comprehensive feature set."""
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
    
    # Season averages (ALL box score stats)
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
    wp_T1 = win_pct.copy()
    wp_T1.columns = ["Season", "T1_TeamID", "T1_win_pct", "T1_n_games"]
    wp_T2 = win_pct.copy()
    wp_T2.columns = ["Season", "T2_TeamID", "T2_win_pct", "T2_n_games"]
    tourney_data = pd.merge(tourney_data, wp_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, wp_T2, on=["Season", "T2_TeamID"], how="left")
    
    # Late-season stats (last ~30% of games, DayNum > 90)
    late_data = regular_data[regular_data["DayNum"] > 90].copy()
    if len(late_data) > 0:
        late_ss = late_data.groupby(["Season", "T1_TeamID"])[["T1_Score", "T2_Score", "PointDiff", "win"]].agg("mean").reset_index()
        late_ss.columns = ["Season", "T1_TeamID", "late_Score", "late_opponent_Score", "late_PointDiff", "late_win_pct"]
        late_T1 = late_ss.copy()
        late_T1.columns = ["Season", "T1_TeamID", "T1_late_Score", "T1_late_opp_Score", "T1_late_PD", "T1_late_win_pct"]
        late_T2 = late_ss.copy()
        late_T2.columns = ["Season", "T2_TeamID", "T2_late_Score", "T2_late_opp_Score", "T2_late_PD", "T2_late_win_pct"]
        tourney_data = pd.merge(tourney_data, late_T1, on=["Season", "T1_TeamID"], how="left")
        tourney_data = pd.merge(tourney_data, late_T2, on=["Season", "T2_TeamID"], how="left")
    
    # Elo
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
            w_team, l_team = ss_r.loc[i, "T1_TeamID"], ss_r.loc[i, "T2_TeamID"]
            expected_win = 1.0 / (1 + 10 ** ((elo[l_team] - elo[w_team]) / elo_width))
            change = k_factor * (1 - expected_win)
            elo[w_team] += change
            elo[l_team] -= change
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
    
    # GLM quality (fast sparse solver)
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
    
    # Add computed diff features
    diff_pairs = [
        ("Score", "Score"), ("FGM", "FGM"), ("FGA", "FGA"), ("FGM3", "FGM3"),
        ("FGA3", "FGA3"), ("FTM", "FTM"), ("FTA", "FTA"), ("OR", "OR"),
        ("DR", "DR"), ("Ast", "Ast"), ("TO", "TO"), ("Stl", "Stl"),
        ("Blk", "Blk"), ("PF", "PF"),
    ]
    for stat, _ in diff_pairs:
        tourney_data[f"diff_avg_{stat}"] = tourney_data[f"T1_avg_{stat}"] - tourney_data[f"T2_avg_{stat}"]
        tourney_data[f"diff_avg_opp_{stat}"] = tourney_data[f"T1_avg_opponent_{stat}"] - tourney_data[f"T2_avg_opponent_{stat}"]
    
    tourney_data["diff_win_pct"] = tourney_data["T1_win_pct"] - tourney_data["T2_win_pct"]
    tourney_data["diff_PointDiff"] = tourney_data["T1_avg_PointDiff"] - tourney_data["T2_avg_PointDiff"]
    
    if "T1_late_PD" in tourney_data.columns:
        tourney_data["diff_late_PD"] = tourney_data["T1_late_PD"] - tourney_data["T2_late_PD"]
        tourney_data["diff_late_win_pct"] = tourney_data["T1_late_win_pct"] - tourney_data["T2_late_win_pct"]
    
    # Derived efficiency features
    tourney_data["T1_fg_pct"] = tourney_data["T1_avg_FGM"] / tourney_data["T1_avg_FGA"].clip(1)
    tourney_data["T2_fg_pct"] = tourney_data["T2_avg_FGM"] / tourney_data["T2_avg_FGA"].clip(1)
    tourney_data["T1_fg3_pct"] = tourney_data["T1_avg_FGM3"] / tourney_data["T1_avg_FGA3"].clip(1)
    tourney_data["T2_fg3_pct"] = tourney_data["T2_avg_FGM3"] / tourney_data["T2_avg_FGA3"].clip(1)
    tourney_data["T1_ft_pct"] = tourney_data["T1_avg_FTM"] / tourney_data["T1_avg_FTA"].clip(1)
    tourney_data["T2_ft_pct"] = tourney_data["T2_avg_FTM"] / tourney_data["T2_avg_FTA"].clip(1)
    tourney_data["diff_fg_pct"] = tourney_data["T1_fg_pct"] - tourney_data["T2_fg_pct"]
    tourney_data["diff_fg3_pct"] = tourney_data["T1_fg3_pct"] - tourney_data["T2_fg3_pct"]
    tourney_data["diff_ft_pct"] = tourney_data["T1_ft_pct"] - tourney_data["T2_ft_pct"]
    
    # Assist-to-turnover ratio
    tourney_data["T1_ast_to_ratio"] = tourney_data["T1_avg_Ast"] / tourney_data["T1_avg_TO"].clip(0.1)
    tourney_data["T2_ast_to_ratio"] = tourney_data["T2_avg_Ast"] / tourney_data["T2_avg_TO"].clip(0.1)
    tourney_data["diff_ast_to"] = tourney_data["T1_ast_to_ratio"] - tourney_data["T2_ast_to_ratio"]
    
    return tourney_data, regular_data


# ══════════════════════════════════════════════════════════════
# LOSO EVALUATION
# ══════════════════════════════════════════════════════════════

def run_loso(tourney_data, features, param, num_rounds, use_spline=True):
    """Run LOSO evaluation. Returns Brier score and per-season scores."""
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
    
    if use_spline:
        t = 25
        dat = sorted(zip(oof_preds, oof_labels), key=lambda x: x[0])
        pred_sorted, label_sorted = zip(*dat)
        spline = UnivariateSpline(np.clip(pred_sorted, -t, t), label_sorted, k=5)
        probs = np.clip(spline(np.clip(oof_preds, -t, t)), 0.01, 0.99)
    else:
        # Sigmoid calibration
        probs = 1.0 / (1.0 + np.exp(-oof_preds * 0.15))
        probs = np.clip(probs, 0.01, 0.99)
    
    overall_brier = brier_score_loss(oof_labels, probs)
    
    season_briers = {}
    for s in valid_seasons:
        mask = oof_seasons == s
        if mask.sum() > 0:
            season_briers[s] = brier_score_loss(oof_labels[mask], probs[mask])
    
    return overall_brier, season_briers


def log_experiment(name, brier, status, notes=""):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header_needed = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a") as f:
        if header_needed:
            f.write("timestamp\texperiment\tbrier\tstatus\tnotes\n")
        f.write(f"{ts}\t{name}\t{brier:.6f}\t{status}\t{notes}\n")


# ══════════════════════════════════════════════════════════════
# EXPERIMENT DEFINITIONS
# ══════════════════════════════════════════════════════════════

BASELINE_FEATURES = [
    "men_women",
    "T1_seed", "T2_seed", "Seed_diff",
    "T1_avg_Score", "T1_avg_FGA", "T1_avg_OR", "T1_avg_DR", "T1_avg_Blk", "T1_avg_PF",
    "T1_avg_opponent_FGA", "T1_avg_opponent_Blk", "T1_avg_opponent_PF", "T1_avg_PointDiff",
    "T2_avg_Score", "T2_avg_FGA", "T2_avg_OR", "T2_avg_DR", "T2_avg_Blk", "T2_avg_PF",
    "T2_avg_opponent_FGA", "T2_avg_opponent_Blk", "T2_avg_opponent_PF", "T2_avg_PointDiff",
    "T1_elo", "T2_elo", "elo_diff",
    "T1_quality", "T2_quality",
]

BASELINE_PARAM = {
    "objective": "reg:squarederror",
    "booster": "gbtree",
    "eta": 0.0093,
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
BASELINE_ROUNDS = 704


def get_experiments():
    """Return list of (name, features, param, num_rounds, notes) experiments to try."""
    experiments = []
    
    # Exp 1: Add all box score diff features
    exp1_features = BASELINE_FEATURES + [
        "diff_avg_Score", "diff_avg_FGM", "diff_avg_FGA", "diff_avg_FGM3",
        "diff_avg_FGA3", "diff_avg_FTM", "diff_avg_FTA", "diff_avg_OR",
        "diff_avg_DR", "diff_avg_Ast", "diff_avg_TO", "diff_avg_Stl",
        "diff_avg_Blk", "diff_avg_PF",
    ]
    experiments.append(("exp01_diff_features", exp1_features, BASELINE_PARAM, BASELINE_ROUNDS,
                       "add diff box score features"))
    
    # Exp 2: Add all box score features (T1+T2+diff) including unused ones
    exp2_features = BASELINE_FEATURES + [
        "T1_avg_FGM", "T1_avg_FGM3", "T1_avg_FGA3", "T1_avg_FTM", "T1_avg_FTA",
        "T1_avg_Ast", "T1_avg_TO", "T1_avg_Stl",
        "T1_avg_opponent_Score", "T1_avg_opponent_FGM", "T1_avg_opponent_FGM3",
        "T1_avg_opponent_FGA3", "T1_avg_opponent_FTM", "T1_avg_opponent_FTA",
        "T1_avg_opponent_OR", "T1_avg_opponent_DR", "T1_avg_opponent_Ast",
        "T1_avg_opponent_TO", "T1_avg_opponent_Stl",
        "T2_avg_FGM", "T2_avg_FGM3", "T2_avg_FGA3", "T2_avg_FTM", "T2_avg_FTA",
        "T2_avg_Ast", "T2_avg_TO", "T2_avg_Stl",
        "T2_avg_opponent_Score", "T2_avg_opponent_FGM", "T2_avg_opponent_FGM3",
        "T2_avg_opponent_FGA3", "T2_avg_opponent_FTM", "T2_avg_opponent_FTA",
        "T2_avg_opponent_OR", "T2_avg_opponent_DR", "T2_avg_opponent_Ast",
        "T2_avg_opponent_TO", "T2_avg_opponent_Stl",
        "diff_avg_Score", "diff_avg_FGM", "diff_avg_FGA", "diff_avg_FGM3",
        "diff_avg_FGA3", "diff_avg_FTM", "diff_avg_FTA", "diff_avg_OR",
        "diff_avg_DR", "diff_avg_Ast", "diff_avg_TO", "diff_avg_Stl",
        "diff_avg_Blk", "diff_avg_PF",
        "diff_avg_opp_Score", "diff_avg_opp_FGM", "diff_avg_opp_FGA",
        "diff_avg_opp_FGM3", "diff_avg_opp_FGA3", "diff_avg_opp_FTM",
        "diff_avg_opp_FTA", "diff_avg_opp_OR", "diff_avg_opp_DR",
        "diff_avg_opp_Ast", "diff_avg_opp_TO", "diff_avg_opp_Stl",
        "diff_avg_opp_Blk", "diff_avg_opp_PF",
    ]
    experiments.append(("exp02_all_boxscore", exp2_features, BASELINE_PARAM, BASELINE_ROUNDS,
                       "all box score features + diffs"))
    
    # Exp 3: Add win pct + quality diff
    exp3_features = BASELINE_FEATURES + [
        "T1_win_pct", "T2_win_pct", "diff_win_pct",
        "diff_quality", "diff_PointDiff",
    ]
    experiments.append(("exp03_winpct_quality", exp3_features, BASELINE_PARAM, BASELINE_ROUNDS,
                       "add win% and quality diff"))
    
    # Exp 4: Late-season features
    exp4_features = BASELINE_FEATURES + [
        "T1_late_PD", "T2_late_PD", "diff_late_PD",
        "T1_late_win_pct", "T2_late_win_pct", "diff_late_win_pct",
    ]
    experiments.append(("exp04_late_season", exp4_features, BASELINE_PARAM, BASELINE_ROUNDS,
                       "add late-season performance"))
    
    # Exp 5: Efficiency features
    exp5_features = BASELINE_FEATURES + [
        "T1_fg_pct", "T2_fg_pct", "diff_fg_pct",
        "T1_fg3_pct", "T2_fg3_pct", "diff_fg3_pct",
        "T1_ft_pct", "T2_ft_pct", "diff_ft_pct",
        "T1_ast_to_ratio", "T2_ast_to_ratio", "diff_ast_to",
    ]
    experiments.append(("exp05_efficiency", exp5_features, BASELINE_PARAM, BASELINE_ROUNDS,
                       "add shooting/efficiency features"))
    
    # Exp 6: Kitchen sink (everything)
    exp6_features = list(set(
        exp2_features + exp3_features + exp4_features + exp5_features
    ))
    experiments.append(("exp06_kitchen_sink", exp6_features, BASELINE_PARAM, BASELINE_ROUNDS,
                       "all features combined"))
    
    # Exp 7: GPU-accelerated XGBoost with baseline features
    exp7_param = BASELINE_PARAM.copy()
    exp7_param["device"] = "cuda"
    experiments.append(("exp07_gpu_baseline", BASELINE_FEATURES, exp7_param, BASELINE_ROUNDS,
                       "GPU XGBoost baseline"))
    
    # Exp 8: Higher learning rate + more trees + kitchen sink
    exp8_param = BASELINE_PARAM.copy()
    exp8_param["eta"] = 0.02
    exp8_param["max_depth"] = 5
    exp8_param["device"] = "cuda"
    experiments.append(("exp08_deeper_faster", exp6_features, exp8_param, 500,
                       "deeper model, higher LR, all features"))
    
    # Exp 9: Regularized deeper model
    exp9_param = BASELINE_PARAM.copy()
    exp9_param["eta"] = 0.01
    exp9_param["max_depth"] = 5
    exp9_param["min_child_weight"] = 6
    exp9_param["reg_alpha"] = 0.5
    exp9_param["reg_lambda"] = 2.0
    exp9_param["device"] = "cuda"
    experiments.append(("exp09_regularized", exp6_features, exp9_param, 800,
                       "regularized deeper model with all features"))
    
    # Exp 10: Very conservative model (less overfitting)
    exp10_param = BASELINE_PARAM.copy()
    exp10_param["eta"] = 0.005
    exp10_param["subsample"] = 0.5
    exp10_param["colsample_bytree"] = 0.5
    exp10_param["max_depth"] = 3
    exp10_param["min_child_weight"] = 8
    exp10_param["reg_lambda"] = 3.0
    exp10_param["device"] = "cuda"
    experiments.append(("exp10_conservative", BASELINE_FEATURES, exp10_param, 1000,
                       "very conservative model to reduce overfitting"))

    return experiments


# ══════════════════════════════════════════════════════════════
# MAIN LOOP
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("MARCH MACHINE LEARNING MANIA 2026 - EXPERIMENT RUNNER", flush=True)
    print("=" * 60, flush=True)
    
    # Load and build features once
    t0 = time.time()
    print("\nLoading data and building features...", flush=True)
    regular_results, tourney_results, seeds = load_data()
    tourney_data, regular_data = build_all_features(regular_results, tourney_results, seeds)
    print(f"Feature building done in {time.time()-t0:.1f}s", flush=True)
    print(f"Tourney data shape: {tourney_data.shape}", flush=True)
    print(f"Available columns: {len(tourney_data.columns)}", flush=True)
    
    # Check which experiments have already been run
    existing = set()
    if os.path.exists(LOG_FILE):
        log_df = pd.read_csv(LOG_FILE, sep="\t")
        existing = set(log_df["experiment"].values)
    
    experiments = get_experiments()
    best_brier = 0.165209  # baseline
    
    for name, features, param, num_rounds, notes in experiments:
        if name in existing:
            print(f"\nSkipping {name} (already run)", flush=True)
            continue
        
        # Check all features exist
        missing = [f for f in features if f not in tourney_data.columns]
        if missing:
            print(f"\nSkipping {name}: missing features {missing}", flush=True)
            log_experiment(name, 1.0, "skip", f"missing features: {missing}")
            continue
        
        print(f"\n{'='*60}", flush=True)
        print(f"EXPERIMENT: {name}", flush=True)
        print(f"  Features: {len(features)}", flush=True)
        print(f"  Rounds: {num_rounds}", flush=True)
        print(f"  Notes: {notes}", flush=True)
        print(f"{'='*60}", flush=True)
        
        exp_t0 = time.time()
        try:
            brier, season_briers = run_loso(tourney_data, features, param, num_rounds)
            elapsed = time.time() - exp_t0
            
            improved = brier < best_brier
            status = "improved" if improved else "no_improvement"
            if improved:
                best_brier = brier
                print(f"  *** NEW BEST: {brier:.6f} (improved by {0.165209 - brier:.6f}) ***", flush=True)
            
            print(f"  Brier: {brier:.6f} | Best: {best_brier:.6f} | Time: {elapsed:.1f}s", flush=True)
            
            # Print per-season
            worst = max(season_briers.items(), key=lambda x: x[1])
            best_s = min(season_briers.items(), key=lambda x: x[1])
            print(f"  Worst season: {worst[0]} ({worst[1]:.5f})", flush=True)
            print(f"  Best season: {best_s[0]} ({best_s[1]:.5f})", flush=True)
            
            log_experiment(name, brier, status, f"{notes} | {elapsed:.0f}s | {len(features)}f")
            
            if elapsed > 600:
                print(f"  WARNING: experiment took {elapsed:.0f}s (>10min limit)", flush=True)
                
        except Exception as e:
            elapsed = time.time() - exp_t0
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", f"{notes} | {elapsed:.0f}s | {e}")
    
    print(f"\n{'='*60}", flush=True)
    print(f"ALL EXPERIMENTS COMPLETE. Best Brier: {best_brier:.6f}", flush=True)
    print(f"Total time: {time.time()-t0:.1f}s", flush=True)
    print(f"{'='*60}", flush=True)
