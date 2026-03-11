"""
pipeline.py — Shared feature engineering, evaluation, and logging for auto_mm.

This is the single source of truth for:
  - Data loading and preparation
  - Feature engineering (seeds, box scores, Elo, GLM quality, Massey, etc.)
  - LOSO cross-validation with multiple calibration strategies
  - Experiment logging to experiments.tsv

Import from here in any experiment script:
    from pipeline import (
        load_data, prepare_data, build_features,
        run_loso_eval, log_experiment, get_best_brier,
        BASELINE_FEATURES, BASELINE_PARAM, BASELINE_ROUNDS,
    )
"""
import os
import sys
import datetime
import time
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

# ══════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
LOG_FILE = os.path.join(SCRIPT_DIR, "experiments.tsv")

# ══════════════════════════════════════════════════════════════
# BASELINE CONSTANTS (2025 winning solution)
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

# Best known param set (isotonic + low eta)
BEST_PARAM = {**BASELINE_PARAM, "eta": 0.005}
BEST_ROUNDS = 1200


# ══════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════

def load_data(season_cutoff=2003):
    """Load all M+W data and filter to seasons >= cutoff.
    
    Returns:
        regular_results, tourney_results, seeds (all pd.DataFrame)
    """
    M_regular = pd.read_csv(f"{DATA_DIR}/MRegularSeasonDetailedResults.csv")
    M_tourney = pd.read_csv(f"{DATA_DIR}/MNCAATourneyDetailedResults.csv")
    M_seeds = pd.read_csv(f"{DATA_DIR}/MNCAATourneySeeds.csv")
    W_regular = pd.read_csv(f"{DATA_DIR}/WRegularSeasonDetailedResults.csv")
    W_tourney = pd.read_csv(f"{DATA_DIR}/WNCAATourneyDetailedResults.csv")
    W_seeds = pd.read_csv(f"{DATA_DIR}/WNCAATourneySeeds.csv")

    regular = pd.concat([M_regular, W_regular])
    tourney = pd.concat([M_tourney, W_tourney])
    seeds = pd.concat([M_seeds, W_seeds])

    regular = regular.loc[regular["Season"] >= season_cutoff]
    tourney = tourney.loc[tourney["Season"] >= season_cutoff]
    seeds = seeds.loc[seeds["Season"] >= season_cutoff]
    return regular, tourney, seeds


# ══════════════════════════════════════════════════════════════
# DATA PREPARATION
# ══════════════════════════════════════════════════════════════

def prepare_data(df):
    """Double dataset with swapped team positions. OT-adjust all stats.
    
    Returns DataFrame with T1_/T2_ columns, PointDiff, win, men_women.
    """
    df = df[["Season", "DayNum", "LTeamID", "LScore", "WTeamID", "WScore", "NumOT",
             "LFGM", "LFGA", "LFGM3", "LFGA3", "LFTM", "LFTA", "LOR", "LDR", "LAst", "LTO", "LStl", "LBlk", "LPF",
             "WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA", "WOR", "WDR", "WAst", "WTO", "WStl", "WBlk", "WPF"]].copy()

    # Overtime adjustment: normalize to 40-minute equivalent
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


# ══════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════

def add_seed_features(tourney_data, seeds):
    """Add T1_seed, T2_seed, Seed_diff."""
    seeds = seeds.copy()
    seeds["seed"] = seeds["Seed"].apply(lambda x: int(x[1:3]))
    seeds_T1 = seeds[["Season", "TeamID", "seed"]].rename(columns={"TeamID": "T1_TeamID", "seed": "T1_seed"})
    seeds_T2 = seeds[["Season", "TeamID", "seed"]].rename(columns={"TeamID": "T2_TeamID", "seed": "T2_seed"})

    tourney_data = tourney_data[["Season", "T1_TeamID", "T2_TeamID", "PointDiff", "win", "men_women"]].copy()
    tourney_data = pd.merge(tourney_data, seeds_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, seeds_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["Seed_diff"] = tourney_data["T2_seed"] - tourney_data["T1_seed"]
    return tourney_data, seeds_T1, seeds_T2


def add_season_avg_features(tourney_data, regular_data):
    """Add season-average box score features (T1_avg_*, T2_avg_*)."""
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
    return tourney_data, ss_T1, ss_T2


def add_elo_features(tourney_data, regular_data, seeds, k_factor=100, elo_width=400, base_elo=1000):
    """Add Elo rating features. Tune k_factor for different experiments."""
    elos = []
    for season in sorted(set(seeds["Season"])):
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
    return tourney_data, elos_T1, elos_T2


def add_glm_quality(tourney_data, regular_data, seeds):
    """Add GLM team quality features using fast sparse least squares."""
    rd = regular_data.copy()
    rd["ST1"] = rd["Season"].astype(str) + "/" + rd["T1_TeamID"].astype(str)
    rd["ST2"] = rd["Season"].astype(str) + "/" + rd["T2_TeamID"].astype(str)

    seeds_st1 = seeds[["Season", "TeamID"]].copy()
    seeds_st1["ST"] = seeds_st1["Season"].astype(str) + "/" + seeds_st1["TeamID"].astype(str)
    st = set(seeds_st1["ST"])
    st = st | set(rd.loc[(rd["T1_Score"] > rd["T2_Score"]) & (rd["ST2"].isin(st)), "ST1"])

    dt = rd.loc[rd["ST1"].isin(st) | rd["ST2"].isin(st)].copy()
    dt["T1_TeamID_str"] = dt["T1_TeamID"].astype(str)
    dt["T2_TeamID_str"] = dt["T2_TeamID"].astype(str)
    dt.loc[~dt["ST1"].isin(st), "T1_TeamID_str"] = "0000"
    dt.loc[~dt["ST2"].isin(st), "T2_TeamID_str"] = "0000"

    glm_quality = []
    all_seasons = sorted(set(seeds["Season"]))
    for s in all_seasons:
        for mw, min_season in [(0, 2010), (1, 2003)]:
            if s < min_season:
                continue
            subset = dt.loc[(dt["Season"] == s) & (dt["men_women"] == mw)].reset_index(drop=True)
            if len(subset) < 10:
                continue
            try:
                teams = sorted(set(subset["T1_TeamID_str"]) | set(subset["T2_TeamID_str"]))
                team_to_idx = {t: i for i, t in enumerate(teams)}
                n_teams = len(teams)
                n_games = len(subset)
                rows = np.arange(n_games)
                t1_idx = subset["T1_TeamID_str"].map(team_to_idx).values
                t2_idx = subset["T2_TeamID_str"].map(team_to_idx).values
                y = subset["PointDiff"].values.astype(np.float64)
                data = np.concatenate([np.ones(n_games), -np.ones(n_games)])
                row_idx = np.concatenate([rows, rows])
                col_idx = np.concatenate([t1_idx, t2_idx])
                X = sparse.csr_matrix((data, (row_idx, col_idx)), shape=(n_games, n_teams))
                quality_vals = lsqr(X, y)[0]
                quality = pd.DataFrame({"TeamID": teams, "quality": quality_vals, "Season": s})
                quality = quality[quality["TeamID"] != "0000"].copy()
                quality["TeamID"] = quality["TeamID"].astype(int)
                glm_quality.append(quality)
            except Exception as e:
                print(f"  GLM failed for season {s}, mw={mw}: {e}", flush=True)

    glm_quality = pd.concat(glm_quality).reset_index(drop=True)
    gq_T1 = glm_quality.copy()
    gq_T2 = glm_quality.copy()
    gq_T1.columns = ["T1_TeamID", "T1_quality", "Season"]
    gq_T2.columns = ["T2_TeamID", "T2_quality", "Season"]
    tourney_data = pd.merge(tourney_data, gq_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, gq_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["diff_quality"] = tourney_data["T1_quality"] - tourney_data["T2_quality"]
    return tourney_data, gq_T1, gq_T2


def add_win_pct(tourney_data, regular_data):
    """Add win percentage and game count features."""
    win_pct = regular_data.groupby(["Season", "T1_TeamID"])["win"].agg(["mean", "count"]).reset_index()
    win_pct.columns = ["Season", "T1_TeamID", "win_pct", "n_games"]
    wp_T1 = win_pct.copy()
    wp_T1.columns = ["Season", "T1_TeamID", "T1_win_pct", "T1_n_games"]
    wp_T2 = win_pct.copy()
    wp_T2.columns = ["Season", "T2_TeamID", "T2_win_pct", "T2_n_games"]
    tourney_data = pd.merge(tourney_data, wp_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, wp_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["diff_win_pct"] = tourney_data["T1_win_pct"] - tourney_data["T2_win_pct"]
    return tourney_data


def add_strength_of_schedule(tourney_data, regular_data, elos_T1):
    """Add strength of schedule based on opponents' Elo."""
    rd_with_elo = regular_data.copy()
    opp_elo = elos_T1.rename(columns={"T1_TeamID": "T2_TeamID", "T1_elo": "opp_elo"})
    rd_with_elo = pd.merge(rd_with_elo, opp_elo, on=["Season", "T2_TeamID"], how="left")
    sos = rd_with_elo.groupby(["Season", "T1_TeamID"])["opp_elo"].mean().reset_index()
    sos_T1 = sos.copy()
    sos_T1.columns = ["Season", "T1_TeamID", "T1_sos"]
    sos_T2 = sos.copy()
    sos_T2.columns = ["Season", "T2_TeamID", "T2_sos"]
    tourney_data = pd.merge(tourney_data, sos_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, sos_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["diff_sos"] = tourney_data["T1_sos"] - tourney_data["T2_sos"]
    return tourney_data


def add_massey_features(tourney_data):
    """Add aggregate Massey ordinal ranking features (men only — no women's Massey data)."""
    massey_path = f"{DATA_DIR}/MMasseyOrdinals.csv"
    if not os.path.exists(massey_path):
        return tourney_data

    mo = pd.read_csv(massey_path)
    # Use final pre-tourney rankings (DayNum 128-133)
    final = mo[(mo["RankingDayNum"] >= 128) & (mo["RankingDayNum"] <= 133)]
    if len(final) == 0:
        return tourney_data

    # Aggregate rank across all systems
    agg_rank = final.groupby(["Season", "TeamID"])["OrdinalRank"].mean().reset_index()
    agg_rank.columns = ["Season", "TeamID", "massey_rank"]

    mr_T1 = agg_rank.copy()
    mr_T1.columns = ["Season", "T1_TeamID", "T1_massey_rank"]
    mr_T2 = agg_rank.copy()
    mr_T2.columns = ["Season", "T2_TeamID", "T2_massey_rank"]
    tourney_data = pd.merge(tourney_data, mr_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, mr_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["diff_massey_rank"] = tourney_data["T1_massey_rank"] - tourney_data["T2_massey_rank"]
    return tourney_data


def add_interaction_features(tourney_data):
    """Add interaction features between seed, elo, and quality."""
    if all(c in tourney_data.columns for c in ["Seed_diff", "elo_diff", "diff_quality"]):
        tourney_data["seed_x_elo"] = tourney_data["Seed_diff"] * tourney_data["elo_diff"]
        tourney_data["seed_x_quality"] = tourney_data["Seed_diff"] * tourney_data["diff_quality"]
        tourney_data["elo_x_quality"] = tourney_data["elo_diff"] * tourney_data["diff_quality"]
    return tourney_data


def add_external_features(tourney_data, verbose=True):
    """Auto-merge any previously fetched external data from data/external/.
    
    Looks for known CSV files in data/external/ and merges matching features.
    Only adds features that aren't already present in tourney_data.
    This is a no-op if no external data has been fetched yet.
    """
    ext_dir = os.path.join(DATA_DIR, "external")
    if not os.path.isdir(ext_dir):
        return tourney_data

    # Known external source → feature column mappings
    source_features = {
        "barttorvik_ratings.csv": ["barthag", "adj_o", "adj_d", "adj_tempo", "wab"],
        "sports_reference.csv": ["sr_pace", "sr_ortg", "sr_drtg", "sr_srs", "sr_sos"],
        "warrennolan.csv": ["wn_rpi", "wn_rpi_rank", "wn_sos_rank"],
        "net_rankings.csv": ["net_rank"],
    }

    for filename, feat_cols in source_features.items():
        csv_path = os.path.join(ext_dir, filename)
        if not os.path.exists(csv_path):
            continue

        # Skip if features already present
        sample_col = f"T1_{feat_cols[0]}"
        if sample_col in tourney_data.columns:
            continue

        try:
            ext_df = pd.read_csv(csv_path)
            if "TeamID" not in ext_df.columns or "Season" not in ext_df.columns:
                continue

            ext_df["TeamID"] = ext_df["TeamID"].astype(int)
            avail = [c for c in feat_cols if c in ext_df.columns]
            if not avail:
                continue

            for prefix in ["T1", "T2"]:
                merge_df = ext_df[["Season", "TeamID"] + avail].copy()
                rename_map = {"TeamID": f"{prefix}_TeamID"}
                for col in avail:
                    rename_map[col] = f"{prefix}_{col}"
                merge_df = merge_df.rename(columns=rename_map)
                # Drop duplicates to avoid merge blowup
                merge_df = merge_df.drop_duplicates(subset=["Season", f"{prefix}_TeamID"])
                tourney_data = pd.merge(
                    tourney_data, merge_df,
                    on=["Season", f"{prefix}_TeamID"], how="left"
                )

            for col in avail:
                t1_col, t2_col = f"T1_{col}", f"T2_{col}"
                if t1_col in tourney_data.columns and t2_col in tourney_data.columns:
                    tourney_data[f"diff_{col}"] = tourney_data[t1_col] - tourney_data[t2_col]

            if verbose:
                print(f"    Merged {filename}: {avail}", flush=True)
        except Exception as e:
            if verbose:
                print(f"    Could not merge {filename}: {e}", flush=True)

    return tourney_data


def build_features(regular_results, tourney_results, seeds, k_factor=100, verbose=True):
    """Build all features and return (tourney_data, regular_data).
    
    This is the main entry point for feature engineering.
    Returns tourney_data DataFrame with all features attached,
    and regular_data for custom feature engineering.
    """
    if verbose:
        print("  Preparing data...", flush=True)
    regular_data = prepare_data(regular_results)
    tourney_data = prepare_data(tourney_results)

    if verbose:
        print("  Adding seed features...", flush=True)
    tourney_data, seeds_T1, seeds_T2 = add_seed_features(tourney_data, seeds)

    if verbose:
        print("  Adding season average features...", flush=True)
    tourney_data, ss_T1, ss_T2 = add_season_avg_features(tourney_data, regular_data)

    if verbose:
        print("  Adding win percentage...", flush=True)
    tourney_data = add_win_pct(tourney_data, regular_data)

    if verbose:
        print(f"  Adding Elo features (K={k_factor})...", flush=True)
    tourney_data, elos_T1, elos_T2 = add_elo_features(
        tourney_data, regular_data, seeds, k_factor=k_factor
    )

    if verbose:
        print("  Adding GLM quality features...", flush=True)
    tourney_data, glm_T1, glm_T2 = add_glm_quality(tourney_data, regular_data, seeds)

    if verbose:
        print("  Adding strength of schedule...", flush=True)
    tourney_data = add_strength_of_schedule(tourney_data, regular_data, elos_T1)

    if verbose:
        print("  Adding Massey features...", flush=True)
    tourney_data = add_massey_features(tourney_data)

    if verbose:
        print("  Adding interaction features...", flush=True)
    tourney_data = add_interaction_features(tourney_data)

    # External data (if previously fetched)
    if verbose:
        print("  Checking for external data...", flush=True)
    tourney_data = add_external_features(tourney_data, verbose=verbose)

    return tourney_data, regular_data


# ══════════════════════════════════════════════════════════════
# LOSO EVALUATION
# ══════════════════════════════════════════════════════════════

def run_loso_eval(tourney_data, features, param=None, num_rounds=None,
                  calibration="spline", return_oof=False):
    """Run Leave-One-Season-Out evaluation.
    
    Args:
        tourney_data: DataFrame with features and PointDiff/win columns
        features: list of feature column names
        param: XGBoost params dict (defaults to BASELINE_PARAM)
        num_rounds: XGBoost num_boost_round (defaults to BASELINE_ROUNDS)
        calibration: "spline", "isotonic", or "sigmoid"
        return_oof: if True, also return raw OOF predictions
        
    Returns:
        (brier, season_briers, models, calibration_model)
        If return_oof=True: (brier, season_briers, models, cal_model, oof_preds, oof_labels, oof_seasons)
    """
    if param is None:
        param = BASELINE_PARAM
    if num_rounds is None:
        num_rounds = BASELINE_ROUNDS

    # Remove seasons with insufficient data
    valid_seasons = sorted(
        tourney_data.dropna(subset=features)
        .groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique()
    )
    td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
    td[features] = td[features].fillna(0)

    models = {}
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
        models[oof_season] = xgb.train(params=param, dtrain=dtrain, num_boost_round=num_rounds)
        preds = models[oof_season].predict(dval)

        oof_preds += list(preds)
        oof_targets += list(y_val)
        oof_seasons += [oof_season] * len(y_val)

    oof_preds = np.array(oof_preds)
    oof_targets = np.array(oof_targets)
    oof_seasons = np.array(oof_seasons)
    oof_labels = (oof_targets > 0).astype(int)

    # Calibration
    cal_model = None
    if calibration == "spline":
        t = 25
        dat = sorted(zip(oof_preds, oof_labels), key=lambda x: x[0])
        pred_sorted, label_sorted = zip(*dat)
        cal_model = UnivariateSpline(np.clip(pred_sorted, -t, t), label_sorted, k=5)
        probs = np.clip(cal_model(np.clip(oof_preds, -t, t)), 0.01, 0.99)
    elif calibration == "isotonic":
        cal_model = IsotonicRegression(out_of_bounds="clip")
        cal_model.fit(oof_preds, oof_labels)
        probs = np.clip(cal_model.predict(oof_preds), 0.01, 0.99)
    elif calibration == "sigmoid":
        sigma = 0.15
        probs = 1.0 / (1.0 + np.exp(-oof_preds * sigma))
        probs = np.clip(probs, 0.01, 0.99)
        cal_model = sigma
    else:
        raise ValueError(f"Unknown calibration: {calibration}")

    overall_brier = brier_score_loss(oof_labels, probs)

    season_briers = {}
    for s in valid_seasons:
        mask = oof_seasons == s
        if mask.sum() > 0:
            season_briers[s] = brier_score_loss(oof_labels[mask], probs[mask])

    if return_oof:
        return overall_brier, season_briers, models, cal_model, oof_preds, oof_labels, oof_seasons
    return overall_brier, season_briers, models, cal_model


# ══════════════════════════════════════════════════════════════
# EXPERIMENT LOGGING
# ══════════════════════════════════════════════════════════════

def log_experiment(name, brier, status, notes=""):
    """Append experiment result to experiments.tsv."""
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header_needed = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a") as f:
        if header_needed:
            f.write("timestamp\texperiment\tbrier\tstatus\tnotes\n")
        f.write(f"{ts}\t{name}\t{brier:.6f}\t{status}\t{notes}\n")


def get_best_brier():
    """Read experiments.tsv and return (best_brier, best_experiment_name)."""
    if not os.path.exists(LOG_FILE):
        return None, None
    df = pd.read_csv(LOG_FILE, sep="\t")
    if len(df) == 0:
        return None, None
    # Handle both 'brier' and 'brier_score' columns
    brier_col = "brier" if "brier" in df.columns else "brier_score"
    df[brier_col] = pd.to_numeric(df[brier_col], errors="coerce")
    valid = df[(df[brier_col] > 0) & (df[brier_col] < 1.0)]
    if len(valid) == 0:
        return None, None
    best_idx = valid[brier_col].idxmin()
    return float(valid.loc[best_idx, brier_col]), str(valid.loc[best_idx, "experiment"])


def get_experiment_history():
    """Read experiments.tsv and return as DataFrame."""
    if not os.path.exists(LOG_FILE):
        return pd.DataFrame()
    return pd.read_csv(LOG_FILE, sep="\t")


def get_existing_experiments():
    """Return set of experiment names already in the log."""
    if not os.path.exists(LOG_FILE):
        return set()
    df = pd.read_csv(LOG_FILE, sep="\t")
    return set(df["experiment"].values)


# ══════════════════════════════════════════════════════════════
# MAIN — run baseline when executed directly
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    t0 = time.time()

    print("Loading data...", flush=True)
    regular_results, tourney_results, seeds = load_data()

    print("Building features...", flush=True)
    tourney_data, regular_data = build_features(regular_results, tourney_results, seeds)

    print(f"\nRunning LOSO evaluation with {len(BASELINE_FEATURES)} features...", flush=True)
    brier, season_briers, models, spline = run_loso_eval(
        tourney_data, BASELINE_FEATURES, BASELINE_PARAM, BASELINE_ROUNDS
    )

    elapsed = time.time() - t0
    print(f"\n{'='*50}", flush=True)
    print(f"BASELINE Brier Score: {brier:.6f}", flush=True)
    print(f"Elapsed: {elapsed:.1f}s", flush=True)
    print(f"{'='*50}", flush=True)

    print("\nPer-season Brier scores:", flush=True)
    for s, bs in sorted(season_briers.items()):
        print(f"  {s}: {bs:.5f}", flush=True)

    log_experiment("baseline", brier, "success", f"winning_solution_reproduction | {elapsed:.0f}s")
    print("\nBaseline logged. Ready for experiment loop.", flush=True)
