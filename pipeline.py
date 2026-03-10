"""
Experiment framework for March Machine Learning Mania 2026.
Based on the 2025 winning solution.
Computes proper LOSO Brier score.
"""
import os
import sys
import numpy as np
import pandas as pd
import warnings
import time
import traceback
from scipy import sparse
from scipy.sparse.linalg import lsqr

warnings.filterwarnings("ignore")
np.random.seed(42)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
LOG_FILE = os.path.join(SCRIPT_DIR, "experiments.tsv")

def load_data():
    """Load and prepare all data."""
    M_regular_results = pd.read_csv(f"{DATA_DIR}/MRegularSeasonDetailedResults.csv")
    M_tourney_results = pd.read_csv(f"{DATA_DIR}/MNCAATourneyDetailedResults.csv")
    M_seeds = pd.read_csv(f"{DATA_DIR}/MNCAATourneySeeds.csv")
    
    W_regular_results = pd.read_csv(f"{DATA_DIR}/WRegularSeasonDetailedResults.csv")
    W_tourney_results = pd.read_csv(f"{DATA_DIR}/WNCAATourneyDetailedResults.csv")
    W_seeds = pd.read_csv(f"{DATA_DIR}/WNCAATourneySeeds.csv")
    
    regular_results = pd.concat([M_regular_results, W_regular_results])
    tourney_results = pd.concat([M_tourney_results, W_tourney_results])
    seeds = pd.concat([M_seeds, W_seeds])
    
    season_cutoff = 2003
    regular_results = regular_results.loc[regular_results["Season"] >= season_cutoff]
    tourney_results = tourney_results.loc[tourney_results["Season"] >= season_cutoff]
    seeds = seeds.loc[seeds["Season"] >= season_cutoff]
    
    return regular_results, tourney_results, seeds

def prepare_data(df):
    """Double the dataset with swapped team positions."""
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

def add_seed_features(tourney_data, seeds):
    """Add seed features."""
    seeds = seeds.copy()
    seeds["seed"] = seeds["Seed"].apply(lambda x: int(x[1:3]))
    
    seeds_T1 = seeds[["Season", "TeamID", "seed"]].copy()
    seeds_T2 = seeds[["Season", "TeamID", "seed"]].copy()
    seeds_T1.columns = ["Season", "T1_TeamID", "T1_seed"]
    seeds_T2.columns = ["Season", "T2_TeamID", "T2_seed"]
    
    tourney_data = tourney_data[["Season", "T1_TeamID", "T2_TeamID", "PointDiff", "win", "men_women"]].copy()
    tourney_data = pd.merge(tourney_data, seeds_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, seeds_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["Seed_diff"] = tourney_data["T2_seed"] - tourney_data["T1_seed"]
    
    return tourney_data, seeds_T1, seeds_T2

def add_season_avg_features(tourney_data, regular_data):
    """Add season average box score features."""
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

def add_elo_features(tourney_data, regular_data, seeds):
    """Add Elo rating features."""
    base_elo = 1000
    k_factor = 100
    elo_width = 400
    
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
    # Map non-tourney teams to a single "0000" team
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
                # Remove the "0000" placeholder and convert back to int
                quality = quality[quality["TeamID"] != "0000"].copy()
                quality["TeamID"] = quality["TeamID"].astype(int)
                glm_quality.append(quality)
            except Exception as e:
                print(f"  GLM failed for season {s}, mw={mw}: {e}", flush=True)
    
    glm_quality = pd.concat(glm_quality).reset_index(drop=True)
    glm_quality_T1 = glm_quality.copy()
    glm_quality_T2 = glm_quality.copy()
    glm_quality_T1.columns = ["T1_TeamID", "T1_quality", "Season"]
    glm_quality_T2.columns = ["T2_TeamID", "T2_quality", "Season"]
    tourney_data = pd.merge(tourney_data, glm_quality_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, glm_quality_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["diff_quality"] = tourney_data["T1_quality"] - tourney_data["T2_quality"]
    
    return tourney_data, glm_quality_T1, glm_quality_T2

def build_features(regular_results, tourney_results, seeds):
    """Build all features and return tourney_data + feature metadata."""
    print("  Preparing data...", flush=True)
    regular_data = prepare_data(regular_results)
    tourney_data = prepare_data(tourney_results)
    
    print("  Adding seed features...", flush=True)
    tourney_data, seeds_T1, seeds_T2 = add_seed_features(tourney_data, seeds)
    
    print("  Adding season average features...", flush=True)
    tourney_data, ss_T1, ss_T2 = add_season_avg_features(tourney_data, regular_data)
    
    print("  Adding Elo features...", flush=True)
    tourney_data, elos_T1, elos_T2 = add_elo_features(tourney_data, regular_data, seeds)
    
    print("  Adding GLM quality features...", flush=True)
    tourney_data, glm_T1, glm_T2 = add_glm_quality(tourney_data, regular_data, seeds)
    
    return tourney_data

def run_loso_eval(tourney_data, features, param, num_rounds):
    """Run Leave-One-Season-Out evaluation and return Brier score."""
    import xgboost as xgb
    from sklearn.metrics import brier_score_loss
    from scipy.interpolate import UnivariateSpline
    
    # Remove seasons with no tourney data (e.g., 2020 COVID, or future 2026)
    valid_seasons = sorted(tourney_data.dropna(subset=features).groupby("Season").filter(lambda x: len(x) > 2)["Season"].unique())
    td = tourney_data[tourney_data["Season"].isin(valid_seasons)].copy()
    
    # Fill NaN with 0 (neutral = no advantage)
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
    
    # Spline calibration on OOF predictions
    t = 25
    dat = sorted(zip(oof_preds, oof_labels), key=lambda x: x[0])
    pred_sorted, label_sorted = zip(*dat)
    spline_model = UnivariateSpline(np.clip(pred_sorted, -t, t), label_sorted, k=5)
    spline_fit = np.clip(spline_model(np.clip(oof_preds, -t, t)), 0.01, 0.99)
    
    overall_brier = brier_score_loss(oof_labels, spline_fit)
    
    # Per-season
    season_briers = {}
    for s in valid_seasons:
        mask = oof_seasons == s
        if mask.sum() > 0:
            season_briers[s] = brier_score_loss(oof_labels[mask], spline_fit[mask])
    
    return overall_brier, season_briers, models, spline_model

def log_experiment(name, brier, status, notes=""):
    """Append experiment result to TSV log."""
    import datetime
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header_needed = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a") as f:
        if header_needed:
            f.write("timestamp\texperiment\tbrier\tstatus\tnotes\n")
        f.write(f"{ts}\t{name}\t{brier:.6f}\t{status}\t{notes}\n")

# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    t0 = time.time()
    
    print("Loading data...", flush=True)
    regular_results, tourney_results, seeds = load_data()
    
    print("Building features...", flush=True)
    tourney_data = build_features(regular_results, tourney_results, seeds)
    
    # Baseline feature set (from winning solution)
    features = [
        "men_women",    
        "T1_seed", "T2_seed", "Seed_diff",
        "T1_avg_Score", "T1_avg_FGA", "T1_avg_OR", "T1_avg_DR", "T1_avg_Blk", "T1_avg_PF",
        "T1_avg_opponent_FGA", "T1_avg_opponent_Blk", "T1_avg_opponent_PF", "T1_avg_PointDiff",
        "T2_avg_Score", "T2_avg_FGA", "T2_avg_OR", "T2_avg_DR", "T2_avg_Blk", "T2_avg_PF",
        "T2_avg_opponent_FGA", "T2_avg_opponent_Blk", "T2_avg_opponent_PF", "T2_avg_PointDiff",
        "T1_elo", "T2_elo", "elo_diff",
        "T1_quality", "T2_quality",
    ]
    
    param = {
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
    num_rounds = 704
    
    print(f"\nRunning LOSO evaluation with {len(features)} features...", flush=True)
    brier, season_briers, models, spline = run_loso_eval(tourney_data, features, param, num_rounds)
    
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
