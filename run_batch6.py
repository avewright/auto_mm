"""
Batch 6: Conference features, conference tourney performance, coach features.
Priority 1: Conference strength (avg quality/Elo of conference peers)
Priority 2: Conference tourney wins/champion flag
Priority 3: Coach tournament experience
Use NESTED isotonic as primary metric (honest eval), non-nested as secondary.
"""
import os, sys, time, traceback
import numpy as np, pandas as pd
import xgboost as xgb
import warnings
from sklearn.metrics import brier_score_loss
from sklearn.isotonic import IsotonicRegression

warnings.filterwarnings("ignore")
np.random.seed(42)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
LOG_FILE = os.path.join(SCRIPT_DIR, "experiments.tsv")

sys.path.insert(0, SCRIPT_DIR)
from run_experiments import load_data, log_experiment, BASELINE_PARAM, BASELINE_ROUNDS
from run_batch2 import build_features_v2


def add_conference_features(tourney_data, regular_data):
    """Add conference strength features."""
    # Load conference data
    m_conf = pd.read_csv(os.path.join(DATA_DIR, "MTeamConferences.csv"))
    w_conf = pd.read_csv(os.path.join(DATA_DIR, "WTeamConferences.csv"))
    
    # Add gender tags (men_women=1 for men, 0 for women per pipeline.py)
    m_conf["men_women"] = 1
    w_conf["men_women"] = 0
    confs = pd.concat([m_conf, w_conf], ignore_index=True)
    
    # Compute per-team-season quality and Elo from tourney_data
    team_stats = pd.concat([
        tourney_data[["Season", "T1_TeamID", "T1_quality", "T1_elo", "men_women"]].rename(
            columns={"T1_TeamID": "TeamID", "T1_quality": "quality", "T1_elo": "elo"}),
        tourney_data[["Season", "T2_TeamID", "T2_quality", "T2_elo", "men_women"]].rename(
            columns={"T2_TeamID": "TeamID", "T2_quality": "quality", "T2_elo": "elo"}),
    ]).drop_duplicates(subset=["Season", "TeamID", "men_women"])
    
    # Merge conference info
    team_stats = team_stats.merge(confs, on=["Season", "TeamID", "men_women"], how="left")
    
    # Compute conference avg quality/elo from tourney-eligible teams
    conf_avg = team_stats.groupby(["Season", "ConfAbbrev", "men_women"]).agg(
        conf_avg_quality=("quality", "mean"),
        conf_avg_elo=("elo", "mean"),
        conf_n_tourney_teams=("TeamID", "count"),
    ).reset_index()
    
    # Power conferences
    power_confs = ["acc", "big_ten", "big_twelve", "sec", "big_east", "pac_twelve", "aac"]
    
    # Merge back to team_stats
    team_stats = team_stats.merge(conf_avg, on=["Season", "ConfAbbrev", "men_women"], how="left")
    team_stats["power_conf"] = team_stats["ConfAbbrev"].isin(power_confs).astype(int)
    
    # Now merge into tourney_data
    cols_to_add = ["conf_avg_quality", "conf_avg_elo", "conf_n_tourney_teams", "power_conf"]
    
    for prefix, team_col in [("T1_", "T1_TeamID"), ("T2_", "T2_TeamID")]:
        merge_cols = team_stats[["Season", "TeamID", "men_women"] + cols_to_add].copy()
        merge_cols = merge_cols.rename(columns={
            "TeamID": team_col,
            **{c: prefix + c for c in cols_to_add}
        })
        tourney_data = tourney_data.merge(merge_cols, on=["Season", team_col, "men_women"], how="left")
    
    # Diff features
    tourney_data["diff_conf_quality"] = tourney_data["T1_conf_avg_quality"] - tourney_data["T2_conf_avg_quality"]
    tourney_data["diff_conf_elo"] = tourney_data["T1_conf_avg_elo"] - tourney_data["T2_conf_avg_elo"]
    tourney_data["diff_power_conf"] = tourney_data["T1_power_conf"] - tourney_data["T2_power_conf"]
    
    return tourney_data


def add_conf_tourney_features(tourney_data):
    """Add conference tournament performance features."""
    m_ct = pd.read_csv(os.path.join(DATA_DIR, "MConferenceTourneyGames.csv"))
    w_ct = pd.read_csv(os.path.join(DATA_DIR, "WConferenceTourneyGames.csv"))
    
    m_ct["men_women"] = 1
    w_ct["men_women"] = 0
    ct = pd.concat([m_ct, w_ct], ignore_index=True)
    
    # Count wins per team per season in conf tourney
    wins = ct.groupby(["Season", "WTeamID", "men_women"]).size().reset_index(name="conf_tourney_wins")
    wins = wins.rename(columns={"WTeamID": "TeamID"})
    
    # Count losses (played but lost)
    losses = ct.groupby(["Season", "LTeamID", "men_women"]).size().reset_index(name="conf_tourney_losses")
    losses = losses.rename(columns={"LTeamID": "TeamID"})
    
    # Merge wins and losses
    ct_stats = wins.merge(losses, on=["Season", "TeamID", "men_women"], how="outer").fillna(0)
    ct_stats["conf_tourney_games"] = ct_stats["conf_tourney_wins"] + ct_stats["conf_tourney_losses"]
    ct_stats["conf_tourney_win_pct"] = ct_stats["conf_tourney_wins"] / ct_stats["conf_tourney_games"]
    
    # Find conference tourney champions (teams that won but never lost in conf tourney)
    # Actually: last game is the championship, winner = champion
    champs = ct.sort_values("DayNum").groupby(["Season", "ConfAbbrev", "men_women"]).tail(1)
    champs["conf_tourney_champ"] = 1
    champ_map = champs[["Season", "WTeamID", "men_women", "conf_tourney_champ"]].rename(
        columns={"WTeamID": "TeamID"})
    ct_stats = ct_stats.merge(champ_map, on=["Season", "TeamID", "men_women"], how="left")
    ct_stats["conf_tourney_champ"] = ct_stats["conf_tourney_champ"].fillna(0)
    
    # Merge into tourney data
    cols = ["conf_tourney_wins", "conf_tourney_win_pct", "conf_tourney_champ"]
    
    for prefix, team_col in [("T1_", "T1_TeamID"), ("T2_", "T2_TeamID")]:
        merge_df = ct_stats[["Season", "TeamID", "men_women"] + cols].copy()
        merge_df = merge_df.rename(columns={
            "TeamID": team_col,
            **{c: prefix + c for c in cols}
        })
        tourney_data = tourney_data.merge(merge_df, on=["Season", team_col, "men_women"], how="left")
    
    # Fill NaN (teams not in conf tourney data?) with 0
    for prefix in ["T1_", "T2_"]:
        for c in cols:
            tourney_data[prefix + c] = tourney_data[prefix + c].fillna(0)
    
    tourney_data["diff_conf_tourney_wins"] = tourney_data["T1_conf_tourney_wins"] - tourney_data["T2_conf_tourney_wins"]
    
    return tourney_data


def add_coach_features(tourney_data):
    """Add coach features (men only)."""
    coaches = pd.read_csv(os.path.join(DATA_DIR, "MTeamCoaches.csv"))
    
    # Get the coach active on the last day of season for each team-season
    main_coach = coaches.sort_values("LastDayNum").groupby(["Season", "TeamID"]).tail(1)
    
    # Coach tenure at team (cumulative seasons)
    main_coach_sorted = main_coach.sort_values(["TeamID", "CoachName", "Season"])
    tenure = []
    prev_team = prev_coach = None
    count = 0
    for _, row in main_coach_sorted.iterrows():
        if row["TeamID"] == prev_team and row["CoachName"] == prev_coach:
            count += 1
        else:
            count = 1
        tenure.append(count)
        prev_team = row["TeamID"]
        prev_coach = row["CoachName"]
    
    main_coach_sorted["coach_tenure"] = tenure
    
    # Coach tournament experience (cumulative prior seasons in tourney)
    tourney_coaches = tourney_data[tourney_data["men_women"] == 0][["Season", "T1_TeamID"]].drop_duplicates()
    tourney_coaches = tourney_coaches.rename(columns={"T1_TeamID": "TeamID"})
    # Add T2 teams
    t2 = tourney_data[tourney_data["men_women"] == 0][["Season", "T2_TeamID"]].drop_duplicates()
    t2 = t2.rename(columns={"T2_TeamID": "TeamID"})
    tourney_coaches = pd.concat([tourney_coaches, t2]).drop_duplicates()
    
    # Merge coach names
    tourney_coaches = tourney_coaches.merge(
        main_coach_sorted[["Season", "TeamID", "CoachName"]], 
        on=["Season", "TeamID"], how="left")
    
    # Count prior tourney appearances per coach
    tourney_coaches = tourney_coaches.sort_values(["CoachName", "Season"])
    tourney_coaches["coach_tourney_exp"] = tourney_coaches.groupby("CoachName").cumcount()
    
    # Mid-season coaching change
    main_coach_sorted["coach_change"] = (main_coach_sorted["FirstDayNum"] > 0).astype(int)
    
    # Merge
    coach_feats = main_coach_sorted[["Season", "TeamID", "coach_tenure", "coach_change"]].merge(
        tourney_coaches[["Season", "TeamID", "coach_tourney_exp"]],
        on=["Season", "TeamID"], how="left"
    )
    coach_feats["coach_tourney_exp"] = coach_feats["coach_tourney_exp"].fillna(0)
    coach_feats["men_women"] = 1  # Only for men (men_women=1 for men)
    
    cols = ["coach_tenure", "coach_tourney_exp", "coach_change"]
    
    for prefix, team_col in [("T1_", "T1_TeamID"), ("T2_", "T2_TeamID")]:
        merge_df = coach_feats[["Season", "TeamID", "men_women"] + cols].copy()
        merge_df = merge_df.rename(columns={
            "TeamID": team_col,
            **{c: prefix + c for c in cols}
        })
        tourney_data = tourney_data.merge(merge_df, on=["Season", team_col, "men_women"], how="left")
    
    # Fill NaN (women's games or missing) with 0
    for prefix in ["T1_", "T2_"]:
        for c in cols:
            tourney_data[prefix + c] = tourney_data[prefix + c].fillna(0)
    
    tourney_data["diff_coach_tenure"] = tourney_data["T1_coach_tenure"] - tourney_data["T2_coach_tenure"]
    tourney_data["diff_coach_tourney_exp"] = tourney_data["T1_coach_tourney_exp"] - tourney_data["T2_coach_tourney_exp"]
    
    return tourney_data


def run_loso_nested_isotonic(tourney_data, features, param, num_rounds):
    """LOSO with nested isotonic (honest eval)."""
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


def run_loso_spline(tourney_data, features, param, num_rounds):
    """LOSO with spline calibration (original baseline method)."""
    from scipy.interpolate import UnivariateSpline
    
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
    
    # Spline calibration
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

# Best hyperparams
BEST_PARAM = {**BASELINE_PARAM, "eta": 0.005}
BEST_ROUNDS = 1200


if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("BATCH 6: Conference, coach, conf tourney features", flush=True)
    print("=" * 60, flush=True)
    
    t0 = time.time()
    regular_results, tourney_results, seeds = load_data()
    tourney_data, regular_data = build_features_v2(regular_results, tourney_results, seeds)
    
    # Add new features
    print("Adding conference features...", flush=True)
    tourney_data = add_conference_features(tourney_data, regular_data)
    print("Adding conf tourney features...", flush=True)
    tourney_data = add_conf_tourney_features(tourney_data)
    print("Adding coach features...", flush=True)
    tourney_data = add_coach_features(tourney_data)
    
    print(f"All features built in {time.time()-t0:.1f}s", flush=True)
    print(f"Shape: {tourney_data.shape}", flush=True)
    
    # Check new features
    new_feats = ["T1_conf_avg_quality", "T1_conf_avg_elo", "T1_power_conf",
                 "diff_conf_quality", "diff_conf_elo", "diff_power_conf",
                 "T1_conf_tourney_wins", "T1_conf_tourney_champ", "diff_conf_tourney_wins",
                 "T1_coach_tenure", "T1_coach_tourney_exp", "diff_coach_tenure", "diff_coach_tourney_exp"]
    for f in new_feats:
        if f in tourney_data.columns:
            nans = tourney_data[f].isna().sum()
            print(f"  {f}: mean={tourney_data[f].mean():.3f}, NaN={nans}", flush=True)
        else:
            print(f"  {f}: MISSING!", flush=True)
    
    existing = set()
    if os.path.exists(LOG_FILE):
        log_df = pd.read_csv(LOG_FILE, sep="\t")
        existing = set(log_df["experiment"].values)
    
    best_nested = 0.165138  # from exp46
    best_spline = 0.164531  # from exp26
    
    # Feature sets to test
    CONF_FEATS = BEST_V2 + ["diff_conf_quality", "diff_conf_elo", "diff_power_conf"]
    CONF_TOURNEY_FEATS = BEST_V2 + ["diff_conf_tourney_wins", "T1_conf_tourney_champ", "T2_conf_tourney_champ"]
    COACH_FEATS = BEST_V2 + ["diff_coach_tenure", "diff_coach_tourney_exp"]
    ALL_NEW = BEST_V2 + [
        "diff_conf_quality", "diff_power_conf",
        "diff_conf_tourney_wins",
        "diff_coach_tourney_exp",
    ]
    
    experiments = [
        # Exp 51: Conference quality diff (nested isotonic)
        ("exp51_conf_nested", "nested_isotonic", CONF_FEATS, BEST_PARAM, BEST_ROUNDS,
         "conference features, nested isotonic"),
        
        # Exp 52: Conference quality diff (spline)
        ("exp52_conf_spline", "spline", CONF_FEATS, BEST_PARAM, BEST_ROUNDS,
         "conference features, spline calibration"),
        
        # Exp 53: Conf tourney wins (nested isotonic)
        ("exp53_conf_tourney_nested", "nested_isotonic", CONF_TOURNEY_FEATS, BEST_PARAM, BEST_ROUNDS,
         "conf tourney features, nested isotonic"),
        
        # Exp 54: Coach features (nested isotonic)
        ("exp54_coach_nested", "nested_isotonic", COACH_FEATS, BEST_PARAM, BEST_ROUNDS,
         "coach features, nested isotonic"),
        
        # Exp 55: All new features (nested isotonic)
        ("exp55_all_new_nested", "nested_isotonic", ALL_NEW, BEST_PARAM, BEST_ROUNDS,
         "all new features, nested isotonic"),
        
        # Exp 56: All new features (spline)
        ("exp56_all_new_spline", "spline", ALL_NEW, BEST_PARAM, BEST_ROUNDS,
         "all new features, spline calibration"),
        
        # Exp 57: conference strength only (diff features)
        ("exp57_conf_minimal", "nested_isotonic",
         BEST_V2 + ["diff_conf_quality"],
         BEST_PARAM, BEST_ROUNDS,
         "diff_conf_quality only, nested isotonic"),
        
        # Exp 58: Baseline features spline with low eta (honest comparison)
        ("exp58_baseline_spline_low_eta", "spline", BEST_V2, BEST_PARAM, BEST_ROUNDS,
         "baseline features + spline + low eta"),
        
        # Exp 59: Baseline nested isotonic with original params (reproducibility check)
        ("exp59_baseline_nested_orig", "nested_isotonic", BEST_V2, BASELINE_PARAM, BASELINE_ROUNDS,
         "baseline features + nested iso + original params"),
        
        # Exp 60: Coach + conference (nested)
        ("exp60_coach_conf_nested", "nested_isotonic",
         BEST_V2 + ["diff_conf_quality", "diff_power_conf", "diff_coach_tourney_exp"],
         BEST_PARAM, BEST_ROUNDS,
         "coach + conference, nested isotonic"),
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
        print(f"Features: {len(features)}", flush=True)
        print(f"{'='*60}", flush=True)
        
        exp_t0 = time.time()
        try:
            if method == "nested_isotonic":
                brier, season_briers = run_loso_nested_isotonic(
                    tourney_data, features, param, num_rounds)
            elif method == "spline":
                brier, season_briers = run_loso_spline(
                    tourney_data, features, param, num_rounds)
            else:
                raise ValueError(f"Unknown: {method}")
            
            elapsed = time.time() - exp_t0
            
            reference = best_nested if method == "nested_isotonic" else best_spline
            improved = brier < reference
            if improved:
                if method == "nested_isotonic":
                    best_nested = brier
                else:
                    best_spline = brier
                print(f"  *** NEW BEST ({method}): {brier:.6f} ***", flush=True)
            
            print(f"  Brier: {brier:.6f} | Best nested: {best_nested:.6f} | Best spline: {best_spline:.6f}", flush=True)
            print(f"  Time: {elapsed:.1f}s", flush=True)
            worst = max(season_briers.items(), key=lambda x: x[1])
            best_s = min(season_briers.items(), key=lambda x: x[1])
            print(f"  Worst: {worst[0]} ({worst[1]:.5f}) | Best: {best_s[0]} ({best_s[1]:.5f})", flush=True)
            
            status = "improved" if improved else "no_improvement"
            log_experiment(name, brier, status,
                           f"{method} | {notes} | {elapsed:.0f}s | {len(features)}f")
            
        except Exception as e:
            elapsed = time.time() - exp_t0
            print(f"  CRASHED: {e}", flush=True)
            traceback.print_exc()
            log_experiment(name, 1.0, "crash", f"{notes} | {elapsed:.0f}s | {e}")
    
    print(f"\n{'='*60}", flush=True)
    print(f"BATCH 6 COMPLETE.", flush=True)
    print(f"Best nested: {best_nested:.6f} | Best spline: {best_spline:.6f}", flush=True)
    print(f"Total: {time.time()-t0:.1f}s", flush=True)
    print(f"{'='*60}", flush=True)
