#!/usr/bin/env python3
"""
run.py — Single entry point for the auto_mm experiment framework.

Usage:
    python run.py --status                          # Show current best & recent experiments
    python run.py --baseline                        # Run the baseline (2025 winning solution)
    python run.py --name EXP_NAME --desc "notes"    # Run an experiment with baseline features/params
    python run.py --name EXP_NAME --desc "notes" \\
        --extra-features "feat1,feat2"              # Add features on top of baseline
    python run.py --name EXP_NAME --desc "notes" \\
        --calibration isotonic                      # Use isotonic instead of spline
    python run.py --name EXP_NAME --desc "notes" \\
        --eta 0.005 --rounds 1200                   # Override hyperparams
"""
import argparse
import os
import sys
import time
import traceback

# Ensure imports work from any working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
os.chdir(SCRIPT_DIR)

from pipeline import (
    load_data,
    build_features,
    run_loso_eval,
    log_experiment,
    get_best_brier,
    get_experiment_history,
    get_existing_experiments,
    BASELINE_FEATURES,
    BASELINE_PARAM,
    BASELINE_ROUNDS,
    BEST_PARAM,
    BEST_ROUNDS,
)


def show_status():
    """Print current project status: best score, recent experiments, what's been tried."""
    print("=" * 60)
    print("AUTO_MM STATUS")
    print("=" * 60)

    best_brier, best_exp = get_best_brier()
    if best_brier is not None:
        print(f"\n  Best Brier:  {best_brier:.6f}  ({best_exp})")
    else:
        print("\n  No experiments run yet.")

    history = get_experiment_history()
    if len(history) > 0:
        print(f"  Total experiments: {len(history)}")

        # Count by status
        status_counts = history["status"].value_counts()
        for status, count in status_counts.items():
            print(f"    {status}: {count}")

        # Last 10 experiments
        print(f"\n  Last 10 experiments:")
        tail = history.tail(10)
        for _, row in tail.iterrows():
            brier_val = row.get("brier", row.get("brier_score", "?"))
            brier_str = f"{brier_val:.6f}" if isinstance(brier_val, (int, float)) else str(brier_val)
            print(f"    {row['experiment']:30s}  {brier_str:>10s}  {row['status']}")
    
    # Show available features
    print(f"\n  Baseline features: {len(BASELINE_FEATURES)}")
    print(f"  Baseline params: eta={BASELINE_PARAM['eta']}, depth={BASELINE_PARAM['max_depth']}, rounds={BASELINE_ROUNDS}")
    print(f"  Best params: eta={BEST_PARAM['eta']}, rounds={BEST_ROUNDS}")
    print("=" * 60)


def run_experiment(args):
    """Run a single experiment."""
    t0 = time.time()

    # Check if already run
    existing = get_existing_experiments()
    if args.name in existing and not args.force:
        print(f"Experiment '{args.name}' already exists. Use --force to re-run.")
        return

    best_brier, _ = get_best_brier()
    if best_brier is None:
        best_brier = 1.0

    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {args.name}")
    print(f"  Description: {args.desc}")
    print(f"{'='*60}")

    # Load data and build features
    print("\nLoading data...", flush=True)
    regular, tourney, seeds = load_data()

    print("Building features...", flush=True)
    k_factor = args.k_factor if args.k_factor else 100
    tourney_data, regular_data = build_features(regular, tourney, seeds, k_factor=k_factor)

    # Determine feature set
    features = list(BASELINE_FEATURES)
    if args.extra_features:
        extras = [f.strip() for f in args.extra_features.split(",")]
        # Validate features exist
        missing = [f for f in extras if f not in tourney_data.columns]
        if missing:
            print(f"WARNING: Missing features: {missing}")
            extras = [f for f in extras if f not in missing]
        features = features + extras
    if args.features:
        features = [f.strip() for f in args.features.split(",")]

    # Determine params
    param = dict(BASELINE_PARAM)
    if args.eta:
        param["eta"] = args.eta
    if args.depth:
        param["max_depth"] = args.depth
    if args.gpu:
        param["device"] = "cuda"
    num_rounds = args.rounds if args.rounds else BASELINE_ROUNDS
    calibration = args.calibration if args.calibration else "spline"

    # Validate features
    missing = [f for f in features if f not in tourney_data.columns]
    if missing:
        print(f"ERROR: Features not found in data: {missing}")
        log_experiment(args.name, 1.0, "crash", f"missing features: {missing}")
        return

    print(f"\n  Features: {len(features)}")
    print(f"  Params: eta={param.get('eta')}, depth={param.get('max_depth')}, rounds={num_rounds}")
    print(f"  Calibration: {calibration}")
    print(f"  Current best: {best_brier:.6f}")
    print(flush=True)

    try:
        brier, season_briers, models, cal_model = run_loso_eval(
            tourney_data, features, param, num_rounds, calibration=calibration
        )
        elapsed = time.time() - t0

        improved = brier < best_brier
        status = "improved" if improved else "no_improvement"

        print(f"\n  Brier: {brier:.6f}")
        if improved:
            print(f"  *** NEW BEST *** (improved by {best_brier - brier:.6f})")
        else:
            print(f"  No improvement (best remains {best_brier:.6f})")

        # Per-season summary
        worst = max(season_briers.items(), key=lambda x: x[1])
        best_s = min(season_briers.items(), key=lambda x: x[1])
        print(f"  Worst season: {worst[0]} ({worst[1]:.5f})")
        print(f"  Best season: {best_s[0]} ({best_s[1]:.5f})")
        print(f"  Elapsed: {elapsed:.1f}s")

        log_experiment(
            args.name, brier, status,
            f"{args.desc} | {elapsed:.0f}s | {len(features)}f"
        )

        if improved:
            print(f"\n  To commit: git add -A && git commit -m \"exp: {args.name} brier={brier:.6f}\"")

    except Exception as e:
        elapsed = time.time() - t0
        print(f"\n  CRASHED: {e}")
        traceback.print_exc()
        log_experiment(args.name, 1.0, "crash", f"{args.desc} | {elapsed:.0f}s | {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Auto March Madness — Experiment Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --status
  python run.py --baseline
  python run.py --name exp_test --desc "test new features" --extra-features "diff_win_pct,diff_sos"
  python run.py --name exp_isotonic --desc "isotonic cal" --calibration isotonic --eta 0.005 --rounds 1200
        """,
    )

    # Mode
    parser.add_argument("--status", action="store_true", help="Show current project status")
    parser.add_argument("--baseline", action="store_true", help="Run the baseline experiment")

    # Experiment identity
    parser.add_argument("--name", type=str, help="Experiment name (e.g., exp_my_idea)")
    parser.add_argument("--desc", type=str, default="", help="Description of what you're testing")

    # Features
    parser.add_argument("--features", type=str, help="Comma-separated feature list (overrides baseline)")
    parser.add_argument("--extra-features", type=str, help="Comma-separated features to add to baseline")

    # Hyperparams
    parser.add_argument("--eta", type=float, help="Learning rate")
    parser.add_argument("--depth", type=int, help="Max tree depth")
    parser.add_argument("--rounds", type=int, help="Number of boosting rounds")
    parser.add_argument("--calibration", type=str, choices=["spline", "isotonic", "sigmoid"],
                        help="Calibration method")
    parser.add_argument("--k-factor", type=float, help="Elo K-factor")
    parser.add_argument("--gpu", action="store_true", help="Use CUDA GPU")

    # Control
    parser.add_argument("--force", action="store_true", help="Force re-run even if experiment exists")

    args = parser.parse_args()

    if args.status:
        show_status()
    elif args.baseline:
        args.name = "baseline"
        args.desc = "winning_solution_reproduction"
        run_experiment(args)
    elif args.name:
        run_experiment(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
