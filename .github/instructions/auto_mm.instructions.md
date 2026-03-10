---
description: Always use these instructions
# applyTo: 'Describe when these instructions should be loaded' # when provided, instructions will automatically be added to the request context when the pattern matches an attached file
---

# March Machine Learning Mania 2026
Youre starting with a notebook containing the winning solution . You have my kaggle and huggingface credentials in .env.

This project is to create a submission to the March Machine Learning Mania 2026. Read through the `rules/` folder to understand the competition format, evaluation (Brier score), and submission requirements (predict all possible matchups for M+W).

Keep in mind the data needed to produce a 2026 submission isn't fully available yet — there are still regular season games to be played and the bracket isn't announced yet. Deadline: **March 19, 2026 4PM UTC**.

## Data Quality & Integrity — MANDATORY

1. **No data leakage.** Never use future information to predict past outcomes:
   - Features for season S must be computed from data available *before* the tournament in season S.
   - Regular season + conference tourney game data: DayNum <= 132 (Selection Sunday).
   - Massey ordinals: DayNum <= 133 (final pre-tournament rankings published after Selection Sunday, before play-in games on DayNum 134).
   - Never use tournament results or post-season data as features for that same season's predictions.
   - When computing exponential recency or late-season features, ensure the cutoff day is strictly before Day 134 (tournament start).

2. **Proper train/test splits.** Always use Leave-One-Season-Out (LOSO) cross-validation:
   - Train on all seasons except the held-out season; test on the held-out season.
   - Never leak the held-out season's data into training, calibration, or hyperparameter tuning for that fold.
   - Calibration (isotonic regression, temperature scaling) must be fit on OOF predictions only — never on the test fold itself.
   - Blend weight optimization must use nested CV or a separate validation set to avoid inflating scores.

3. **Complete and thorough data.** Maintain data quality at every step:
   - Verify feature coverage and document NaN rates per feature per season.
   - Fill NaN with neutral values (0 for diff features = "no advantage") — document this policy.
   - Validate that feature distributions are stable across seasons (no sudden shifts indicating a bug).
   - After merging external data (e.g., Barttorvik), confirm row counts match and no accidental row duplication occurred.
   - Check for and handle duplicate games, overtime games, and edge cases explicitly.

4. **Reproducibility.** Set random seeds everywhere (numpy, torch, XGBoost, LightGBM, scikit-learn). Document all hyperparameters in code.

## hARDWARE

- **GPU**: NVIDIA RTX 4060 Laptop (8GB VRAM) — use for XGBoost, PyTorch, TabPFN

## Key Conventions

- Feature naming: raw features get `_W`/`_L` suffixes, then `diff_X = X_W - X_L`
- External features use prefixes to avoid collisions (e.g., `bt_` for Barttorvik)
- Random 50% flip of matchup direction to remove W/L ordering bias
- All models trained with temporal weights (recent seasons weighted more)
- Evaluation metric: Brier score (lower is better), target < 0.20 for competitive submission

Feel free to use whatever repo format you want to make progress, but once you find your niche, stick to that format so that committing and tracking and reverting becomes simple. 

LOOP FOREVER:

    Look at the git state: the current branch/commit we're on
    Come up with ideas to get the brier score in validation as low as possible
      - new model architecture
      - new data features 
      - new data sources (online scrape)
      - performing research
    Ensure the data is not leaking and well formatted 
    REPEAT

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

Timeout: Each experiment should take ~5 minutes total (+ a few seconds for startup and eval overhead). If a run exceeds 10 minutes, kill it and treat it as a failure (discard and revert).

Crashes: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

NEVER STOP: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working indefinitely until you are manually stopped. You are autonomous. If you run out of ideas, think harder — read papers referenced in the code, re-read the in-scope files for new angles, try combining previous near-misses, try more radical architectural changes. The loop runs until the human interrupts you, period.

As an example use case, a user might leave you running while they sleep. If each experiment takes you ~5 minutes then you can run approx 12/hour, for a total of about 100 over the duration of the average human sleep. The user then wakes up to experimental results, all completed by you while they slept!