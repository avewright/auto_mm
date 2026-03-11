# Auto March Madness — Autonomous Research Agent

You are an autonomous ML research agent. Your goal is to **minimize the Brier score** for predicting NCAA March Madness tournament outcomes (Men's + Women's combined).

## Quick Start

```bash
# 1. Read the current state
python run.py --status          # see best score, recent experiments, what's been tried
# 2. Run an experiment
python run.py --name "my_exp" --description "what I'm trying"
# 3. If it improves, commit
git add -A && git commit -m "exp: <name> improved to <score>"
```

## Project Layout

```
PROMPT.md               ← YOU ARE HERE — the system prompt for the agent
run.py                  ← Single entry point for running experiments
pipeline.py             ← Shared feature engineering, LOSO eval, logging
fetch_data.py           ← External data fetching (scraping, APIs, caching)
baseline.py             ← Original 2025 winning solution (reference only)
experiments.tsv         ← Log of all experiments (append-only)
data/                   ← Kaggle competition data (CSV files)
data/external/          ← Fetched external data (auto-merged by pipeline)
rules/                  ← Competition rules (overview.md, rules.md, data.md)
.env                    ← Kaggle, HuggingFace, API key credentials
.github/instructions/   ← IDE-specific agent instructions
```

### Data Setup

Most data files ship with the repo. One large file (`MMasseyOrdinals.csv`, ~127MB) must be downloaded from Kaggle:

```bash
# Option 1: Download everything (recommended on fresh clone)
kaggle competitions download -c march-machine-learning-mania-2026 -p data/
unzip -o data/march-machine-learning-mania-2026.zip -d data/
rm data/march-machine-learning-mania-2026.zip

# Option 2: Just the missing file
kaggle competitions download -c march-machine-learning-mania-2026 -f MMasseyOrdinals.csv -p data/
```

If you don't have the Kaggle CLI, download manually from:
https://www.kaggle.com/competitions/march-machine-learning-mania-2026/data

The pipeline will still run without `MMasseyOrdinals.csv` — Massey features will simply be skipped.

### External Data (`fetch_data.py`)

The project includes a full external data fetching module that can scrape, cache, and
merge data from free college basketball sources. Fetched data lands in `data/external/`
and is **automatically merged** by `pipeline.build_features()` on subsequent runs.

```bash
# Fetch everything from all free sources
python fetch_data.py --source all

# Fetch a single source / single season
python fetch_data.py --source barttorvik --season 2025

# List cached data
python fetch_data.py --list-cache

# Resolve an external team name to Kaggle TeamID
python fetch_data.py --resolve "Duke"
```

**Using in experiments:**
```python
from fetch_data import (
    # Pre-built fetchers (return DataFrames with Season, TeamName, TeamID, features)
    fetch_barttorvik_ratings,     # T-Rank, AdjO, AdjD, tempo, luck, WAB
    fetch_barttorvik_game_logs,   # Per-game: eFG%, TOV%, ORB%, FTR, possessions
    fetch_sports_reference_stats, # Pace, ORtg, DRtg, SRS, SOS
    fetch_warrennolan_rpi,        # RPI, SOS rank
    fetch_net_rankings,           # NCAA NET rank (2019+)
    fetch_evanmiya_ratings,       # BPR, adjusted ratings
    fetch_espn_scoreboard,        # Scores, game metadata via ESPN JSON API
    fetch_espn_team_stats,        # Team season stats from ESPN
    fetch_ncaa_api_standings,     # Standings from ncaa.com (via henrygd/ncaa-api)
    fetch_odds_api,               # Vegas lines (needs ODDS_API_KEY in .env)
    
    # CBBpy wrappers (pip install cbbpy — ESPN play-by-play + boxscores)
    fetch_cbbpy_season,           # Full season of game data via CBBpy
    fetch_cbbpy_boxscores,        # Boxscores for a team/season
    
    # Low-level utilities
    scrape_table,                 # Generic HTML table scraper for new sources
    merge_external_feature,       # Merge any external df into tourney_data
    resolve_team_id,              # Map team name → Kaggle TeamID
    load_external,                # Load cached CSV (no network)
    cached_get,                   # HTTP GET with disk cache + rate limiting
)

# Example: add Barttorvik features to an experiment
bt = fetch_barttorvik_ratings(2025)
tourney_data = merge_external_feature(tourney_data, bt,
    feature_cols=["barthag", "adj_o", "adj_d", "adj_tempo"],
    source_name="barttorvik")
```

#### Source Catalog

Agents: use this table to decide which sources to pull for feature experiments.
Everything listed is free. All fetchers handle caching and TeamID resolution.

**Python Libraries (pip-installed, return DataFrames directly):**

| Source | Install | Features | Coverage | Notes |
|--------|---------|----------|----------|-------|
| **CBBpy** | `pip install cbbpy` | PBP, boxscores, schedules, game metadata | All D1 M+W | Wraps ESPN; no auth. `fetch_cbbpy_season()` / `fetch_cbbpy_boxscores()` |
| **kenpompy** | `pip install kenpompy` | Efficiency, tempo, four factors, FanMatch | M only, 1997+ | Requires KenPom subscription (~$20/yr) |

**Direct Data URLs (no scraping needed — preferred for bulk):**

| Source | URL Pattern | Features | Seasons |
|--------|-------------|----------|---------|
| **Barttorvik CSV** | `barttorvik.com/{YYYY}_team_results.csv` | Four factors, AdjO, AdjD, BARTHAG, tempo, opponent-adjusted stats | 2008+ |
| **Barttorvik JSON** | `barttorvik.com/{YYYY}_team_results.json` | Same as CSV | 2008+ |
| **Barttorvik game logs** | `barttorvik.com/getgames.php?year={YYYY}&team={NAME}` | Per-game eFG%, TOV%, ORB%, FTR, possessions | 2008+ |
| **NCAA API** | `github.com/henrygd/ncaa-api` | Standings, scores, stats by conference/division | Current | No key; HTTP GET returns JSON |

**Scrapable Sites (requests + pandas/BeautifulSoup):**

| Source | URL | Features | Rate Limit | Notes |
|--------|-----|----------|------------|-------|
| **Sports Reference** | `sports-reference.com/cbb` | Box scores, per-100 poss, ORtg, DRtg, eFG%, TOV%, ORB%, FT rate | Strict — add 3s delays | `pd.read_html()` works; historical back to 1949 |
| **ESPN JSON** | `site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/...` | Scores, PBP, rosters | Lenient | No key; clean JSON. CBBpy wraps these. |
| **Warren Nolan** | `warrennolan.com` | RPI, SOS, NET rankings | Moderate | Good for NET (2019+) |

**API Key Sources (add to .env):**

| Source | Env Var | Free Tier | Features |
|--------|---------|-----------|----------|
| **The Odds API** | `ODDS_API_KEY` | 500 req/month | Vegas lines, spreads, totals |

**KenPom vs Barttorvik:** Both compute adjusted efficiency via regression on margin, controlling
for opponent strength and location. Barttorvik is fully free and more granular at the player level.
KenPom has better historical continuity (1997+) and is the reference standard. For bulk historical
pulls, Barttorvik's direct CSV/JSON endpoints are more convenient than scraping KenPom.

#### Feature Ideas from External Data

Agents should consider these concrete features when building experiments:

| Feature Group | Source | Columns to Try | Why It Might Help |
|---------------|--------|----------------|-------------------|
| Adjusted efficiency | Barttorvik | `adj_o`, `adj_d`, `diff_adj_o`, `diff_adj_d` | Controls for opponent strength; better than raw box scores |
| Win probability | Barttorvik | `barthag`, `diff_barthag` | Pre-computed estimate of team strength |
| Tempo | Barttorvik | `adj_tempo`, `diff_adj_tempo` | Pace mismatches may predict upsets |
| Wins above bubble | Barttorvik | `wab`, `diff_wab` | Quality-wins metric; captures résumé strength |
| Four factors | Barttorvik/SR | `efg`, `tov_rate`, `orb_rate`, `ft_rate` (per team) | Granular efficiency decomposition |
| SRS | Sports Ref | `sr_srs`, `diff_sr_srs` | Simple Rating System: margin + SOS in one number |
| NET rank | Warren Nolan | `net_rank`, `diff_net_rank` | NCAA's own selection metric (2019+) |
| RPI | Warren Nolan | `wn_rpi`, `diff_wn_rpi` | Legacy selection metric; less predictive but adds signal |
| PBP-derived | CBBpy | Custom aggregations from play-by-play | Late-game clutch %, run frequency, etc. |
| Vegas spreads | Odds API | `spread`, `over_under` | Market-implied team strength; very predictive |

**How auto-merge works:** Once you've run `python fetch_data.py`, the CSVs in
`data/external/` are detected by `pipeline.build_features()` automatically. Features
appear as `T1_<feat>`, `T2_<feat>`, `diff_<feat>`. No code changes needed.

## The Task

This is the [March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026) Kaggle competition.

- **Metric**: Brier score (= MSE of predicted probabilities vs actual 0/1 outcomes). Lower is better.
- **Submission**: Predict P(lower_TeamID wins) for every possible matchup in 2026 (M+W).
- **Deadline**: March 19, 2026 4PM UTC.
- **Evaluation**: LOSO (Leave-One-Season-Out) cross-validation on historical tournament data.
- **Current best Brier**: Check `experiments.tsv` for the latest best score.

## Data Integrity Rules (MANDATORY)

1. **No data leakage.** Features for season S must come from data available *before* that season's tournament:
   - Regular season + conference tourney: DayNum ≤ 132
   - Massey ordinals: DayNum ≤ 133
   - Never use tournament results as features for that same season

2. **Proper LOSO splits.** Train on all seasons except held-out; test on held-out. Calibration must be fit on OOF predictions only.

3. **Fill NaN with 0** (neutral = no advantage). Document any other policy.

4. **Reproducibility.** Set `random_seed=42` everywhere.

## How Experiments Work

### The Pipeline (`pipeline.py`)

The pipeline provides these building blocks:

```python
from pipeline import (
    load_data,              # → regular_results, tourney_results, seeds
    prepare_data,           # doubles dataset with swapped team positions
    build_features,         # builds all standard features → tourney_data
    run_loso_eval,          # LOSO CV → (brier, season_briers, models, spline)
    log_experiment,         # append result to experiments.tsv
    BASELINE_FEATURES,      # list of feature names from winning solution
    BASELINE_PARAM,         # XGBoost hyperparams
    BASELINE_ROUNDS,        # num_boost_round
)
```

### Running via `run.py`

```bash
# See current status
python run.py --status

# Run the baseline
python run.py --name baseline --description "reproduce winning solution"

# Run with custom features (modify run.py or create a new script that imports pipeline)
python run.py --name exp_new_idea --description "add tempo features" \
    --extra-features "T1_tempo,T2_tempo,diff_tempo"
```

### Writing Your Own Experiment

For anything beyond tweaking features/params, create a Python script:

```python
"""exp_my_idea.py — describe what you're testing."""
import time
from pipeline import load_data, build_features, run_loso_eval, log_experiment

t0 = time.time()
regular, tourney, seeds = load_data()
tourney_data = build_features(regular, tourney, seeds)

# --- Your modifications here ---
# Add new features, change params, try new models, etc.
features = [...]  # your feature list
param = {...}     # your XGBoost params
num_rounds = 704

brier, season_briers, models, spline = run_loso_eval(
    tourney_data, features, param, num_rounds
)
elapsed = time.time() - t0
print(f"Brier: {brier:.6f} ({elapsed:.0f}s)")
log_experiment("exp_my_idea", brier, 
    "improved" if brier < CURRENT_BEST else "no_improvement",
    f"description | {elapsed:.0f}s | {len(features)}f")
```

## Research Directions

Here's what has and hasn't worked. Use `experiments.tsv` for the full history.

### What works (keep these)
- **XGBoost reg:squarederror** predicting point differential, then calibrate to probabilities
- **Spline calibration** on OOF predictions (k=5 UnivariateSpline, clip to [-25, 25])
- **Isotonic regression** calibration (best single technique: 0.16278)
- **Low learning rate** (eta=0.005, 1200 rounds) + isotonic = 0.162657
- **Seed features**: T1_seed, T2_seed, Seed_diff
- **Season average box scores**: Score, FGA, OR, DR, Blk, PF, opponent versions
- **Elo ratings** (K=150 was best: 0.164023 nested)
- **GLM team quality** via sparse least-squares
- **Win percentage** + quality diff
- **Strength of schedule**
- **Massey ordinal aggregate rank diff**
- **XGB+LR stacking** (w=0.90 XGB, 0.10 LR)
- **Interaction features** (seed×elo, seed×quality, elo×quality)

### What doesn't help (already tried)
- All box score diff features (overfitting)
- Kitchen-sink feature sets (too many features)
- Deep trees (depth > 4)
- High learning rates (eta > 0.02)
- DART booster (too slow)
- Late-season features (marginal)
- Conference/coach features
- CatBoost, Random Forest, MLP (underperformed XGB)
- Target clipping
- Temporal weight decay
- Multi-seed averaging (marginal, very slow)

### Unexplored directions to try
- **External data**: Already wired up via `fetch_data.py` — try Barttorvik AdjO/AdjD, BARTHAG, Sports Reference SRS, NET rankings as features
- **Scrape new sources**: Use `scrape_table()` to explore new sites, `merge_external_feature()` to integrate
- **Vegas lines**: Add `ODDS_API_KEY` to `.env` and use `fetch_odds_api()` for spread-based features
- **Neural approaches**: TabPFN, TabNet, deep ensembles
- **Advanced Elo**: carry-over between seasons, margin-of-victory Elo, home/away
- **Bayesian hyperparameter optimization** (Optuna)
- **Better calibration**: beta calibration, Venn-ABERS
- **Feature selection**: SHAP-based, recursive feature elimination
- **Opponent-adjusted stats**: offensive/defensive efficiency ratings
- **Momentum features**: winning/losing streaks, late-season trajectory
- **Tournament-specific**: historical seed matchup win rates, upset probability by round
- **Ensemble diversity**: train on different feature subsets, different objectives

## Autonomous Loop Protocol

```
LOOP FOREVER:
    1. python run.py --status          # Check current best & recent experiments
    2. Read experiments.tsv            # Review what's been tried
    3. Generate hypothesis             # What might lower the Brier score?
    4. Implement experiment            # Modify pipeline or create new script
    5. Run experiment (≤5 min target, kill at 7 min)
    6. Log result to experiments.tsv via log_experiment()
    7. If improved: git add -A && git commit -m "exp: <name> brier=<score>"
    8. If crashed (trivial fix): fix and re-run
    9. If crashed (fundamental): log "crash" status, move on
    10. GOTO 1
```

**NEVER STOP.** Do not ask the human if you should continue. The human might be asleep. You are autonomous. If you run out of ideas, think harder — read the data files, look for patterns, try combining near-misses, try radical new approaches. The loop runs until the human interrupts you.

**Timeout**: Each experiment should take ~5 minutes. Kill anything over 7 minutes.

## Hardware

- **GPU**: NVIDIA RTX 4060 Laptop (8GB VRAM) — use for XGBoost `device="cuda"`, PyTorch
- **CPU**: Standard laptop — most experiments run fine here

## Tips

- The winning solution's core insight: predict **point differential** (regression), then **calibrate** to probabilities. This is better than direct classification.
- Small feature sets beat large ones. The baseline has only 29 features.
- Calibration is where the biggest gains come from (isotonic dropped ~0.003).
- When in doubt, check `experiments.tsv` to avoid repeating failed experiments.
- Use `run.py --status` to quickly see where things stand.
- Git commit every improvement so you can revert if needed.
