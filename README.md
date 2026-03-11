# Auto March Madness

Autonomous ML research agent for [March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026).

Inspired by [karpathy/autoresearch](https://github.com/karpathy/autoresearch) — designed to be picked up by any AI coding agent and run autonomously.

## How It Works

1. **An AI agent reads `PROMPT.md`** — the system prompt describing the task, data, constraints, and experiment protocol.
2. **The agent runs experiments** via `run.py` or by writing custom scripts that import `pipeline.py`.
3. **Results are logged** to `experiments.tsv` and improvements are git-committed.
4. **The agent loops forever**, trying new ideas until interrupted.

## Setup

```bash
# Clone and enter
git clone https://github.com/avewright/auto_mm.git && cd auto_mm

# Create venv and install deps
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac
pip install -r requirements.txt

# Add credentials (for Kaggle data download & submission)
cp .env.example .env
# Edit .env with your KAGGLE_USERNAME and KAGGLE_KEY
```

### Data Setup

Most competition data files are included in the repo under `data/`. However, one large file (`MMasseyOrdinals.csv`, ~127MB) exceeds GitHub's file size limit and must be downloaded separately.

**Option A: Kaggle CLI (recommended)**
```bash
# Install Kaggle CLI if needed
pip install kaggle

# Set credentials (either via .env or ~/.kaggle/kaggle.json)
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_api_key

# Download the full dataset (overwrites existing files with latest versions)
kaggle competitions download -c march-machine-learning-mania-2026 -p data/
unzip -o data/march-machine-learning-mania-2026.zip -d data/
rm data/march-machine-learning-mania-2026.zip
```

**Option B: Manual download**
1. Go to https://www.kaggle.com/competitions/march-machine-learning-mania-2026/data
2. Click "Download All"
3. Unzip into the `data/` folder

**Option C: Download only the missing file**
```bash
# If you only need MMasseyOrdinals.csv (the one file not in git):
kaggle competitions download -c march-machine-learning-mania-2026 -f MMasseyOrdinals.csv -p data/
```

**Verify data is ready:**
```bash
python -c "import os; files = os.listdir('data'); print(f'{len(files)} files in data/'); assert 'MMasseyOrdinals.csv' in files, 'Missing MMasseyOrdinals.csv!'; print('All good!')"
```

## Running

```bash
# Check current state
python run.py --status

# Run the baseline (2025 winning solution)
python run.py --baseline

# Run a custom experiment
python run.py --name exp_test --desc "test isotonic" --calibration isotonic

# Or write your own script
python my_experiment.py
```

## For AI Agents

Point your agent at `PROMPT.md` as the system prompt. It contains:
- Complete task description and constraints
- Data integrity rules (no leakage!)
- How to use the pipeline
- What's been tried and what works
- The autonomous loop protocol
- Research directions to explore

### Agent-Specific Setup

**Claude Code / Copilot Workspace**: The `.github/instructions/auto_mm.instructions.md` file auto-loads in VS Code and GitHub Copilot Chat.

**Other agents**: Load `PROMPT.md` as the system prompt, or paste it into the agent's context.

## Project Structure

```
PROMPT.md               ← System prompt for AI agents
run.py                  ← CLI entry point for experiments
pipeline.py             ← Shared feature engineering & evaluation
baseline.py             ← Original 2025 winning solution (reference)
experiments.tsv         ← Log of all experiments (append-only)
requirements.txt        ← Python dependencies
data/                   ← Kaggle competition CSVs
rules/                  ← Competition rules & docs
.env                    ← Credentials (gitignored)
.github/instructions/   ← IDE-specific agent instructions
```

## Current Best

Check `experiments.tsv` or run `python run.py --status` for the latest.
