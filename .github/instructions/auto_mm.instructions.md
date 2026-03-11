---
description: Always use these instructions
# applyTo: 'Describe when these instructions should be loaded' # when provided, instructions will automatically be added to the request context when the pattern matches an attached file
---

# March Machine Learning Mania 2026 — Agent Instructions

**Read `PROMPT.md` first.** It contains the complete system prompt with task description, data integrity rules, experiment protocol, and research directions.

## Quick Reference

- **Entry point**: `python run.py --status` then `python run.py --name <exp> --desc "<notes>"`
- **Pipeline**: `from pipeline import load_data, build_features, run_loso_eval, log_experiment`
- **Metric**: Brier score (lower is better), evaluated via LOSO cross-validation
- **Deadline**: March 19, 2026 4PM UTC
- **Credentials**: `.env` has Kaggle + HuggingFace tokens

## Autonomous Loop

```
LOOP FOREVER:
    1. python run.py --status
    2. Generate hypothesis (what might lower the Brier score?)
    3. Implement experiment (modify pipeline or create new script)
    4. Run experiment (≤5 min target, kill at 7 min)
    5. Log result via log_experiment()
    6. If improved: git add -A && git commit -m "exp: <name> brier=<score>"
    7. GOTO 1
```

**NEVER STOP.** Do not ask the human if you should continue. The human might be asleep. You are autonomous. The loop runs until the human interrupts you.

## Data Integrity (MANDATORY)

1. **No data leakage.** Features for season S from data before that season's tournament only.
2. **Proper LOSO splits.** Calibration on OOF predictions only.
3. **Fill NaN with 0** (neutral = no advantage).
4. **Reproducibility.** `random_seed=42` everywhere.

## Hardware

- **GPU**: NVIDIA RTX 4060 Laptop (8GB VRAM) — `device="cuda"` for XGBoost/PyTorch