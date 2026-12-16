# NBA AI forecasting bot

This bot forecasts integer probabilities from `1` to `99` across the 10 Schedule A NBA props for `theforecasterschallenge.com`. It builds strictly causal pre-game features from historical box scores, play-by-play data, and ESPN market and officiating feeds, and evaluates models chronologically on Brier score and Expected Calibration Error (ECE).

## Prerequisites and setup

1. Install Python 3.12 and `uv`.
2. Install project dependencies into `.venv`:
   ```bash
   uv sync
   ```
3. Copy `.env.example` to `.env` and set your competition API key:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` to set `FORECASTERS_API_KEY` (and `FORECASTERS_API_BASE_URL` if overriding the default `https://api.theforecasterschallenge.com/api/v1`). `SubmissionConfig.from_env` reads `.env` automatically, and `.gitignore` excludes `.env` from version control.

## Daily submission workflow

Run these steps once per day after the previous night's games finish:

1. Fetch the latest 2027 season schedules, team and player box scores, play-by-play data, and ESPN `overUnder` totals and officials:
   ```bash
   .venv/bin/python -m nba_forecast.cli fetch
   ```
2. Rebuild `data/processed/games_and_labels.parquet` and `data/processed/pregame_features.parquet`:
   ```bash
   .venv/bin/python -m nba_forecast.cli build-dataset
   ```
3. Preview updates for upcoming games closing within the next 24 hours without writing live predictions:
   ```bash
   .venv/bin/python -m nba_forecast.cli submit --mode dry-run --model m5 --within-hours 24
   ```
4. Submit live predictions:
   ```bash
   .venv/bin/python -m nba_forecast.cli submit --mode live --model m5 --within-hours 24
   ```

`submit` is idempotent. It creates missing forecasts on open markets, updates changed forecasts on open markets via `PATCH`, and skips unchanged or closed markets. You can re-run step 4 closer to tip-off (for example with `--within-hours 2`) to pick up game-day referee assignments, late injury updates, and closing `overUnder` lines.

## CLI reference

Run all commands via `.venv/bin/python -m nba_forecast.cli <command>`.

| Command | Flags | Purpose |
| --- | --- | --- |
| `fetch` | None | Download seasonal raw Parquet files into `data/raw/` and refresh active 2027 ESPN context. |
| `build-dataset` | None | Build `data/processed/games_and_labels.parquet` and `data/processed/pregame_features.parquet` (536 strictly causal features). |
| `backtest` | None | Run the 17-fold monthly chronological backtest and write `artifacts/milestone5_backtest.json`. |
| `dry-run-submit` | `--model {m5,m4,m3,m2}` | Train on games prior to the latest slate, write `artifacts/dry_run_submissions.json` twice, and verify idempotency. |
| `submit` | `--mode {dry-run,live}`, `--model {m5,m4,m3,m2}`, `--within-hours <hours>` | Discover open lobby matches, fetch live ESPN spreads, totals, officials, and injuries, and reconcile predictions. |

## Models and benchmark

All four model generations remain selectable via `--model` (`m4`, `m3`, and `m2` are preserved bit-for-bit as historical benchmarks and rollback fallbacks):

| Flag | Model class | Mean Brier (17 folds) | Mean ECE | Notes |
| --- | --- | --- | --- | --- |
| `--model m5` | `M5PropModel` | `0.224299` | `0.013084` | Default. Combines 110 new team/flow/rotation & V2 player/lineup/starter-promotion features with Brier-optimal beta/Platt calibration, Student-t margin CDFs, heteroscedastic bench variance, Bivariate Normal Q1 CDF, and cubic spread `home_win`. |
| `--model m4` | `M4PropModel` | `0.225779` | `0.014235` | Milestone 4 fallback with ESPN `overUnder` totals, causal referee foul tendencies, and prior-game DNP availability features. |
| `--model m3` | `M3PropModel` | `0.226694` | `0.015893` | Milestone 3 fallback with `HOME_WIN` `NaN` spread Elo guardrail. |
| `--model m2` | `PropSpecificEnsembleModel` | `0.228953` | `0.016160` | Milestone 2 calibrated LR, shallow LGBM, and climatology blend fallback. |

Reproduce these 17-fold chronological walk-forward metrics (`2,840` games per prop across `2024-10` through `2026-12`) and the full 2025-26 weekly chronological simulation:

```bash
.venv/bin/python scripts/hillclimb_eval.py
.venv/bin/python scripts/simulate_season.py --data-dir data/processed --cadence weekly --out artifacts/season_2026_simulation.json
```

See `MODEL_FINDINGS_AND_PROOFS.md` for full ablations, paired bootstrap CIs, error anatomy, and causality proofs, and `NEXT_STEPS_RECOMMENDATIONS.md` for the production ops and modeling roadmap.

## Tests and lint

Run the unit test suite and linter before committing changes:

```bash
.venv/bin/pytest -q
.venv/bin/ruff check src tests scripts
```
