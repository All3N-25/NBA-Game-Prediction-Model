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
   .venv/bin/python -m nba_forecast.cli submit --mode dry-run --model m4 --within-hours 24
   ```
4. Submit live predictions:
   ```bash
   .venv/bin/python -m nba_forecast.cli submit --mode live --model m4 --within-hours 24
   ```

`submit` is idempotent. It creates missing forecasts on open markets, updates changed forecasts on open markets via `PATCH`, and skips unchanged or closed markets. You can re-run step 4 closer to tip-off (for example with `--within-hours 4`) to pick up game-day referee assignments, late injury updates, and closing `overUnder` lines.

## CLI reference

Run all commands via `.venv/bin/python -m nba_forecast.cli <command>`.

| Command | Flags | Purpose |
| --- | --- | --- |
| `fetch` | None | Download seasonal raw Parquet files into `data/raw/` and refresh active 2027 ESPN context. |
| `build-dataset` | None | Build `data/processed/games_and_labels.parquet` and `data/processed/pregame_features.parquet`. |
| `backtest` | None | Run the 17-fold monthly chronological backtest and write `artifacts/milestone4_backtest.json`. |
| `dry-run-submit` | `--model {m4,m3,m2}` | Train on games prior to the latest slate, write `artifacts/dry_run_submissions.json` twice, and verify idempotency. |
| `submit` | `--mode {dry-run,live}`, `--model {m4,m3,m2}`, `--within-hours <hours>` | Discover open lobby matches, fetch live ESPN spreads, totals, officials, and injuries, and reconcile predictions. |

## Models and benchmark

All three model generations remain selectable via `--model`:

| Flag | Model class | Mean Brier (17 folds) | Mean ECE | Notes |
| --- | --- | --- | --- | --- |
| `--model m4` | `M4PropModel` | `0.225853` | `0.014878` | Default. Adds ESPN `overUnder` totals, causal referee foul tendencies, and prior-game DNP availability features. |
| `--model m3` | `M3PropModel` | `0.226759` | `0.016392` | Milestone 3 fallback with `HOME_WIN` `NaN` spread Elo guardrail. |
| `--model m2` | `PropSpecificEnsembleModel` | `0.229041` | `0.016451` | Milestone 2 calibrated LR, shallow LGBM, and climatology blend fallback. |

Reproduce these 17-fold chronological walk-forward metrics (2,815 games per prop across 2024-10 through 2026-12):

```bash
.venv/bin/python scripts/hillclimb_eval.py
```

## Tests and lint

Run the unit test suite and linter before committing changes:

```bash
.venv/bin/pytest -q
.venv/bin/ruff check src tests scripts
```
