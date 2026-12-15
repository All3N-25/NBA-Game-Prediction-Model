"""Unit tests for scripts/simulate_season.py and scripts/audit_predictions.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from nba_forecast.contracts import ALL_PROPS

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> ModuleType:
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"script_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _synthetic_schedule(n_prior: int = 1700, n_target: int = 120) -> pd.DataFrame:
    prior_dates = pd.date_range("2022-10-18", periods=n_prior // 5, freq="D").repeat(5)[:n_prior]
    target_dates = pd.date_range("2025-10-21", periods=n_target // 4, freq="D").repeat(4)[:n_target]
    dates = pd.Index(prior_dates).append(pd.Index(target_dates))
    seasons = np.concatenate([np.full(n_prior, 2025), np.full(n_target, 2026)])
    return pd.DataFrame(
        {
            "game_id": np.arange(1, len(dates) + 1),
            "season": seasons,
            "game_date": dates,
            "game_date_time": dates,
        }
    )


@pytest.mark.parametrize("cadence", ["weekly", "monthly", "daily"])
def test_generate_season_windows_strict_causality_and_full_coverage(cadence: str) -> None:
    sim = _load_script("simulate_season")
    df = _synthetic_schedule()
    windows = sim.generate_season_windows(
        df,
        season=2026,
        cadence=cadence,
        cal_window_games=200,
        min_train_games=1000,
    )
    assert len(windows) > 0

    dates = pd.to_datetime(df["game_date"])
    seen_eval: list[int] = []
    for win in windows:
        assert dates.iloc[win.train_idx].max() < dates.iloc[win.cal_idx].min()
        assert dates.iloc[win.cal_idx].max() < dates.iloc[win.eval_idx].min()
        assert set(win.train_idx).isdisjoint(win.cal_idx)
        assert set(win.cal_idx).isdisjoint(win.eval_idx)
        assert set(win.train_idx).isdisjoint(win.eval_idx)
        seen_eval.extend(win.eval_idx.tolist())

    expected = np.flatnonzero((df["season"] == 2026).to_numpy()).tolist()
    assert sorted(seen_eval) == expected


def test_paired_bootstrap_skill_ci_deterministic_and_directional() -> None:
    sim = _load_script("simulate_season")
    rng = np.random.default_rng(7)
    base = rng.uniform(0.20, 0.30, size=500)
    cand = base - 0.015  # exact +1.5000 pts improvement on every game

    res1 = sim.paired_bootstrap_skill_ci(base, cand, n_boot=2000, seed=42)
    res2 = sim.paired_bootstrap_skill_ci(base, cand, n_boot=2000, seed=42)
    assert res1 == res2
    assert res1["mean_diff_pts"] == pytest.approx(1.5, abs=1e-4)
    assert res1["ci95_low_pts"] == pytest.approx(1.5, abs=1e-4)
    assert res1["ci95_high_pts"] == pytest.approx(1.5, abs=1e-4)
    assert res1["significant_95"] is True
    assert res1["frac_games_improved"] == 1.0


def test_murphy_decomposition_and_dry_run_scoring(tmp_path: Path) -> None:
    audit = _load_script("audit_predictions")
    y = np.array([0, 0, 1, 0, 1, 1, 1, 0, 1, 1], dtype=np.float64)
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.9], dtype=np.float64)
    murphy = audit.compute_murphy_decomposition(y, p, n_bins=5)
    assert murphy["uncertainty"] == pytest.approx(0.24, abs=1e-6)
    assert murphy["reliability"] >= 0.0
    assert murphy["resolution"] >= 0.0
    assert murphy["brier"] == pytest.approx(float(np.mean((y - p) ** 2)), abs=1e-6)

    # Synthetic dry_run_submissions.json scoring check
    games_rows = []
    for i, gid in enumerate(["1001", "1002"]):
        row: dict[str, object] = {
            "game_id": gid,
            "game_date": pd.Timestamp("2026-12-10"),
            "away_abbreviation": "NY",
            "home_abbreviation": "BOS",
            "away_score": 100,
            "home_score": 110 if i == 0 else 95,
        }
        for prop in ALL_PROPS:
            row[prop.value] = 1 if i == 0 else 0
        games_rows.append(row)
    prior_row = dict(games_rows[0])
    prior_row["game_id"] = "999"
    prior_row["game_date"] = pd.Timestamp("2026-12-09")
    games_df = pd.DataFrame([prior_row] + games_rows)

    dry_payload = {
        "1001": {
            "game_id": "1001",
            "generated_at": "2026-12-13T07:26:05Z",
            "answers": [{"prop_id": prop.value, "probability": 80} for prop in ALL_PROPS],
            "skipped": [],
        },
        "1002": {
            "game_id": "1002",
            "generated_at": "2026-12-13T07:26:05Z",
            "answers": [{"prop_id": prop.value, "probability": 20} for prop in ALL_PROPS],
            "skipped": [],
        },
    }
    dry_path = tmp_path / "dry_run_submissions.json"
    dry_path.write_text(json.dumps(dry_payload), encoding="utf-8")

    scored = audit.score_dry_run_submissions(dry_path, games_df)
    assert scored["n_matched_games"] == 2
    assert scored["n_predictions"] == 20
    # Every prediction is 0.20 away from actual -> Brier = 0.04 exactly
    assert scored["overall"]["mean_brier"] == pytest.approx(0.04, abs=1e-6)
