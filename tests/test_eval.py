"""Tests for chronological walk-forward folds, Brier score, ECE, and probability bounds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nba_forecast.calibration import ProbabilityCalibrator
from nba_forecast.contracts import ALL_PROPS
from nba_forecast.eval import (
    compute_brier,
    compute_ece,
    generate_monthly_folds,
    run_walk_forward_backtest,
)


def test_compute_brier_and_ece_exact_values() -> None:
    y = np.array([1, 0, 1, 0])
    p = np.array([0.8, 0.2, 0.6, 0.4])
    # (0.2^2 + 0.2^2 + 0.4^2 + 0.4^2) / 4 = (0.04 + 0.04 + 0.16 + 0.16) / 4 = 0.10
    assert compute_brier(y, p) == pytest.approx(0.10, abs=1e-12)
    ece = compute_ece(y, p, n_bins=10)
    assert 0.0 <= ece <= 1.0


def test_generate_monthly_folds_enforces_strict_chronological_order() -> None:
    dates = pd.date_range("2024-10-20", periods=180, freq="D")
    rows = []
    for i, d in enumerate(dates):
        for g in range(10):
            rows.append(
                {
                    "game_id": i * 10 + g,
                    "season": 2025 if d >= pd.Timestamp("2025-01-01") else 2024,
                    "game_date": d,
                }
            )
    df = pd.DataFrame(rows)
    folds = generate_monthly_folds(
        df,
        eval_seasons=(2025,),
        cal_window_games=200,
        min_train_games=400,
        min_fold_games=20,
    )
    assert len(folds) >= 3
    for fold in folds:
        max_train = df.iloc[fold.train_idx]["game_date"].max()
        min_cal = df.iloc[fold.cal_idx]["game_date"].min()
        max_cal = df.iloc[fold.cal_idx]["game_date"].max()
        min_test = df.iloc[fold.test_idx]["game_date"].min()
        assert max_train < min_cal <= max_cal < min_test


def test_calibrator_outputs_strict_1_to_99_ints() -> None:
    rng = np.random.default_rng(7)
    raw = rng.uniform(0.0, 1.0, size=200)
    y = (rng.uniform(0.0, 1.0, size=200) < raw).astype(int)
    cal = ProbabilityCalibrator(method="platt").fit(raw, y)
    ints = cal.transform_to_ints(np.array([0.0, 0.0001, 0.5, 0.9999, 1.0]))
    assert ints.dtype == np.int64
    assert np.all((ints >= 1) & (ints <= 99))


def test_backtest_rejects_out_of_range_integer_predictions() -> None:
    class BadZeroModel:
        name = "bad_zero"

        def fit(self, x_train, y_train, x_cal, y_cal):
            return self

        def predict_proba(self, x):
            return np.zeros(len(x), dtype=np.float64)

        def predict_ints(self, x):
            return np.zeros(len(x), dtype=np.int64)

    dates = pd.date_range("2024-10-01", periods=200, freq="D")
    rows = []
    for i, d in enumerate(dates):
        for g in range(10):
            row = {
                "game_id": i * 10 + g,
                "season": 2025 if d >= pd.Timestamp("2025-01-01") else 2024,
                "game_date": d,
                "game_date_time": d.tz_localize("UTC"),
                "f1": float(g % 2),
            }
            for p in ALL_PROPS:
                row[p.value] = int((i + g) % 2)
            rows.append(row)
    df = pd.DataFrame(rows)
    games_df = df.drop(columns=["f1"])
    feats_df = df[["game_id", "f1"]]
    with pytest.raises(ValueError, match="Out-of-range integer prediction"):
        run_walk_forward_backtest(
            games_df,
            feats_df,
            ["f1"],
            model_factories={"bad_zero": BadZeroModel, "climatology": BadZeroModel},
            eval_seasons=(2025,),
        )
