"""Tests for Milestone 3 prop models, NaN auxiliary resilience, and M2 fallback."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_forecast.cli import _train_prop_predictions
from nba_forecast.contracts import ALL_PROPS, PropId
from nba_forecast.eval import AUX_GAME_COLUMNS
from nba_forecast.models.m3_models import M3_FEATURE_SUBSETS, M3PropModel


def _make_synthetic_dataset(n_rows: int = 160) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    rng = np.random.default_rng(123)
    cols: set[str] = {"market_home_spread", "market_abs_spread", "market_home_win_prob"}
    for prop_cols in M3_FEATURE_SUBSETS.values():
        cols.update(prop_cols)
    feat_names = sorted(cols)

    x_data = {c: rng.normal(0.0, 1.0, size=n_rows) for c in feat_names}
    x_data["market_abs_spread"] = np.abs(x_data["market_home_spread"]) * 4.0
    x_data["market_home_win_prob"] = 1.0 / (1.0 + np.exp(-x_data["market_home_spread"]))
    x_df = pd.DataFrame(x_data)

    aux_df = pd.DataFrame(
        {
            "home_turnovers": rng.integers(8, 22, size=n_rows).astype(float),
            "away_turnovers": rng.integers(8, 22, size=n_rows).astype(float),
            "home_fouls": rng.integers(14, 28, size=n_rows).astype(float),
            "away_fouls": rng.integers(14, 28, size=n_rows).astype(float),
            "home_bench_pts": rng.integers(15, 55, size=n_rows).astype(float),
            "away_bench_pts": rng.integers(15, 55, size=n_rows).astype(float),
            "home_q1_pts": rng.integers(18, 38, size=n_rows).astype(float),
            "away_q1_pts": rng.integers(18, 38, size=n_rows).astype(float),
            "q3_abs_margin": rng.integers(0, 20, size=n_rows).astype(float),
            "home_score": rng.integers(90, 130, size=n_rows).astype(float),
            "away_score": rng.integers(90, 130, size=n_rows).astype(float),
        }
    )
    # Inject NaNs in Q1 auxiliary targets (mirrors missing PBP game_id=401810469)
    aux_df.loc[5, "home_q1_pts"] = np.nan
    aux_df.loc[5, "away_q1_pts"] = np.nan

    for prop in ALL_PROPS:
        aux_df[prop.value] = (rng.uniform(0.0, 1.0, size=n_rows) < 0.5).astype(int)

    return x_df, aux_df, feat_names


def test_m3_prop_model_outputs_valid_1_to_99_ints_with_and_without_aux() -> None:
    x_df, aux_df, _ = _make_synthetic_dataset(160)
    x_tr, x_cal, x_te = x_df.iloc[:100], x_df.iloc[100:140], x_df.iloc[140:]
    aux_tr, aux_cal = aux_df.iloc[:100], aux_df.iloc[100:140]

    for prop in ALL_PROPS:
        y = aux_df[prop.value].to_numpy(dtype=int)
        m_aux = M3PropModel(prop).fit_with_aux(
            x_tr, y[:100], x_cal, y[100:140], aux_train=aux_tr, aux_cal=aux_cal
        )
        probs = m_aux.predict_proba(x_te)
        ints = m_aux.predict_ints(x_te)
        assert np.all(np.isfinite(probs))
        assert np.all((probs >= 0.01) & (probs <= 0.99))
        assert ints.dtype == np.int64
        assert np.all((ints >= 1) & (ints <= 99))

        # Fit without auxiliary targets must also succeed cleanly
        m_plain = M3PropModel(prop).fit(x_tr, y[:100], x_cal, y[100:140])
        ints_plain = m_plain.predict_ints(x_te)
        assert np.all((ints_plain >= 1) & (ints_plain <= 99))


def test_train_prop_predictions_supports_m3_and_m2_fallback() -> None:
    x_df, aux_df, feat_names = _make_synthetic_dataset(500)
    prior_df = pd.concat([x_df.iloc[:480], aux_df.iloc[:480]], axis=1)
    slate_df = x_df.iloc[480:].copy()
    assert set(AUX_GAME_COLUMNS).issubset(set(prior_df.columns))

    for choice in ("m3", "m2"):
        preds = _train_prop_predictions(slate_df, prior_df, feat_names, model_choice=choice)
        assert set(preds.keys()) == {p.value for p in ALL_PROPS}
        for prop in ALL_PROPS:
            vals = preds[prop.value]
            assert len(vals) == len(slate_df)
            assert all(isinstance(v, int) and 1 <= v <= 99 for v in vals)
        assert len(preds[PropId.HOME_WIN.value]) == 20
