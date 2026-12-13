"""Tests for Milestone 3 prop models, NaN auxiliary resilience, and M2 fallback."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_forecast.cli import _train_prop_predictions
from nba_forecast.contracts import ALL_PROPS, PropId
from nba_forecast.eval import AUX_GAME_COLUMNS
from nba_forecast.models.m3_models import M3_FEATURE_SUBSETS, M3PropModel
from nba_forecast.models.m4_models import M4_FEATURE_SUBSETS, M4PropModel


def _make_synthetic_dataset(n_rows: int = 160) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    rng = np.random.default_rng(123)
    cols: set[str] = {"market_home_spread", "market_abs_spread", "market_home_win_prob"}
    for prop_cols in M3_FEATURE_SUBSETS.values():
        cols.update(prop_cols)
    for prop_cols in M4_FEATURE_SUBSETS.values():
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


def test_train_prop_predictions_supports_m4_m3_and_m2_fallback() -> None:
    x_df, aux_df, feat_names = _make_synthetic_dataset(500)
    prior_df = pd.concat([x_df.iloc[:480], aux_df.iloc[:480]], axis=1)
    slate_df = x_df.iloc[480:].copy()
    assert set(AUX_GAME_COLUMNS).issubset(set(prior_df.columns))

    for choice in ("m4", "m3", "m2"):
        preds = _train_prop_predictions(slate_df, prior_df, feat_names, model_choice=choice)
        assert set(preds.keys()) == {p.value for p in ALL_PROPS}
        for prop in ALL_PROPS:
            vals = preds[prop.value]
            assert len(vals) == len(slate_df)
            assert all(isinstance(v, int) and 1 <= v <= 99 for v in vals)
        assert len(preds[PropId.HOME_WIN.value]) == 20

    # Direct M4PropModel smoke check
    y_q1 = aux_df[PropId.BOTH_SCORE_25_Q1.value].to_numpy(dtype=int)
    m4_q1 = M4PropModel(PropId.BOTH_SCORE_25_Q1).fit_with_aux(
        x_df.iloc[:100],
        y_q1[:100],
        x_df.iloc[100:140],
        y_q1[100:140],
        aux_train=aux_df.iloc[:100],
        aux_cal=aux_df.iloc[100:140],
    )
    ints_q1 = m4_q1.predict_ints(x_df.iloc[140:160])
    assert np.all((ints_q1 >= 1) & (ints_q1 <= 99))


def test_m3_margin_and_q1_fallback_when_cal_finite_under_30() -> None:
    x_df, aux_df, _ = _make_synthetic_dataset(160)
    x_tr, x_cal, x_te = x_df.iloc[:100], x_df.iloc[100:140], x_df.iloc[140:]
    aux_tr = aux_df.iloc[:100].copy()
    aux_cal = aux_df.iloc[100:140].copy()

    # Leave only 20 finite rows in aux_cal (< 30) to force the fallback branch
    for col in (
        "home_turnovers",
        "away_turnovers",
        "home_fouls",
        "away_fouls",
        "home_bench_pts",
        "away_bench_pts",
        "home_q1_pts",
        "away_q1_pts",
    ):
        aux_cal.iloc[:20, aux_cal.columns.get_loc(col)] = np.nan

    for prop in (
        PropId.HOME_MORE_TURNOVERS,
        PropId.HOME_MORE_PERSONAL_FOULS,
        PropId.HOME_BENCH_OUTSCORES_AWAY,
        PropId.BOTH_SCORE_25_Q1,
    ):
        y = aux_df[prop.value].to_numpy(dtype=int)
        m = M3PropModel(prop).fit_with_aux(
            x_tr, y[:100], x_cal, y[100:140], aux_train=aux_tr, aux_cal=aux_cal
        )
        probs = m.predict_proba(x_te)
        ints = m.predict_ints(x_te)
        assert np.all(np.isfinite(probs))
        assert np.all((probs >= 0.01) & (probs <= 0.99))
        assert ints.dtype == np.int64
        assert np.all((ints >= 1) & (ints <= 99))
        if prop == PropId.BOTH_SCORE_25_Q1:
            assert m._mode == "joint_q1_cdf"
            assert m._cal is not None
        else:
            assert m._mode == "margin_native"
            assert m._cal is None


def test_m3_home_win_nan_spread_uses_elo_fallback_not_constant_median() -> None:
    rng = np.random.default_rng(77)
    n_rows = 160
    elo_diff = rng.normal(0.0, 150.0, size=n_rows)
    spread = (elo_diff + 65.0) / 28.0 + rng.normal(0.0, 1.5, size=n_rows)
    p_true = 1.0 / (1.0 + np.exp(-0.15 * spread))
    y = (rng.uniform(0.0, 1.0, size=n_rows) < p_true).astype(int)

    x_df = pd.DataFrame(
        {
            "market_home_spread": spread,
            "elo_diff": elo_diff,
            "elo_home_prob": 1.0 / (1.0 + np.exp(-elo_diff / 400.0)),
            "market_home_win_prob": 1.0 / (1.0 + np.exp(-spread / 12.0)),
            "diff_rest_days": rng.normal(0.0, 1.0, size=n_rows),
        }
    )

    m = M3PropModel(PropId.HOME_WIN).fit(x_df.iloc[:100], y[:100], x_df.iloc[100:140], y[100:140])
    assert m._mode == "lr_only"

    # Prediction with NaN market_home_spread must use Elo fallback, not constant median
    x_nan = pd.DataFrame(
        {
            "market_home_spread": [np.nan, np.nan, np.nan],
            "elo_diff": [-200.0, 0.0, 200.0],
        }
    )
    probs_nan = m.predict_proba(x_nan)
    assert probs_nan[0] < probs_nan[1] < probs_nan[2]

    expected_df = pd.DataFrame({"market_home_spread": (x_nan["elo_diff"] + 65.0) / 28.0})
    np.testing.assert_allclose(probs_nan, m.predict_proba(expected_df))

    # Fit-time NaN spreads with Elo present must still fit lr_only cleanly
    x_fit_partial_nan = x_df.copy()
    x_fit_partial_nan.iloc[:30, x_fit_partial_nan.columns.get_loc("market_home_spread")] = np.nan
    m_partial = M3PropModel(PropId.HOME_WIN).fit(
        x_fit_partial_nan.iloc[:100], y[:100], x_fit_partial_nan.iloc[100:140], y[100:140]
    )
    assert m_partial._mode == "lr_only"
    assert np.all(np.isfinite(m_partial.predict_proba(x_nan)))

    # Fit-time all-NaN spread with no Elo fallback must fall back to fixed_ensemble
    x_all_nan = pd.DataFrame(
        {
            "market_home_spread": np.full(n_rows, np.nan),
            "diff_rest_days": rng.normal(0.0, 1.0, size=n_rows),
        }
    )
    m_ens = M3PropModel(PropId.HOME_WIN).fit(
        x_all_nan.iloc[:100], y[:100], x_all_nan.iloc[100:140], y[100:140]
    )
    assert m_ens._mode == "fixed_ensemble"
    ints_ens = m_ens.predict_ints(x_all_nan.iloc[140:])
    assert np.all((ints_ens >= 1) & (ints_ens <= 99))
