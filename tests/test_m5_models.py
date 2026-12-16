"""Tests for Milestone 5 prop models, Brier-optimal calibrators, fallbacks, and anti-leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_forecast.calibration import CalibrationMethod, ProbabilityCalibrator
from nba_forecast.cli import _train_prop_predictions
from nba_forecast.contracts import ALL_PROPS, PropId
from nba_forecast.eval import AUX_GAME_COLUMNS
from nba_forecast.models.m4_models import M4_FEATURE_SUBSETS
from nba_forecast.models.m5_models import (
    M5_FEATURE_SUBSETS,
    M5PropModel,
    _chronological_oof_blocks,
)


def _make_synthetic_dataset(n_rows: int = 200) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(2026)
    cols: set[str] = {
        "market_home_spread",
        "market_abs_spread",
        "market_home_win_prob",
        "elo_diff",
        "elo_home_prob",
    }
    for prop_cols in M4_FEATURE_SUBSETS.values():
        cols.update(prop_cols)
    for prop_cols in M5_FEATURE_SUBSETS.values():
        cols.update(prop_cols)
    feat_names = sorted(cols)

    x_data = {c: rng.normal(0.0, 1.0, size=n_rows) for c in feat_names}
    x_data["market_home_spread"] = rng.normal(1.5, 6.0, size=n_rows)
    x_data["market_abs_spread"] = np.abs(x_data["market_home_spread"])
    x_data["market_home_win_prob"] = 1.0 / (1.0 + np.exp(-x_data["market_home_spread"] / 6.0))
    x_data["elo_diff"] = x_data["market_home_spread"] * 28.0 - 65.0
    x_data["elo_home_prob"] = 1.0 / (1.0 + np.exp(-x_data["elo_diff"] / 400.0))
    x_df = pd.DataFrame(x_data)

    shared_q1 = rng.normal(0.0, 3.0, size=n_rows)
    aux_df = pd.DataFrame(
        {
            "home_turnovers": rng.integers(8, 22, size=n_rows).astype(float),
            "away_turnovers": rng.integers(8, 22, size=n_rows).astype(float),
            "home_fouls": rng.integers(14, 28, size=n_rows).astype(float),
            "away_fouls": rng.integers(14, 28, size=n_rows).astype(float),
            "home_bench_pts": rng.integers(15, 55, size=n_rows).astype(float),
            "away_bench_pts": rng.integers(15, 55, size=n_rows).astype(float),
            "home_q1_pts": 27.0 + shared_q1 + rng.normal(0.0, 5.0, size=n_rows),
            "away_q1_pts": 26.5 + shared_q1 + rng.normal(0.0, 5.0, size=n_rows),
            "q3_abs_margin": rng.integers(0, 20, size=n_rows).astype(float),
            "home_score": rng.integers(90, 130, size=n_rows).astype(float),
            "away_score": rng.integers(90, 130, size=n_rows).astype(float),
        }
    )
    aux_df.loc[3, "home_q1_pts"] = np.nan
    aux_df.loc[3, "away_q1_pts"] = np.nan

    for prop in ALL_PROPS:
        aux_df[prop.value] = (rng.uniform(0.0, 1.0, size=n_rows) < 0.5).astype(int)
    return x_df, aux_df


def test_brier_calibrators_improve_miscalibrated_probs_and_respect_bounds() -> None:
    rng = np.random.default_rng(7)
    n = 600
    true_logit = rng.normal(-0.3, 1.0, size=n)
    true_p = 1.0 / (1.0 + np.exp(-true_logit))
    y = (rng.uniform(0.0, 1.0, size=n) < true_p).astype(int)
    # Systematically overconfident + positive-biased raw predictions
    raw_p_biased = 1.0 / (1.0 + np.exp(-(1.8 * true_logit + 0.5)))
    raw_brier_biased = float(np.mean((y[300:] - raw_p_biased[300:]) ** 2))

    # Purely overconfident (zero-bias) raw predictions for 1-parameter temperature scaling
    raw_p_overconf = 1.0 / (1.0 + np.exp(-(2.5 * true_logit)))
    raw_brier_overconf = float(np.mean((y[300:] - raw_p_overconf[300:]) ** 2))

    for method in ("brier_platt", "beta"):
        cal = ProbabilityCalibrator(method=method, reg_strength=5.0).fit(
            raw_p_biased[:300], y[:300]
        )
        p_cal = cal.transform(raw_p_biased[300:])
        ints = cal.transform_to_ints(raw_p_biased[300:])
        assert np.all(np.isfinite(p_cal))
        assert np.all((p_cal >= 0.01) & (p_cal <= 0.99))
        assert ints.dtype == np.int64
        assert np.all((ints >= 1) & (ints <= 99))
        assert float(np.mean((y[300:] - p_cal) ** 2)) < raw_brier_biased

    cal_t = ProbabilityCalibrator(method="temperature", reg_strength=5.0).fit(
        raw_p_overconf[:300], y[:300]
    )
    p_t = cal_t.transform(raw_p_overconf[300:])
    assert np.all((p_t >= 0.01) & (p_t <= 0.99))
    assert float(np.mean((y[300:] - p_t) ** 2)) < raw_brier_overconf

    # Single-class target must safely fall back without crashing
    methods: tuple[CalibrationMethod, ...] = ("brier_platt", "beta", "temperature")
    for method in methods:
        cal_const = ProbabilityCalibrator(method=method).fit(
            raw_p_biased[:20], np.ones(20, dtype=int)
        )
        p_const = cal_const.transform(raw_p_biased[:10])
        assert np.all((p_const >= 0.01) & (p_const <= 0.99))

    # Strict monotonicity on brier_platt and temperature
    grid = np.linspace(0.02, 0.98, 50)
    for mono_method in ("brier_platt", "temperature"):
        cal = ProbabilityCalibrator(method=mono_method, reg_strength=5.0).fit(
            raw_p_biased[:300], y[:300]
        )
        vals = cal.transform(grid)
        assert np.all(np.diff(vals) >= -1e-12)


def test_m5_prop_model_all_10_props_with_and_without_aux() -> None:
    x_df, aux_df = _make_synthetic_dataset(200)
    x_tr, x_cal, x_te = x_df.iloc[:120], x_df.iloc[120:170], x_df.iloc[170:]
    aux_tr, aux_cal = aux_df.iloc[:120], aux_df.iloc[120:170]

    for prop in ALL_PROPS:
        y = aux_df[prop.value].to_numpy(dtype=int)
        for cal_method in ("brier_platt", "beta"):
            m_aux = M5PropModel(prop, player_cal_method=cal_method).fit_with_aux(
                x_tr, y[:120], x_cal, y[120:170], aux_train=aux_tr, aux_cal=aux_cal
            )
            probs = m_aux.predict_proba(x_te)
            ints = m_aux.predict_ints(x_te)
            assert np.all(np.isfinite(probs))
            assert np.all((probs >= 0.01) & (probs <= 0.99))
            assert ints.dtype == np.int64
            assert np.all((ints >= 1) & (ints <= 99))

        # Fit without auxiliary targets must also succeed cleanly
        m_plain = M5PropModel(prop).fit(x_tr, y[:120], x_cal, y[120:170])
        ints_plain = m_plain.predict_ints(x_te)
        assert np.all((ints_plain >= 1) & (ints_plain <= 99))


def test_m5_nested_oof_blocks_strict_chronology_and_large_margin_fit() -> None:
    blocks = _chronological_oof_blocks(n_total=2400, cal_len=400, n_blocks=3, min_train=600)
    assert len(blocks) == 3
    prev_end = 0
    for val_start, val_end in blocks:
        assert val_start >= 600
        assert val_start < val_end <= 2400
        assert val_start >= prev_end
        prev_end = val_end

    # Exercise the nested chronological OOF path on margin props with n_full >= 1200
    x_df, aux_df = _make_synthetic_dataset(1550)
    x_tr, x_cal, x_te = x_df.iloc[:1100], x_df.iloc[1100:1500], x_df.iloc[1500:]
    aux_tr, aux_cal = aux_df.iloc[:1100], aux_df.iloc[1100:1500]
    for prop in (
        PropId.HOME_MORE_TURNOVERS,
        PropId.HOME_MORE_PERSONAL_FOULS,
        PropId.HOME_BENCH_OUTSCORES_AWAY,
    ):
        y = aux_df[prop.value].to_numpy(dtype=int)
        m1 = M5PropModel(prop, random_state=42).fit_with_aux(
            x_tr, y[:1100], x_cal, y[1100:1500], aux_train=aux_tr, aux_cal=aux_cal
        )
        m2 = M5PropModel(prop, random_state=42).fit_with_aux(
            x_tr, y[:1100], x_cal, y[1100:1500], aux_train=aux_tr, aux_cal=aux_cal
        )
        assert m1._mode == "margin_distributional"
        p1 = m1.predict_proba(x_te)
        p2 = m2.predict_proba(x_te)
        np.testing.assert_allclose(p1, p2)
        assert np.all((p1 >= 0.01) & (p1 <= 0.99))
        if prop == PropId.HOME_BENCH_OUTSCORES_AWAY:
            assert m1._hetero_coef is not None
            # Missing market_abs_spread at test time must still produce finite probabilities
            x_te_nan = x_te.copy()
            x_te_nan["market_abs_spread"] = np.nan
            p_nan = m1.predict_proba(x_te_nan)
            assert np.all(np.isfinite(p_nan))
            assert np.all((p_nan >= 0.01) & (p_nan <= 0.99))


def test_m5_home_win_nan_spread_elo_fallback_and_q1_correlation() -> None:
    x_df, aux_df = _make_synthetic_dataset(220)
    spread = x_df["market_home_spread"].to_numpy()
    p_win = 1.0 / (1.0 + np.exp(-0.2 * spread))
    rng = np.random.default_rng(99)
    y_win = (rng.uniform(0.0, 1.0, size=len(x_df)) < p_win).astype(int)

    m = M5PropModel(PropId.HOME_WIN).fit(
        x_df.iloc[:150], y_win[:150], x_df.iloc[150:200], y_win[150:200]
    )
    assert m._mode == "home_win_cubic"

    x_nan = pd.DataFrame(
        {
            "market_home_spread": [np.nan, np.nan, np.nan],
            "elo_diff": [-220.0, 0.0, 220.0],
        }
    )
    probs_nan = m.predict_proba(x_nan)
    assert probs_nan[0] < probs_nan[1] < probs_nan[2]

    # Q1 model must detect positive residual correlation from shared_q1
    y_q1 = (
        ((aux_df["home_q1_pts"] >= 25.0) & (aux_df["away_q1_pts"] >= 25.0))
        .astype(int)
        .to_numpy()
    )
    m_q1 = M5PropModel(PropId.BOTH_SCORE_25_Q1).fit_with_aux(
        x_df.iloc[:130],
        y_q1[:130],
        x_df.iloc[130:200],
        y_q1[130:200],
        aux_train=aux_df.iloc[:130],
        aux_cal=aux_df.iloc[130:200],
    )
    assert m_q1._mode == "joint_q1_bivariate"
    assert m_q1._rho > 0.05


def test_m5_zero_future_leakage_on_test_mutation() -> None:
    x_df, aux_df = _make_synthetic_dataset(200)
    x_tr, x_cal, x_te = x_df.iloc[:120].copy(), x_df.iloc[120:170].copy(), x_df.iloc[170:].copy()
    aux_tr, aux_cal = aux_df.iloc[:120].copy(), aux_df.iloc[120:170].copy()

    # Mutate future test row 180 dramatically — row 170 predictions must be bit-for-bit unchanged
    x_te_mut = x_te.copy()
    x_te_mut.iloc[10:] = 999.0

    for prop in ALL_PROPS:
        y = aux_df[prop.value].to_numpy(dtype=int)
        m = M5PropModel(prop, random_state=42).fit_with_aux(
            x_tr, y[:120], x_cal, y[120:170], aux_train=aux_tr, aux_cal=aux_cal
        )
        p_orig = m.predict_proba(x_te)
        p_mut = m.predict_proba(x_te_mut)
        np.testing.assert_allclose(p_orig[:10], p_mut[:10])


def test_cli_train_prop_predictions_supports_m5() -> None:
    x_df, aux_df = _make_synthetic_dataset(260)
    feat_names = list(x_df.columns)
    prior_df = pd.concat([x_df.iloc[:240], aux_df.iloc[:240]], axis=1)
    prior_df["game_date"] = pd.date_range("2025-10-20", periods=240, freq="D")
    slate_df = x_df.iloc[240:].copy()
    assert set(AUX_GAME_COLUMNS).issubset(set(prior_df.columns))

    preds = _train_prop_predictions(slate_df, prior_df, feat_names, model_choice="m5")
    assert set(preds.keys()) == {p.value for p in ALL_PROPS}
    for prop in ALL_PROPS:
        vals = preds[prop.value]
        assert len(vals) == len(slate_df)
        assert all(isinstance(v, int) and 1 <= v <= 99 for v in vals)
