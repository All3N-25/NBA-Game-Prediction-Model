"""Prop-specific feature subsets and calibrated ensemble for Schedule A props."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nba_forecast.calibration import ProbabilityCalibrator
from nba_forecast.contracts import PropId, to_probability_int

PROP_FEATURE_SUBSETS: dict[PropId, tuple[str, ...]] = {
    PropId.HOME_WIN: (
        "market_home_spread",
        "market_home_win_prob",
        "elo_home_prob",
        "elo_diff",
        "elo_vs_market_diff",
        "diff_rest_days",
        "home_is_b2b",
        "away_is_b2b",
        "diff_margin_r15",
        "home_margin_r15",
        "away_margin_r15",
        "home_margin_exp",
        "away_margin_exp",
        "sum_pace_proxy_r15",
    ),
    PropId.BOTH_LEAD_Q4: (
        "market_abs_spread",
        "market_q4_closeness",
        "market_spread_close_4_5",
        "market_spread_blowout_10",
        "abs_elo_diff",
        "sum_pace_proxy_r15",
        "sum_both_lead_q4_r15",
        "sum_both_lead_q4_exp",
        "home_q3_abs_margin_r15",
        "away_q3_abs_margin_r15",
        "home_is_b2b",
        "away_is_b2b",
    ),
    PropId.BOTH_SCORE_25_Q1: (
        "q1_analytical_both_25",
        "min_exp_q1",
        "sum_exp_q1",
        "exp_home_q1",
        "exp_away_q1",
        "home_q1_for_r15",
        "away_q1_for_r15",
        "home_q1_against_r15",
        "away_q1_against_r15",
        "home_q1_ge25_r15",
        "away_q1_ge25_r15",
        "home_q1_opp_ge25_r15",
        "away_q1_opp_ge25_r15",
        "sum_pace_proxy_r15",
        "sum_pts_for_r15",
        "market_abs_spread",
        "home_is_b2b",
        "away_is_b2b",
    ),
    PropId.TWO_PLUS_DOUBLE_DOUBLES: (
        "pb_prob_2plus_dd",
        "sum_p_dd_total",
        "sum_team_dd_count_r15",
        "sum_pace_proxy_r15",
        "market_abs_spread",
        "sum_pts_for_r15",
        "home_team_dd_count_exp",
        "away_team_dd_count_exp",
    ),
    PropId.ANY_PLAYER_30_PLUS_PTS: (
        "pb_prob_any_30_pts",
        "team_max_p30_home",
        "team_max_p30_away",
        "top1_pts_max",
        "top1_pts_sum",
        "sum_team_has_30_r15",
        "sum_pace_proxy_r15",
        "sum_pts_for_r15",
        "market_abs_spread",
        "home_is_b2b",
        "away_is_b2b",
    ),
    PropId.ANY_PLAYER_5_PLUS_3PM: (
        "pb_prob_any_5_3pm",
        "team_max_p5_3pm_home",
        "team_max_p5_3pm_away",
        "top2_3pa_sum",
        "sum_fg3a_r15",
        "sum_fg3m_r15",
        "sum_team_has_5_3pm_r15",
        "sum_pace_proxy_r15",
        "market_abs_spread",
    ),
    PropId.LOSING_TEAM_PLAYER_25_PLUS_PTS: (
        "pb_expected_losing_25",
        "pb_prob_home_25",
        "pb_prob_away_25",
        "market_home_win_prob",
        "market_abs_spread",
        "market_home_spread",
        "top1_pts_sum",
        "top1_pts_max",
        "sum_team_has_25_r15",
        "sum_pace_proxy_r15",
        "sum_pts_for_r15",
    ),
    PropId.HOME_BENCH_OUTSCORES_AWAY: (
        "proj_bench_pts_diff",
        "proj_home_bench_pts",
        "proj_away_bench_pts",
        "diff_bench_for_r15",
        "home_bench_for_r15",
        "away_bench_for_r15",
        "home_bench_against_r15",
        "away_bench_against_r15",
        "home_bench_for_exp",
        "away_bench_for_exp",
        "market_home_spread",
        "home_is_b2b",
        "away_is_b2b",
        "diff_rest_days",
    ),
    PropId.HOME_MORE_TURNOVERS: (
        "diff_tov_margin_r15",
        "diff_tov_r15",
        "diff_opp_tov_r15",
        "home_tov_r15",
        "away_tov_r15",
        "home_opp_tov_r15",
        "away_opp_tov_r15",
        "home_tov_exp",
        "away_tov_exp",
        "home_opp_tov_exp",
        "away_opp_tov_exp",
        "market_home_spread",
        "diff_rest_days",
        "home_is_b2b",
        "away_is_b2b",
    ),
    PropId.HOME_MORE_PERSONAL_FOULS: (
        "diff_foul_margin_r15",
        "diff_fouls_r15",
        "diff_opp_fouls_r15",
        "diff_fta_r15",
        "home_fouls_r15",
        "away_fouls_r15",
        "home_opp_fouls_r15",
        "away_opp_fouls_r15",
        "home_fouls_exp",
        "away_fouls_exp",
        "home_opp_fouls_exp",
        "away_opp_fouls_exp",
        "market_home_spread",
        "home_is_b2b",
        "away_is_b2b",
    ),
}


class PropSpecificEnsembleModel:
    """Blends strongly regularized Logistic, shallow LGBM, and Climatology on cal slice."""

    name = "m2_prop_ensemble"

    def __init__(self, prop_id: PropId, random_state: int = 42) -> None:
        self.prop_id = prop_id
        self.random_state = random_state
        self._cols: list[str] = []
        self._lr = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(alpha=20.0, max_iter=1000, solver="lbfgs")),
            ]
        )
        self._lgbm = LGBMClassifier(
            max_depth=2,
            num_leaves=4,
            min_child_samples=80,
            learning_rate=0.03,
            n_estimators=150,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=10.0,
            random_state=random_state,
            n_jobs=4,
            verbose=-1,
        )
        self._cal_lr = ProbabilityCalibrator(method="platt")
        self._cal_lgbm = ProbabilityCalibrator(method="platt")
        self._clim_rate = 0.5
        self._weights: tuple[float, float, float] = (0.5, 0.5, 0.0)  # (w_lr, w_lgbm, w_clim)

    def _select_cols(self, x: pd.DataFrame) -> pd.DataFrame:
        if not self._cols:
            wanted = PROP_FEATURE_SUBSETS.get(self.prop_id, ())
            avail = [c for c in wanted if c in x.columns]
            self._cols = avail if avail else list(x.columns)
        return x[self._cols]

    def fit(
        self,
        x_train: pd.DataFrame,
        y_train: np.ndarray,
        x_cal: pd.DataFrame,
        y_cal: np.ndarray,
    ) -> PropSpecificEnsembleModel:
        x_tr = self._select_cols(x_train)
        x_c = self._select_cols(x_cal)

        self._lr.fit(x_tr, y_train)
        self._lgbm.fit(x_tr, y_train)

        raw_lr_cal = self._lr.predict_proba(x_c)[:, 1]
        raw_lgbm_cal = self._lgbm.predict_proba(x_c)[:, 1]
        self._cal_lr.fit(raw_lr_cal, y_cal)
        self._cal_lgbm.fit(raw_lgbm_cal, y_cal)

        p_lr_cal = self._cal_lr.transform(raw_lr_cal)
        p_lgbm_cal = self._cal_lgbm.transform(raw_lgbm_cal)
        combined_y = np.concatenate([y_train, y_cal])
        self._clim_rate = float((combined_y.sum() + 2.0) / (len(combined_y) + 4.0))
        p_clim_cal = np.full(len(y_cal), self._clim_rate, dtype=np.float64)

        best_brier = float("inf")
        best_w = (0.5, 0.5, 0.0)
        grid = (0.0, 0.25, 0.5, 0.75, 1.0)
        for w_lr in grid:
            for w_lgbm in grid:
                for w_clim in (0.0, 0.25, 0.5, 1.0):
                    s = w_lr + w_lgbm + w_clim
                    if s == 0.0:
                        continue
                    wl, wg, wc = w_lr / s, w_lgbm / s, w_clim / s
                    blend = wl * p_lr_cal + wg * p_lgbm_cal + wc * p_clim_cal
                    brier = float(np.mean((y_cal - blend) ** 2))
                    if brier < best_brier:
                        best_brier = brier
                        best_w = (wl, wg, wc)
        self._weights = best_w
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        x_sel = self._select_cols(x)
        p_lr = self._cal_lr.transform(self._lr.predict_proba(x_sel)[:, 1])
        p_lgbm = self._cal_lgbm.transform(self._lgbm.predict_proba(x_sel)[:, 1])
        p_clim = np.full(len(x_sel), self._clim_rate, dtype=np.float64)
        wl, wg, wc = self._weights
        return np.clip(wl * p_lr + wg * p_lgbm + wc * p_clim, 0.01, 0.99)

    def predict_ints(self, x: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(x)
        return np.array([to_probability_int(float(p)) for p in probs], dtype=np.int64)
