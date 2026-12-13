"""Milestone 3 prop-specific models with M2 fallback preservation."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nba_forecast.calibration import ProbabilityCalibrator
from nba_forecast.contracts import PropId, to_probability_int
from nba_forecast.models.prop_models import PROP_FEATURE_SUBSETS, PropSpecificEnsembleModel

logger = logging.getLogger(__name__)

_MARGIN_TARGETS: dict[PropId, tuple[str, str, float, float]] = {
    PropId.HOME_MORE_TURNOVERS: ("home_turnovers", "away_turnovers", 0.5, 500.0),
    PropId.HOME_MORE_PERSONAL_FOULS: ("home_fouls", "away_fouls", 0.5, 500.0),
    PropId.HOME_BENCH_OUTSCORES_AWAY: ("home_bench_pts", "away_bench_pts", 0.5, 300.0),
}

M3_FEATURE_SUBSETS: dict[PropId, tuple[str, ...]] = {
    PropId.HOME_MORE_TURNOVERS: (
        "market_home_spread",
        "diff_rest_days",
        "home_is_b2b",
        "away_is_b2b",
        "home_tov_ewm25",
        "away_tov_ewm25",
        "home_opp_tov_ewm25",
        "away_opp_tov_ewm25",
        "home_tov_ewm60",
        "away_tov_ewm60",
        "home_opp_tov_ewm60",
        "away_opp_tov_ewm60",
        "home_tov_rate_ewm25",
        "away_tov_rate_ewm25",
        "home_opp_tov_rate_ewm25",
        "away_opp_tov_rate_ewm25",
        "home_steals_ewm25",
        "away_steals_ewm25",
        "home_opp_steals_ewm25",
        "away_opp_steals_ewm25",
        "home_steals_ewm60",
        "away_steals_ewm60",
        "home_opp_steals_ewm60",
        "away_opp_steals_ewm60",
    ),
    PropId.HOME_MORE_PERSONAL_FOULS: (
        "market_home_spread",
        "diff_rest_days",
        "home_is_b2b",
        "away_is_b2b",
        "home_fouls_ewm25",
        "away_fouls_ewm25",
        "home_opp_fouls_ewm25",
        "away_opp_fouls_ewm25",
        "home_fouls_ewm60",
        "away_fouls_ewm60",
        "home_opp_fouls_ewm60",
        "away_opp_fouls_ewm60",
        "home_foul_rate_ewm25",
        "away_foul_rate_ewm25",
        "home_opp_foul_rate_ewm25",
        "away_opp_foul_rate_ewm25",
        "home_fta_rate_ewm25",
        "away_fta_rate_ewm25",
        "home_opp_fta_rate_ewm25",
        "away_opp_fta_rate_ewm25",
        "home_fta_ewm25",
        "away_fta_ewm25",
        "home_opp_fta_ewm25",
        "away_opp_fta_ewm25",
        "home_points_in_paint_ewm25",
        "away_points_in_paint_ewm25",
        "home_opp_points_in_paint_ewm25",
        "away_opp_points_in_paint_ewm25",
        "home_fg3a_rate_ewm25",
        "away_fg3a_rate_ewm25",
    ),
    PropId.HOME_BENCH_OUTSCORES_AWAY: (
        "cont_proj_bench_diff",
        "cont_proj_home_bench_pts",
        "cont_proj_away_bench_pts",
        "proj_bench_pts_diff",
        "diff_bench_ewm25",
        "home_bench_for_ewm25",
        "away_bench_for_ewm25",
        "home_bench_against_ewm25",
        "away_bench_against_ewm25",
        "home_bench_for_ewm60",
        "away_bench_for_ewm60",
        "home_bench_against_ewm60",
        "away_bench_against_ewm60",
        "market_home_spread",
        "home_is_b2b",
        "away_is_b2b",
        "diff_rest_days",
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
        "market_home_spread",
        "home_pts_for_r15",
        "away_pts_for_r15",
        "home_pts_against_r15",
        "away_pts_against_r15",
        "home_pace_proxy_r15",
        "away_pace_proxy_r15",
    ),
    PropId.BOTH_LEAD_Q4: PROP_FEATURE_SUBSETS[PropId.BOTH_LEAD_Q4],
    PropId.TWO_PLUS_DOUBLE_DOUBLES: (
        "cont_pb_2plus_dd",
        "cont_sum_p_dd",
        "pb_prob_2plus_dd",
        "sum_p_dd_total",
        "sum_team_dd_count_r15",
        "home_total_rebounds_ewm25",
        "away_total_rebounds_ewm25",
        "home_opp_total_rebounds_ewm25",
        "away_opp_total_rebounds_ewm25",
        "sum_pace_ewm25",
        "market_abs_spread",
        "home_team_dd_count_exp",
        "away_team_dd_count_exp",
    ),
    PropId.ANY_PLAYER_30_PLUS_PTS: (
        "cont_pb_any_30_pts",
        "cont_team_max_p30_home",
        "cont_team_max_p30_away",
        "cont_top1_pts_max",
        "cont_top1_pts_sum",
        "pb_prob_any_30_pts",
        "sum_team_has_30_r15",
        "sum_pace_ewm25",
        "sum_off_rtg_ewm25",
        "sum_def_rtg_ewm25",
        "market_abs_spread",
        "home_is_b2b",
        "away_is_b2b",
    ),
    PropId.ANY_PLAYER_5_PLUS_3PM: (
        "cont_pb_any_5_3pm",
        "cont_team_max_p5_3pm_home",
        "cont_team_max_p5_3pm_away",
        "cont_top2_3pm_lambda_sum",
        "pb_prob_any_5_3pm",
        "top2_3pa_sum",
        "sum_fg3a_r15",
        "sum_fg3m_r15",
        "home_opp_fg3a_ewm25",
        "away_opp_fg3a_ewm25",
        "sum_pace_ewm25",
        "market_abs_spread",
    ),
    PropId.LOSING_TEAM_PLAYER_25_PLUS_PTS: (
        "cont_pb_expected_losing_25",
        "cont_pb_home_25",
        "cont_pb_away_25",
        "cont_top1_pts_sum",
        "cont_top1_pts_max",
        "pb_expected_losing_25",
        "market_home_win_prob",
        "market_abs_spread",
        "market_home_spread",
        "sum_team_has_25_r15",
        "sum_pace_ewm25",
        "sum_off_rtg_ewm25",
        "sum_def_rtg_ewm25",
    ),
}


def _make_ridge(alpha: float = 200.0) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=alpha)),
        ]
    )


def _make_lr(alpha: float = 20.0) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(alpha=alpha, max_iter=1000, solver="lbfgs")),
        ]
    )


def _resolve_home_spread_frame(x: pd.DataFrame) -> pd.DataFrame:
    """Resolve missing market_home_spread values from Elo columns without mutating x."""
    resolved = pd.to_numeric(x["market_home_spread"], errors="coerce").copy()
    if resolved.isna().any() and "elo_diff" in x.columns:
        elo_spread = (pd.to_numeric(x["elo_diff"], errors="coerce") + 65.0) / 28.0
        resolved = resolved.fillna(elo_spread)
    if resolved.isna().any() and "elo_home_prob" in x.columns:
        p_elo = np.clip(pd.to_numeric(x["elo_home_prob"], errors="coerce"), 0.01, 0.99)
        prob_spread = pd.Series(norm.ppf(p_elo) * 12.0, index=x.index)
        resolved = resolved.fillna(prob_spread)
    return pd.DataFrame({"market_home_spread": resolved}, index=x.index)


class M3PropModel:
    """Milestone 3 per-prop probability model."""

    name = "m3_prop_model"

    def __init__(self, prop_id: PropId, random_state: int = 42) -> None:
        self.prop_id = prop_id
        self.random_state = random_state
        self._mode = "delegate"
        self._delegate = PropSpecificEnsembleModel(prop_id=prop_id, random_state=random_state)
        self._lr: Pipeline | None = None
        self._lgbm: LGBMClassifier | None = None
        self._reg_a: Pipeline | None = None
        self._reg_b: Pipeline | None = None
        self._sigma_a = 1.0
        self._sigma_b = 1.0
        self._thresh = 0.5
        self._cal: ProbabilityCalibrator | None = None
        self._cal_b: ProbabilityCalibrator | None = None
        self._cols: list[str] = []
        self._use_home_spread_guard = False
        self._feature_subsets: dict[PropId, tuple[str, ...]] = M3_FEATURE_SUBSETS
        self._use_fouls_platt = True
        self._q1_ridge_alpha = 500.0

    def _select_cols(self, x: pd.DataFrame, wanted: tuple[str, ...]) -> pd.DataFrame:
        if not self._cols:
            avail = [c for c in wanted if c in x.columns]
            self._cols = avail if avail else list(x.columns)
        return x[self._cols]

    def fit(
        self,
        x_train: pd.DataFrame,
        y_train: np.ndarray,
        x_cal: pd.DataFrame,
        y_cal: np.ndarray,
    ) -> M3PropModel:
        return self.fit_with_aux(x_train, y_train, x_cal, y_cal)

    def fit_with_aux(
        self,
        x_train: pd.DataFrame,
        y_train: np.ndarray,
        x_cal: pd.DataFrame,
        y_cal: np.ndarray,
        aux_train: pd.DataFrame | None = None,
        aux_cal: pd.DataFrame | None = None,
    ) -> M3PropModel:
        x_full = pd.concat([x_train, x_cal], ignore_index=True)
        y_full = np.concatenate([y_train, y_cal])

        if self.prop_id == PropId.HOME_WIN and "market_home_spread" in x_train.columns:
            spread_full = _resolve_home_spread_frame(x_full)
            vals = spread_full["market_home_spread"].to_numpy(dtype=np.float64)
            mask = np.isfinite(vals)
            if int(mask.sum()) >= 50 and float(np.std(vals[mask])) > 1e-9:
                self._mode = "lr_only"
                self._use_home_spread_guard = True
                self._cols = ["market_home_spread"]
                self._lr = Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("clf", LogisticRegression(alpha=1.0, max_iter=1000, solver="lbfgs")),
                    ]
                )
                self._lr.fit(spread_full.iloc[mask], y_full[mask])
                self._cal = ProbabilityCalibrator(method="identity")
                return self

        if self.prop_id == PropId.BOTH_LEAD_Q4:
            self._mode = "lr_only"
            wanted = self._feature_subsets[PropId.BOTH_LEAD_Q4]
            x_f = self._select_cols(x_full, wanted)
            self._lr = _make_lr(alpha=50.0)
            self._lr.fit(x_f, y_full)
            self._cal = ProbabilityCalibrator(method="identity")
            return self

        if self.prop_id in _MARGIN_TARGETS and aux_train is not None:
            col_a, col_b, thresh, ridge_alpha = _MARGIN_TARGETS[self.prop_id]
            if col_a in aux_train.columns and col_b in aux_train.columns:
                y_cont_tr = (aux_train[col_a] - aux_train[col_b]).to_numpy(dtype=np.float64)
                mask_tr = np.isfinite(y_cont_tr)
                if int(mask_tr.sum()) >= 50:
                    self._mode = "margin_native"
                    self._thresh = thresh
                    wanted = self._feature_subsets[self.prop_id]
                    x_tr = self._select_cols(x_train, wanted)
                    x_c = self._select_cols(x_cal, wanted)

                    reg_tr = _make_ridge(alpha=ridge_alpha)
                    reg_tr.fit(x_tr.iloc[mask_tr], y_cont_tr[mask_tr])

                    if (
                        aux_cal is not None
                        and col_a in aux_cal.columns
                        and col_b in aux_cal.columns
                    ):
                        y_cont_c = (aux_cal[col_a] - aux_cal[col_b]).to_numpy(dtype=np.float64)
                        mask_c = np.isfinite(y_cont_c)
                        if int(mask_c.sum()) >= 30:
                            c_resid = y_cont_c[mask_c] - reg_tr.predict(x_c.iloc[mask_c])
                            self._sigma_a = max(1e-3, float(np.std(c_resid)))
                            if (
                                self.prop_id == PropId.HOME_MORE_PERSONAL_FOULS
                                and self._use_fouls_platt
                            ):
                                p_tr_cdf = 1.0 - norm.cdf(
                                    (self._thresh - reg_tr.predict(x_c)) / self._sigma_a
                                )
                                lr_tr = _make_lr(alpha=40.0).fit(x_tr, y_train)
                                p_tr_blend = np.clip(
                                    0.65 * p_tr_cdf + 0.35 * lr_tr.predict_proba(x_c)[:, 1],
                                    0.01,
                                    0.99,
                                )
                                self._cal = ProbabilityCalibrator(method="platt").fit(
                                    p_tr_blend, y_cal
                                )
                            aux_full = pd.concat([aux_train, aux_cal], ignore_index=True)
                            y_cont_f = (aux_full[col_a] - aux_full[col_b]).to_numpy(
                                dtype=np.float64
                            )
                            mask_f = np.isfinite(y_cont_f)
                            x_f = self._select_cols(x_full, wanted)
                            self._reg_a = _make_ridge(alpha=ridge_alpha)
                            self._reg_a.fit(x_f.iloc[mask_f], y_cont_f[mask_f])
                            self._lr = _make_lr(alpha=40.0)
                            self._lr.fit(x_f, y_full)
                            return self

                    resid = y_cont_tr[mask_tr] - reg_tr.predict(x_tr.iloc[mask_tr])
                    self._sigma_a = max(1e-3, float(np.std(resid)))
                    self._reg_a = reg_tr
                    self._lr = _make_lr(alpha=40.0)
                    self._lr.fit(x_tr, y_train)
                    return self

        if (
            self.prop_id == PropId.BOTH_SCORE_25_Q1
            and aux_train is not None
            and "home_q1_pts" in aux_train.columns
            and "away_q1_pts" in aux_train.columns
        ):
            yh_tr = aux_train["home_q1_pts"].to_numpy(dtype=np.float64)
            ya_tr = aux_train["away_q1_pts"].to_numpy(dtype=np.float64)
            mask_tr = np.isfinite(yh_tr) & np.isfinite(ya_tr)
            if int(mask_tr.sum()) >= 50:
                self._mode = "joint_q1_cdf"
                self._thresh = 24.5
                wanted = self._feature_subsets[PropId.BOTH_SCORE_25_Q1]
                x_tr = self._select_cols(x_train, wanted)
                x_c = self._select_cols(x_cal, wanted)

                rh_tr = _make_ridge(alpha=self._q1_ridge_alpha).fit(
                    x_tr.iloc[mask_tr], yh_tr[mask_tr]
                )
                ra_tr = _make_ridge(alpha=self._q1_ridge_alpha).fit(
                    x_tr.iloc[mask_tr], ya_tr[mask_tr]
                )

                if (
                    aux_cal is not None
                    and "home_q1_pts" in aux_cal.columns
                    and "away_q1_pts" in aux_cal.columns
                ):
                    yh_c = aux_cal["home_q1_pts"].to_numpy(dtype=np.float64)
                    ya_c = aux_cal["away_q1_pts"].to_numpy(dtype=np.float64)
                    mask_c = np.isfinite(yh_c) & np.isfinite(ya_c)
                    if int(mask_c.sum()) >= 30:
                        self._sigma_a = max(
                            1e-3, float(np.std(yh_c[mask_c] - rh_tr.predict(x_c.iloc[mask_c])))
                        )
                        self._sigma_b = max(
                            1e-3, float(np.std(ya_c[mask_c] - ra_tr.predict(x_c.iloc[mask_c])))
                        )
                        p_cal_h = 1.0 - norm.cdf(
                            (self._thresh - rh_tr.predict(x_c)) / self._sigma_a
                        )
                        p_cal_a = 1.0 - norm.cdf(
                            (self._thresh - ra_tr.predict(x_c)) / self._sigma_b
                        )
                        self._cal = ProbabilityCalibrator(method="platt").fit(
                            p_cal_h * p_cal_a, y_cal
                        )

                        aux_full = pd.concat([aux_train, aux_cal], ignore_index=True)
                        yh_f = aux_full["home_q1_pts"].to_numpy(dtype=np.float64)
                        ya_f = aux_full["away_q1_pts"].to_numpy(dtype=np.float64)
                        mask_f = np.isfinite(yh_f) & np.isfinite(ya_f)
                        x_f = self._select_cols(x_full, wanted)
                        self._reg_a = _make_ridge(alpha=self._q1_ridge_alpha).fit(
                            x_f.iloc[mask_f], yh_f[mask_f]
                        )
                        self._reg_b = _make_ridge(alpha=self._q1_ridge_alpha).fit(
                            x_f.iloc[mask_f], ya_f[mask_f]
                        )
                        return self

                self._sigma_a = max(
                    1e-3, float(np.std(yh_tr[mask_tr] - rh_tr.predict(x_tr.iloc[mask_tr])))
                )
                self._sigma_b = max(
                    1e-3, float(np.std(ya_tr[mask_tr] - ra_tr.predict(x_tr.iloc[mask_tr])))
                )
                self._reg_a = rh_tr
                self._reg_b = ra_tr
                self._cal = ProbabilityCalibrator(method="platt").fit(
                    self._raw_joint_q1(x_c), y_cal
                )
                return self

        # Fixed 50/50 calibrated LR + shallow LGBM (no cal_idx grid-search double-dipping)
        self._mode = "fixed_ensemble"
        wanted = self._feature_subsets.get(self.prop_id, PROP_FEATURE_SUBSETS[self.prop_id])
        x_tr = self._select_cols(x_train, wanted)
        x_c = self._select_cols(x_cal, wanted)
        self._lr = _make_lr(alpha=20.0)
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
            random_state=self.random_state,
            n_jobs=4,
            verbose=-1,
        )
        self._lr.fit(x_tr, y_train)
        self._lgbm.fit(x_tr, y_train)
        self._cal = ProbabilityCalibrator(method="platt").fit(
            self._lr.predict_proba(x_c)[:, 1], y_cal
        )
        self._cal_b = ProbabilityCalibrator(method="platt").fit(
            self._lgbm.predict_proba(x_c)[:, 1], y_cal
        )
        return self

    def _raw_joint_q1(self, x_sel: pd.DataFrame) -> np.ndarray:
        assert self._reg_a is not None and self._reg_b is not None
        p_h = 1.0 - norm.cdf((self._thresh - self._reg_a.predict(x_sel)) / self._sigma_a)
        p_a = 1.0 - norm.cdf((self._thresh - self._reg_b.predict(x_sel)) / self._sigma_b)
        return p_h * p_a

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        if self._mode == "lr_only" and self._lr is not None and self._cal is not None:
            if self._use_home_spread_guard:
                x_in = _resolve_home_spread_frame(x)
                if x_in["market_home_spread"].isna().any():
                    logger.warning(
                        "NaN remains in market_home_spread after Elo fallback during HOME_WIN"
                    )
                raw = self._lr.predict_proba(x_in)[:, 1]
            else:
                raw = self._lr.predict_proba(x[self._cols])[:, 1]
            return self._cal.transform(raw)
        if self._mode == "margin_native" and self._reg_a is not None and self._lr is not None:
            z = (self._thresh - self._reg_a.predict(x[self._cols])) / self._sigma_a
            p_cdf = 1.0 - norm.cdf(z)
            p_lr = self._lr.predict_proba(x[self._cols])[:, 1]
            raw = np.clip(0.65 * p_cdf + 0.35 * p_lr, 0.01, 0.99)
            return self._cal.transform(raw) if self._cal is not None else raw
        if (
            self._mode == "joint_q1_cdf"
            and self._reg_a is not None
            and self._reg_b is not None
            and self._cal is not None
        ):
            raw = self._raw_joint_q1(x[self._cols])
            return self._cal.transform(raw)
        if (
            self._mode == "fixed_ensemble"
            and self._lr is not None
            and self._lgbm is not None
            and self._cal is not None
            and self._cal_b is not None
        ):
            p_lr = self._cal.transform(self._lr.predict_proba(x[self._cols])[:, 1])
            p_lgb = self._cal_b.transform(self._lgbm.predict_proba(x[self._cols])[:, 1])
            return np.clip(0.5 * p_lr + 0.5 * p_lgb, 0.01, 0.99)
        return self._delegate.predict_proba(x)

    def predict_ints(self, x: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(x)
        return np.array([to_probability_int(float(p)) for p in probs], dtype=np.int64)
