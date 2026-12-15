"""Milestone 5 prop-specific models with Brier-optimal calibration & distributional modeling."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import multivariate_normal, norm
from scipy.stats import t as student_t
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from nba_forecast.calibration import CalibrationMethod, ProbabilityCalibrator
from nba_forecast.contracts import PropId, to_probability_int
from nba_forecast.models.m3_models import (
    _MARGIN_TARGETS,
    _make_lr,
    _make_ridge,
    _resolve_home_spread_frame,
)
from nba_forecast.models.m4_models import M4_FEATURE_SUBSETS
from nba_forecast.models.prop_models import PROP_FEATURE_SUBSETS

logger = logging.getLogger(__name__)

# Pruned / de-collinearized feature subsets for M5 (preserving M4 subsets intact elsewhere)
M5_FEATURE_SUBSETS: dict[PropId, tuple[str, ...]] = dict(M4_FEATURE_SUBSETS)
M5_FEATURE_SUBSETS[PropId.TWO_PLUS_DOUBLE_DOUBLES] = M4_FEATURE_SUBSETS[
    PropId.TWO_PLUS_DOUBLE_DOUBLES
] + (
    "dnp_pb_2plus_dd",
    "dnp_sum_p_dd",
)
M5_FEATURE_SUBSETS[PropId.ANY_PLAYER_30_PLUS_PTS] = tuple(
    c
    for c in M4_FEATURE_SUBSETS[PropId.ANY_PLAYER_30_PLUS_PTS]
    if c not in {"pb_prob_any_30_pts", "home_is_b2b", "away_is_b2b"}
)
M5_FEATURE_SUBSETS[PropId.ANY_PLAYER_5_PLUS_3PM] = tuple(
    c
    for c in M4_FEATURE_SUBSETS[PropId.ANY_PLAYER_5_PLUS_3PM]
    if c not in {"pb_prob_any_5_3pm", "top2_3pa_sum"}
)
M5_FEATURE_SUBSETS[PropId.LOSING_TEAM_PLAYER_25_PLUS_PTS] = tuple(
    c
    for c in M4_FEATURE_SUBSETS[PropId.LOSING_TEAM_PLAYER_25_PLUS_PTS]
    if c != "pb_expected_losing_25"
)

# Per-prop continuous margin hyperparameters: (ridge_alpha, student_t_df, w_lgbm_reg, hetero_col)
_M5_MARGIN_CONFIG: dict[PropId, tuple[float, float | None, float, str | None]] = {
    PropId.HOME_MORE_TURNOVERS: (500.0, 10.0, 0.0, None),
    PropId.HOME_MORE_PERSONAL_FOULS: (200.0, 10.0, 0.0, None),
    PropId.HOME_BENCH_OUTSCORES_AWAY: (300.0, None, 0.25, "market_abs_spread"),
}


def _chronological_oof_blocks(
    n_total: int,
    cal_len: int,
    n_blocks: int = 3,
    min_train: int = 600,
) -> list[tuple[int, int]]:
    """Return strictly causal expanding-window (val_start, val_end) slices inside [0, n_total)."""
    block_size = min(cal_len, max(300, n_total // (n_blocks + 2)))
    blocks: list[tuple[int, int]] = []
    for b_idx in range(n_blocks, 0, -1):
        val_end = n_total - (b_idx - 1) * block_size
        val_start = val_end - block_size
        if val_start >= min_train and val_end > val_start:
            blocks.append((val_start, val_end))
    return blocks


def _make_spread_spline_lr(
    *, n_knots: int, degree: int, alpha: float = 20.0
) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("spline", SplineTransformer(n_knots=n_knots, degree=degree, include_bias=False)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(alpha=alpha, max_iter=1000, solver="lbfgs")),
        ]
    )


def _make_bench_lgbm_reg(random_state: int, n_jobs: int = 1) -> LGBMRegressor:
    return LGBMRegressor(
        max_depth=2,
        num_leaves=4,
        min_child_samples=100,
        learning_rate=0.025,
        n_estimators=150,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=25.0,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=-1,
    )


class M5PropModel:
    """Milestone 5 per-prop probability model.

    Key upgrades over M4 (all strictly causal inside each chronological fold):
    - ``HOME_WIN``: 50/50 blend of linear + cubic-spline logistic regression on resolved
      market spread (with Elo fallback), capturing tail curvature and lowering ECE.
    - ``BOTH_LEAD_Q4``: 50/50 blend of de-shrunk ``LR(alpha=10)`` on Q4 features and
      quadratic-spline ``LR(alpha=20)`` on ``market_abs_spread``, fixing severe
      under-dispersion.
    - ``BOTH_SCORE_25_Q1``: Exact Bivariate Normal CDF using causally estimated Q1
      residual correlation ``rho`` (capturing shared pace/whistle covariance), calibrated
      with Brier-optimal regularized ``brier_platt`` and blended 75/25 with calibrated
      direct ``LR(alpha=100)``.
    - ``HOME_MORE_TURNOVERS`` & ``HOME_MORE_PERSONAL_FOULS``: Pure continuous Ridge
      margin model with nested chronological OOF residual scale and Student-t(df=10) CDF.
    - ``HOME_BENCH_OUTSCORES_AWAY``: 75% Ridge + 25% shallow ``LGBMRegressor`` on
      continuous bench margin with nested chronological OOF heteroscedastic variance
      conditioned on ``market_abs_spread``.
    - 4 player-counting props (``TWO_PLUS_DOUBLE_DOUBLES``, ``ANY_PLAYER_30_PLUS_PTS``,
      ``ANY_PLAYER_5_PLUS_3PM``, ``LOSING_TEAM_PLAYER_25_PLUS_PTS``): 75% LR + 25%
      shallow LGBM with single post-blend Brier-optimal regularized calibration
      (``brier_platt`` default; ``beta`` optional) and de-collinearized feature subsets.
    """

    name = "m5_prop_model"

    def __init__(
        self,
        prop_id: PropId,
        random_state: int = 42,
        *,
        player_cal_method: CalibrationMethod = "brier_platt",
        cal_reg_strength: float = 5.0,
        n_jobs: int = 1,
    ) -> None:
        self.prop_id = prop_id
        self.random_state = random_state
        self.player_cal_method: CalibrationMethod = player_cal_method
        self.cal_reg_strength = cal_reg_strength
        self.n_jobs = n_jobs

        self._mode = "player_ensemble"
        self._cols: list[str] = []
        self._use_home_spread_guard = False

        # Base learners
        self._lr: Pipeline | None = None
        self._spline_lr: Pipeline | None = None
        self._lgbm_cls: LGBMClassifier | None = None
        self._reg_a: Pipeline | None = None
        self._reg_b: Pipeline | None = None
        self._lgbm_reg: LGBMRegressor | None = None

        # Distributional / calibration parameters (strictly causal)
        self._sigma_a = 1.0
        self._sigma_b = 1.0
        self._scale = 1.0
        self._rho = 0.0
        self._t_df: float | None = None
        self._thresh = 0.5
        self._w_lgbm_reg = 0.0
        self._hetero_col: str | None = None
        self._hetero_coef: tuple[np.ndarray, float] | None = None
        self._cal: ProbabilityCalibrator | None = None
        self._cal_b: ProbabilityCalibrator | None = None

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
    ) -> M5PropModel:
        return self.fit_with_aux(x_train, y_train, x_cal, y_cal)

    def fit_with_aux(
        self,
        x_train: pd.DataFrame,
        y_train: np.ndarray,
        x_cal: pd.DataFrame,
        y_cal: np.ndarray,
        aux_train: pd.DataFrame | None = None,
        aux_cal: pd.DataFrame | None = None,
    ) -> M5PropModel:
        x_full = pd.concat([x_train, x_cal], ignore_index=True)
        y_full = np.concatenate([y_train, y_cal])

        # 1. HOME_WIN: Linear + cubic-spline spread logistic blend
        if self.prop_id == PropId.HOME_WIN and "market_home_spread" in x_train.columns:
            spread_full = _resolve_home_spread_frame(x_full)
            vals = spread_full["market_home_spread"].to_numpy(dtype=np.float64)
            mask = np.isfinite(vals)
            if (
                int(mask.sum()) >= 50
                and float(np.std(vals[mask])) > 1e-9
                and len(np.unique(y_full[mask])) >= 2
            ):
                self._mode = "home_win_spline"
                self._use_home_spread_guard = True
                self._cols = ["market_home_spread"]
                self._lr = Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("clf", LogisticRegression(alpha=1.0, max_iter=1000, solver="lbfgs")),
                    ]
                ).fit(spread_full.iloc[mask], y_full[mask])
                self._spline_lr = _make_spread_spline_lr(
                    n_knots=5, degree=3, alpha=20.0
                ).fit(spread_full.iloc[mask], y_full[mask])
                return self

        # 2. BOTH_LEAD_Q4: De-shrunk LR(alpha=10) + quadratic spline on market_abs_spread
        if self.prop_id == PropId.BOTH_LEAD_Q4:
            self._mode = "q4_spline_blend"
            wanted = M5_FEATURE_SUBSETS[PropId.BOTH_LEAD_Q4]
            x_f = self._select_cols(x_full, wanted)
            self._lr = _make_lr(alpha=10.0).fit(x_f, y_full)
            if "market_abs_spread" in x_full.columns:
                abs_sp = pd.to_numeric(x_full["market_abs_spread"], errors="coerce")
                if int(abs_sp.notna().sum()) >= 50 and float(abs_sp.std()) > 1e-9:
                    self._spline_lr = _make_spread_spline_lr(
                        n_knots=4, degree=2, alpha=20.0
                    ).fit(x_full[["market_abs_spread"]], y_full)
            return self

        # 3. Margin props: Turnovers, Fouls, Bench
        if self.prop_id in _MARGIN_TARGETS and aux_train is not None:
            col_a, col_b, thresh, _ = _MARGIN_TARGETS[self.prop_id]
            if col_a in aux_train.columns and col_b in aux_train.columns:
                y_tr = (aux_train[col_a] - aux_train[col_b]).to_numpy(dtype=np.float64)
                mask_tr = np.isfinite(y_tr)
                if int(mask_tr.sum()) >= 50:
                    self._fit_margin_prop(
                        x_train,
                        x_cal,
                        x_full,
                        aux_train,
                        aux_cal,
                        col_a,
                        col_b,
                        thresh,
                    )
                    return self

        # 4. BOTH_SCORE_25_Q1: Bivariate Normal CDF + brier_platt + 25% calibrated LR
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
                self._fit_q1_bivariate(
                    x_train, y_train, x_cal, y_cal, x_full, y_full, aux_train, aux_cal
                )
                return self

        # 5. Player-counting props (and fallback when aux targets are unavailable)
        self._mode = "player_ensemble"
        wanted = M5_FEATURE_SUBSETS.get(self.prop_id, PROP_FEATURE_SUBSETS[self.prop_id])
        x_tr = self._select_cols(x_train, wanted)
        x_c = self._select_cols(x_cal, wanted)

        self._lr = _make_lr(alpha=20.0).fit(x_tr, y_train)
        self._lgbm_cls = LGBMClassifier(
            max_depth=2,
            num_leaves=4,
            min_child_samples=min(80, max(10, len(y_train) // 4)),
            learning_rate=0.03,
            n_estimators=150,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=10.0,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=-1,
        ).fit(x_tr, y_train)

        raw_blend_cal = (
            0.75 * self._lr.predict_proba(x_c)[:, 1]
            + 0.25 * self._lgbm_cls.predict_proba(x_c)[:, 1]
        )
        self._cal = ProbabilityCalibrator(
            method=self.player_cal_method, reg_strength=self.cal_reg_strength
        ).fit(raw_blend_cal, y_cal)
        return self

    def _fit_margin_prop(
        self,
        x_train: pd.DataFrame,
        x_cal: pd.DataFrame,
        x_full: pd.DataFrame,
        aux_train: pd.DataFrame,
        aux_cal: pd.DataFrame | None,
        col_a: str,
        col_b: str,
        thresh: float,
    ) -> None:
        ridge_alpha, t_df, w_lgb_reg, hetero_col = _M5_MARGIN_CONFIG[self.prop_id]
        self._mode = "margin_distributional"
        self._thresh = thresh
        self._t_df = t_df
        self._w_lgbm_reg = w_lgb_reg
        self._hetero_col = hetero_col if (hetero_col and hetero_col in x_full.columns) else None

        wanted = M5_FEATURE_SUBSETS[self.prop_id]
        x_tr = self._select_cols(x_train, wanted)
        x_c = self._select_cols(x_cal, wanted)
        x_f = self._select_cols(x_full, wanted)

        y_tr = (aux_train[col_a] - aux_train[col_b]).to_numpy(dtype=np.float64)
        has_cal_aux = (
            aux_cal is not None and col_a in aux_cal.columns and col_b in aux_cal.columns
        )

        def _fit_pair(
            x_in: pd.DataFrame, y_in: np.ndarray
        ) -> tuple[Pipeline, LGBMRegressor | None]:
            reg = _make_ridge(alpha=ridge_alpha).fit(x_in, y_in)
            lgb = (
                _make_bench_lgbm_reg(self.random_state, n_jobs=self.n_jobs).fit(x_in, y_in)
                if w_lgb_reg > 0.0
                else None
            )
            return reg, lgb

        def _predict_pair(
            reg: Pipeline, lgb: LGBMRegressor | None, x_in: pd.DataFrame
        ) -> np.ndarray:
            pred = reg.predict(x_in)
            if lgb is not None:
                return (1.0 - w_lgb_reg) * pred + w_lgb_reg * lgb.predict(x_in)
            return pred

        # Compute strictly causal out-of-sample residuals
        resid: np.ndarray
        het_vals: np.ndarray | None = None
        if has_cal_aux:
            assert aux_cal is not None
            aux_full = pd.concat([aux_train, aux_cal], ignore_index=True)
            y_f = (aux_full[col_a] - aux_full[col_b]).to_numpy(dtype=np.float64)
            y_c = (aux_cal[col_a] - aux_cal[col_b]).to_numpy(dtype=np.float64)
            mask_c = np.isfinite(y_c)

            blocks = _chronological_oof_blocks(len(y_f), len(y_c), n_blocks=3, min_train=600)
            if blocks and int(mask_c.sum()) >= 30:
                oof_mu_list: list[np.ndarray] = []
                oof_y_list: list[np.ndarray] = []
                oof_het_list: list[np.ndarray] = []
                for val_start, val_end in blocks:
                    y_sub = y_f[:val_start]
                    m_sub = np.isfinite(y_sub)
                    if int(m_sub.sum()) < 50:
                        continue
                    r_b, l_b = _fit_pair(x_f.iloc[:val_start].iloc[m_sub], y_sub[m_sub])
                    oof_mu_list.append(_predict_pair(r_b, l_b, x_f.iloc[val_start:val_end]))
                    oof_y_list.append(y_f[val_start:val_end])
                    if self._hetero_col is not None:
                        oof_het_list.append(
                            pd.to_numeric(
                                x_full[self._hetero_col].iloc[val_start:val_end], errors="coerce"
                            ).to_numpy(dtype=np.float64)
                        )
                if oof_y_list:
                    oof_y = np.concatenate(oof_y_list)
                    oof_mu = np.concatenate(oof_mu_list)
                    m_oof = np.isfinite(oof_y)
                    if int(m_oof.sum()) >= 30:
                        resid = oof_y[m_oof] - oof_mu[m_oof]
                        if self._hetero_col is not None and oof_het_list:
                            het_vals = np.concatenate(oof_het_list)[m_oof]
                        m_f = np.isfinite(y_f)
                        self._reg_a, self._lgbm_reg = _fit_pair(x_f.iloc[m_f], y_f[m_f])
                        self._finalize_margin_scale(resid, het_vals=het_vals)
                        return
            if int(mask_c.sum()) >= 30:
                m_tr = np.isfinite(y_tr)
                r_tr, l_tr = _fit_pair(x_tr.iloc[m_tr], y_tr[m_tr])
                resid = y_c[mask_c] - _predict_pair(r_tr, l_tr, x_c.iloc[mask_c])
                if self._hetero_col is not None:
                    het_vals = pd.to_numeric(
                        x_cal[self._hetero_col].iloc[mask_c], errors="coerce"
                    ).to_numpy(dtype=np.float64)
                m_f = np.isfinite(y_f)
                self._reg_a, self._lgbm_reg = _fit_pair(x_f.iloc[m_f], y_f[m_f])
                self._finalize_margin_scale(resid, het_vals=het_vals)
                return

            m_tr = np.isfinite(y_tr)
            r_tr, l_tr = _fit_pair(x_tr.iloc[m_tr], y_tr[m_tr])
            resid = y_tr[m_tr] - _predict_pair(r_tr, l_tr, x_tr.iloc[m_tr])
            self._reg_a, self._lgbm_reg = r_tr, l_tr
            self._finalize_margin_scale(resid, het_vals=None)
            return

        # Fallback when aux_cal is not provided
        m_tr = np.isfinite(y_tr)
        r_tr, l_tr = _fit_pair(x_tr.iloc[m_tr], y_tr[m_tr])
        resid = y_tr[m_tr] - _predict_pair(r_tr, l_tr, x_tr.iloc[m_tr])
        self._reg_a, self._lgbm_reg = r_tr, l_tr
        self._finalize_margin_scale(resid, het_vals=None)

    def _finalize_margin_scale(
        self, resid: np.ndarray, *, het_vals: np.ndarray | None
    ) -> None:
        self._sigma_a = max(1e-3, float(np.std(resid)))
        if self._t_df is not None and self._t_df > 2.0:
            self._scale = self._sigma_a * float(np.sqrt((self._t_df - 2.0) / self._t_df))
        else:
            self._scale = self._sigma_a

        if self._hetero_col is not None and het_vals is not None:
            valid = np.isfinite(het_vals)
            if int(valid.sum()) >= 50 and float(np.std(het_vals[valid])) > 1e-9:
                hv = het_vals[valid]
                hv_mean = float(np.mean(hv))
                x_var = np.column_stack([np.ones_like(hv), hv - hv_mean])
                coef, _, _, _ = np.linalg.lstsq(x_var, resid[valid] ** 2, rcond=None)
                self._hetero_coef = (coef.astype(np.float64), hv_mean)

    def _fit_q1_bivariate(
        self,
        x_train: pd.DataFrame,
        y_train: np.ndarray,
        x_cal: pd.DataFrame,
        y_cal: np.ndarray,
        x_full: pd.DataFrame,
        y_full: np.ndarray,
        aux_train: pd.DataFrame,
        aux_cal: pd.DataFrame | None,
    ) -> None:
        self._mode = "joint_q1_bivariate"
        self._thresh = 24.5
        wanted = M5_FEATURE_SUBSETS[PropId.BOTH_SCORE_25_Q1]
        x_tr = self._select_cols(x_train, wanted)
        x_c = self._select_cols(x_cal, wanted)
        x_f = self._select_cols(x_full, wanted)

        yh_tr = aux_train["home_q1_pts"].to_numpy(dtype=np.float64)
        ya_tr = aux_train["away_q1_pts"].to_numpy(dtype=np.float64)
        mask_tr = np.isfinite(yh_tr) & np.isfinite(ya_tr)

        rh_tr = _make_ridge(alpha=500.0).fit(x_tr.iloc[mask_tr], yh_tr[mask_tr])
        ra_tr = _make_ridge(alpha=500.0).fit(x_tr.iloc[mask_tr], ya_tr[mask_tr])
        lr_tr = _make_lr(alpha=100.0).fit(x_tr, y_train)

        has_cal_aux = (
            aux_cal is not None
            and "home_q1_pts" in aux_cal.columns
            and "away_q1_pts" in aux_cal.columns
        )
        if has_cal_aux:
            assert aux_cal is not None
            yh_c = aux_cal["home_q1_pts"].to_numpy(dtype=np.float64)
            ya_c = aux_cal["away_q1_pts"].to_numpy(dtype=np.float64)
            mask_c = np.isfinite(yh_c) & np.isfinite(ya_c)
            if int(mask_c.sum()) >= 30:
                pred_h_c = rh_tr.predict(x_c)
                pred_a_c = ra_tr.predict(x_c)
                res_h = yh_c[mask_c] - pred_h_c[mask_c]
                res_a = ya_c[mask_c] - pred_a_c[mask_c]
                self._sigma_a = max(1e-3, float(np.std(res_h)))
                self._sigma_b = max(1e-3, float(np.std(res_a)))
                if float(np.std(res_h)) > 1e-9 and float(np.std(res_a)) > 1e-9:
                    self._rho = float(np.clip(np.corrcoef(res_h, res_a)[0, 1], -0.8, 0.8))
                else:
                    self._rho = 0.0

                p_bv_c = self._bivariate_q1_probs(pred_h_c, pred_a_c)
                self._cal = ProbabilityCalibrator(
                    method="brier_platt", reg_strength=self.cal_reg_strength
                ).fit(p_bv_c, y_cal)
                self._cal_b = ProbabilityCalibrator(
                    method="brier_platt", reg_strength=self.cal_reg_strength
                ).fit(lr_tr.predict_proba(x_c)[:, 1], y_cal)

                aux_full = pd.concat([aux_train, aux_cal], ignore_index=True)
                yh_f = aux_full["home_q1_pts"].to_numpy(dtype=np.float64)
                ya_f = aux_full["away_q1_pts"].to_numpy(dtype=np.float64)
                mask_f = np.isfinite(yh_f) & np.isfinite(ya_f)
                self._reg_a = _make_ridge(alpha=500.0).fit(x_f.iloc[mask_f], yh_f[mask_f])
                self._reg_b = _make_ridge(alpha=500.0).fit(x_f.iloc[mask_f], ya_f[mask_f])
                self._lr = _make_lr(alpha=100.0).fit(x_f, y_full)
                return

        # Fallback when aux_cal is absent or has < 30 finite rows
        res_h = yh_tr[mask_tr] - rh_tr.predict(x_tr.iloc[mask_tr])
        res_a = ya_tr[mask_tr] - ra_tr.predict(x_tr.iloc[mask_tr])
        self._sigma_a = max(1e-3, float(np.std(res_h)))
        self._sigma_b = max(1e-3, float(np.std(res_a)))
        if float(np.std(res_h)) > 1e-9 and float(np.std(res_a)) > 1e-9:
            self._rho = float(np.clip(np.corrcoef(res_h, res_a)[0, 1], -0.8, 0.8))
        else:
            self._rho = 0.0
        self._reg_a = rh_tr
        self._reg_b = ra_tr
        self._lr = lr_tr
        p_bv_c = self._bivariate_q1_probs(rh_tr.predict(x_c), ra_tr.predict(x_c))
        self._cal = ProbabilityCalibrator(
            method="brier_platt", reg_strength=self.cal_reg_strength
        ).fit(p_bv_c, y_cal)
        self._cal_b = ProbabilityCalibrator(
            method="brier_platt", reg_strength=self.cal_reg_strength
        ).fit(lr_tr.predict_proba(x_c)[:, 1], y_cal)

    def _bivariate_q1_probs(self, mu_h: np.ndarray, mu_a: np.ndarray) -> np.ndarray:
        zh = (mu_h - self._thresh) / self._sigma_a
        za = (mu_a - self._thresh) / self._sigma_b
        if abs(self._rho) < 1e-4:
            return np.clip(norm.cdf(zh) * norm.cdf(za), 1e-6, 1.0 - 1e-6)
        cov = np.array([[1.0, self._rho], [self._rho, 1.0]], dtype=np.float64)
        pts = np.column_stack([zh, za])
        probs = np.asarray(
            multivariate_normal.cdf(pts, mean=[0.0, 0.0], cov=cov), dtype=np.float64
        )
        return np.clip(probs, 1e-6, 1.0 - 1e-6)

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        if self._mode == "home_win_spline" and self._lr is not None:
            x_in = _resolve_home_spread_frame(x)
            if x_in["market_home_spread"].isna().any():
                logger.warning(
                    "NaN remains in market_home_spread after Elo fallback during HOME_WIN"
                )
            p_lr = self._lr.predict_proba(x_in)[:, 1]
            if self._spline_lr is not None:
                p_sp = self._spline_lr.predict_proba(x_in)[:, 1]
                return np.clip(0.5 * p_lr + 0.5 * p_sp, 0.01, 0.99)
            return np.clip(p_lr, 0.01, 0.99)

        if self._mode == "q4_spline_blend" and self._lr is not None:
            p_lr = self._lr.predict_proba(x[self._cols])[:, 1]
            if self._spline_lr is not None and "market_abs_spread" in x.columns:
                p_sp = self._spline_lr.predict_proba(x[["market_abs_spread"]])[:, 1]
                return np.clip(0.5 * p_lr + 0.5 * p_sp, 0.01, 0.99)
            return np.clip(p_lr, 0.01, 0.99)

        if self._mode == "margin_distributional" and self._reg_a is not None:
            xe = x[self._cols]
            mu = self._reg_a.predict(xe)
            if self._lgbm_reg is not None and self._w_lgbm_reg > 0.0:
                mu = (1.0 - self._w_lgbm_reg) * mu + self._w_lgbm_reg * self._lgbm_reg.predict(xe)

            if (
                self._hetero_col is not None
                and self._hetero_coef is not None
                and self._hetero_col in x.columns
            ):
                coef, hv_mean = self._hetero_coef
                hv = (
                    pd.to_numeric(x[self._hetero_col], errors="coerce")
                    .fillna(hv_mean)
                    .to_numpy(dtype=np.float64)
                )
                var = np.maximum((0.5 * self._sigma_a) ** 2, coef[0] + coef[1] * (hv - hv_mean))
                scale: float | np.ndarray = np.sqrt(var)
            else:
                scale = self._scale

            z = (self._thresh - mu) / scale
            if self._t_df is not None:
                p_cdf = 1.0 - student_t.cdf(z, df=self._t_df)
            else:
                p_cdf = 1.0 - norm.cdf(z)
            return np.clip(p_cdf, 0.01, 0.99)

        if (
            self._mode == "joint_q1_bivariate"
            and self._reg_a is not None
            and self._reg_b is not None
            and self._lr is not None
            and self._cal is not None
            and self._cal_b is not None
        ):
            xe = x[self._cols]
            p_bv = self._cal.transform(
                self._bivariate_q1_probs(self._reg_a.predict(xe), self._reg_b.predict(xe))
            )
            p_lr = self._cal_b.transform(self._lr.predict_proba(xe)[:, 1])
            return np.clip(0.75 * p_bv + 0.25 * p_lr, 0.01, 0.99)

        assert self._lr is not None and self._lgbm_cls is not None and self._cal is not None
        xe = x[self._cols]
        raw_blend = (
            0.75 * self._lr.predict_proba(xe)[:, 1]
            + 0.25 * self._lgbm_cls.predict_proba(xe)[:, 1]
        )
        return self._cal.transform(raw_blend)

    def predict_ints(self, x: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(x)
        return np.array([to_probability_int(float(p)) for p in probs], dtype=np.int64)
