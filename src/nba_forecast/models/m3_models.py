"""Milestone 3 prop-specific models with M2 fallback preservation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nba_forecast.calibration import ProbabilityCalibrator
from nba_forecast.contracts import PropId, to_probability_int
from nba_forecast.models.prop_models import PROP_FEATURE_SUBSETS, PropSpecificEnsembleModel

_MARGIN_TARGETS: dict[PropId, tuple[str, str, float]] = {
    PropId.HOME_MORE_TURNOVERS: ("home_turnovers", "away_turnovers", 0.5),
    PropId.HOME_MORE_PERSONAL_FOULS: ("home_fouls", "away_fouls", 0.5),
    PropId.HOME_BENCH_OUTSCORES_AWAY: ("home_bench_pts", "away_bench_pts", 0.5),
}


def _make_ridge(alpha: float = 200.0) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=alpha)),
        ]
    )


class M3PropModel:
    """Milestone 3 per-prop probability model."""

    name = "m3_prop_model"

    def __init__(self, prop_id: PropId, random_state: int = 42) -> None:
        self.prop_id = prop_id
        self.random_state = random_state
        self._mode = "delegate"
        self._delegate = PropSpecificEnsembleModel(prop_id=prop_id, random_state=random_state)
        self._lr: Pipeline | None = None
        self._reg_a: Pipeline | None = None
        self._reg_b: Pipeline | None = None
        self._sigma_a = 1.0
        self._sigma_b = 1.0
        self._thresh = 0.5
        self._cal: ProbabilityCalibrator | None = None
        self._cols: list[str] = []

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
        del aux_cal
        if self.prop_id == PropId.HOME_WIN and "market_home_spread" in x_train.columns:
            self._mode = "lr_only"
            self._cols = ["market_home_spread"]
            self._lr = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("clf", LogisticRegression(alpha=1.0, max_iter=1000, solver="lbfgs")),
                ]
            )
            self._lr.fit(x_train[self._cols], y_train)
            self._cal = ProbabilityCalibrator(method="identity")
            return self

        if self.prop_id == PropId.BOTH_LEAD_Q4:
            self._mode = "lr_only"
            x_tr = self._select_cols(x_train, PROP_FEATURE_SUBSETS[PropId.BOTH_LEAD_Q4])
            x_c = self._select_cols(x_cal, PROP_FEATURE_SUBSETS[PropId.BOTH_LEAD_Q4])
            self._lr = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(alpha=20.0, max_iter=1000, solver="lbfgs")),
                ]
            )
            self._lr.fit(x_tr, y_train)
            self._cal = ProbabilityCalibrator(method="platt").fit(
                self._lr.predict_proba(x_c)[:, 1], y_cal
            )
            return self

        if self.prop_id in _MARGIN_TARGETS and aux_train is not None:
            col_a, col_b, thresh = _MARGIN_TARGETS[self.prop_id]
            if col_a in aux_train.columns and col_b in aux_train.columns:
                y_cont = (aux_train[col_a] - aux_train[col_b]).to_numpy(dtype=np.float64)
                mask = np.isfinite(y_cont)
                if int(mask.sum()) >= 50:
                    self._mode = "margin_cdf"
                    self._thresh = thresh
                    x_tr = self._select_cols(x_train, PROP_FEATURE_SUBSETS[self.prop_id])
                    x_c = self._select_cols(x_cal, PROP_FEATURE_SUBSETS[self.prop_id])
                    self._reg_a = _make_ridge(alpha=200.0)
                    self._reg_a.fit(x_tr.iloc[mask], y_cont[mask])
                    resid = y_cont[mask] - self._reg_a.predict(x_tr.iloc[mask])
                    self._sigma_a = max(1e-3, float(np.std(resid)))
                    raw_cal = 1.0 - norm.cdf(
                        (self._thresh - self._reg_a.predict(x_c)) / self._sigma_a
                    )
                    self._cal = ProbabilityCalibrator(method="platt").fit(raw_cal, y_cal)
                    return self

        if (
            self.prop_id == PropId.BOTH_SCORE_25_Q1
            and aux_train is not None
            and "home_q1_pts" in aux_train.columns
            and "away_q1_pts" in aux_train.columns
        ):
            yh = aux_train["home_q1_pts"].to_numpy(dtype=np.float64)
            ya = aux_train["away_q1_pts"].to_numpy(dtype=np.float64)
            mask = np.isfinite(yh) & np.isfinite(ya)
            if int(mask.sum()) >= 50:
                self._mode = "joint_q1_cdf"
                self._thresh = 24.5
                wanted = PROP_FEATURE_SUBSETS[PropId.BOTH_SCORE_25_Q1] + (
                    "market_home_spread",
                    "home_pts_for_r15",
                    "away_pts_for_r15",
                    "home_pts_against_r15",
                    "away_pts_against_r15",
                    "home_pace_proxy_r15",
                    "away_pace_proxy_r15",
                )
                wanted_dedup = tuple(dict.fromkeys(wanted))
                x_tr = self._select_cols(x_train, wanted_dedup)
                x_c = self._select_cols(x_cal, wanted_dedup)
                self._reg_a = _make_ridge(alpha=500.0)
                self._reg_b = _make_ridge(alpha=500.0)
                self._reg_a.fit(x_tr.iloc[mask], yh[mask])
                self._reg_b.fit(x_tr.iloc[mask], ya[mask])
                self._sigma_a = max(
                    1e-3, float(np.std(yh[mask] - self._reg_a.predict(x_tr.iloc[mask])))
                )
                self._sigma_b = max(
                    1e-3, float(np.std(ya[mask] - self._reg_b.predict(x_tr.iloc[mask])))
                )
                raw_cal = self._raw_joint_q1(x_c)
                self._cal = ProbabilityCalibrator(method="platt").fit(raw_cal, y_cal)
                return self

        self._mode = "delegate"
        self._delegate.fit(x_train, y_train, x_cal, y_cal)
        return self

    def _raw_joint_q1(self, x_sel: pd.DataFrame) -> np.ndarray:
        assert self._reg_a is not None and self._reg_b is not None
        p_h = 1.0 - norm.cdf((self._thresh - self._reg_a.predict(x_sel)) / self._sigma_a)
        p_a = 1.0 - norm.cdf((self._thresh - self._reg_b.predict(x_sel)) / self._sigma_b)
        return p_h * p_a

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        if self._mode == "lr_only" and self._lr is not None and self._cal is not None:
            raw = self._lr.predict_proba(x[self._cols])[:, 1]
            return self._cal.transform(raw)
        if self._mode == "margin_cdf" and self._reg_a is not None and self._cal is not None:
            z = (self._thresh - self._reg_a.predict(x[self._cols])) / self._sigma_a
            raw = 1.0 - norm.cdf(z)
            return self._cal.transform(raw)
        if (
            self._mode == "joint_q1_cdf"
            and self._reg_a is not None
            and self._reg_b is not None
            and self._cal is not None
        ):
            raw = self._raw_joint_q1(x[self._cols])
            return self._cal.transform(raw)
        return self._delegate.predict_proba(x)

    def predict_ints(self, x: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(x)
        return np.array([to_probability_int(float(p)) for p in probs], dtype=np.int64)
