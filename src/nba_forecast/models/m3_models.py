"""Milestone 3 prop-specific models with M2 fallback preservation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nba_forecast.calibration import ProbabilityCalibrator
from nba_forecast.contracts import PropId, to_probability_int
from nba_forecast.models.prop_models import PROP_FEATURE_SUBSETS, PropSpecificEnsembleModel


class M3PropModel:
    """Milestone 3 per-prop probability model."""

    name = "m3_prop_model"

    def __init__(self, prop_id: PropId, random_state: int = 42) -> None:
        self.prop_id = prop_id
        self.random_state = random_state
        self._mode = "delegate"
        self._delegate = PropSpecificEnsembleModel(prop_id=prop_id, random_state=random_state)
        self._lr: Pipeline | None = None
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
        del aux_train, aux_cal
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

        self._mode = "delegate"
        self._delegate.fit(x_train, y_train, x_cal, y_cal)
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        if self._mode == "lr_only" and self._lr is not None and self._cal is not None:
            raw = self._lr.predict_proba(x[self._cols])[:, 1]
            return self._cal.transform(raw)
        return self._delegate.predict_proba(x)

    def predict_ints(self, x: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(x)
        return np.array([to_probability_int(float(p)) for p in probs], dtype=np.int64)
