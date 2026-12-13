"""Milestone 3 prop-specific models with M2 fallback preservation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_forecast.contracts import PropId
from nba_forecast.models.prop_models import PropSpecificEnsembleModel


class M3PropModel:
    """Milestone 3 per-prop probability model (starts at M2 baseline for hillclimb)."""

    name = "m3_prop_model"

    def __init__(self, prop_id: PropId, random_state: int = 42) -> None:
        self.prop_id = prop_id
        self.random_state = random_state
        self._delegate = PropSpecificEnsembleModel(prop_id=prop_id, random_state=random_state)

    def fit(
        self,
        x_train: pd.DataFrame,
        y_train: np.ndarray,
        x_cal: pd.DataFrame,
        y_cal: np.ndarray,
    ) -> M3PropModel:
        self._delegate.fit(x_train, y_train, x_cal, y_cal)
        return self

    def fit_with_aux(
        self,
        x_train: pd.DataFrame,
        y_train: np.ndarray,
        x_cal: pd.DataFrame,
        y_cal: np.ndarray,
        aux_train: pd.DataFrame | None = None,
        aux_cal: pd.DataFrame | None = None,
    ) -> M3PropModel:
        return self.fit(x_train, y_train, x_cal, y_cal)

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        return self._delegate.predict_proba(x)

    def predict_ints(self, x: pd.DataFrame) -> np.ndarray:
        return self._delegate.predict_ints(x)
