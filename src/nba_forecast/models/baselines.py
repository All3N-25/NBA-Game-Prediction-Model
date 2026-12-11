"""Calibrated baseline models for Schedule A 10-prop forecasting."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nba_forecast.calibration import CalibrationMethod, ProbabilityCalibrator
from nba_forecast.contracts import to_probability_int


class PropModel(Protocol):
    """Uniform single-prop binary probability model interface."""

    name: str

    def fit(
        self,
        x_train: pd.DataFrame,
        y_train: np.ndarray,
        x_cal: pd.DataFrame,
        y_cal: np.ndarray,
    ) -> PropModel: ...

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray: ...

    def predict_ints(self, x: pd.DataFrame) -> np.ndarray: ...


class ClimatologyModel:
    """Strictly causal expanding base rate with Beta(2, 2) smoothing."""

    name = "climatology"

    def __init__(self, prior_alpha: float = 2.0, prior_beta: float = 2.0) -> None:
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self._rate = 0.5

    def fit(
        self,
        x_train: pd.DataFrame,
        y_train: np.ndarray,
        x_cal: pd.DataFrame,
        y_cal: np.ndarray,
    ) -> ClimatologyModel:
        combined = np.concatenate([y_train, y_cal])
        self._rate = float(
            (combined.sum() + self.prior_alpha)
            / (len(combined) + self.prior_alpha + self.prior_beta)
        )
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        return np.full(len(x), self._rate, dtype=np.float64)

    def predict_ints(self, x: pd.DataFrame) -> np.ndarray:
        val = to_probability_int(self._rate)
        return np.full(len(x), val, dtype=np.int64)


class CalibratedLogisticModel:
    """Imputed + standardized L2 logistic regression with chronological calibration."""

    name = "calibrated_logistic"

    def __init__(
        self,
        c_reg: float = 0.2,
        cal_method: CalibrationMethod = "platt",
    ) -> None:
        self.c_reg = c_reg
        self.cal_method: CalibrationMethod = cal_method
        self._pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(alpha=1.0 / c_reg, max_iter=1000, solver="lbfgs")),
            ]
        )
        self._calibrator = ProbabilityCalibrator(method=cal_method)

    def fit(
        self,
        x_train: pd.DataFrame,
        y_train: np.ndarray,
        x_cal: pd.DataFrame,
        y_cal: np.ndarray,
    ) -> CalibratedLogisticModel:
        self._pipe.fit(x_train, y_train)
        cal_raw = self._pipe.predict_proba(x_cal)[:, 1]
        self._calibrator.fit(cal_raw, y_cal)
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        raw = self._pipe.predict_proba(x)[:, 1]
        return self._calibrator.transform(raw)

    def predict_ints(self, x: pd.DataFrame) -> np.ndarray:
        raw = self._pipe.predict_proba(x)[:, 1]
        return self._calibrator.transform_to_ints(raw)


class CalibratedLGBMModel:
    """Shallow regularized LightGBM classifier with chronological calibration."""

    name = "calibrated_lgbm"

    def __init__(self, cal_method: CalibrationMethod = "platt", random_state: int = 42) -> None:
        self.cal_method: CalibrationMethod = cal_method
        self.random_state = random_state
        self._clf = LGBMClassifier(
            max_depth=3,
            num_leaves=7,
            min_child_samples=50,
            learning_rate=0.03,
            n_estimators=200,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=random_state,
            n_jobs=4,
            verbose=-1,
        )
        self._calibrator = ProbabilityCalibrator(method=cal_method)

    def fit(
        self,
        x_train: pd.DataFrame,
        y_train: np.ndarray,
        x_cal: pd.DataFrame,
        y_cal: np.ndarray,
    ) -> CalibratedLGBMModel:
        self._clf.fit(x_train, y_train)
        cal_raw = self._clf.predict_proba(x_cal)[:, 1]
        self._calibrator.fit(cal_raw, y_cal)
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        raw = self._clf.predict_proba(x)[:, 1]
        return self._calibrator.transform(raw)

    def predict_ints(self, x: pd.DataFrame) -> np.ndarray:
        raw = self._clf.predict_proba(x)[:, 1]
        return self._calibrator.transform_to_ints(raw)
