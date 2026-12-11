"""Post-hoc probability calibration and integer [1, 99] conversion."""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from nba_forecast.contracts import to_probability_int

CalibrationMethod = Literal["platt", "isotonic", "identity"]


def _safe_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(probs, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


class ProbabilityCalibrator:
    """Fits post-hoc calibration on a chronological calibration slice."""

    def __init__(self, method: CalibrationMethod = "platt") -> None:
        self.method: CalibrationMethod = method
        self._platt: LogisticRegression | None = None
        self._iso: IsotonicRegression | None = None

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> ProbabilityCalibrator:
        probs = np.asarray(raw_probs, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.int64)
        if len(probs) != len(y) or len(probs) == 0:
            raise ValueError("Calibration inputs must be non-empty and same length")
        if self.method == "identity" or len(np.unique(y)) < 2:
            return self
        if self.method == "platt":
            logits = _safe_logit(probs).reshape(-1, 1)
            lr = LogisticRegression(alpha=1.0, solver="lbfgs")
            lr.fit(logits, y)
            self._platt = lr
            return self
        if self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
            iso.fit(probs, y)
            self._iso = iso
            return self
        raise ValueError(f"Unknown calibration method: {self.method}")

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        probs = np.asarray(raw_probs, dtype=np.float64)
        if self.method == "identity":
            return np.clip(probs, 0.01, 0.99)
        if self.method == "platt" and self._platt is not None:
            logits = _safe_logit(probs).reshape(-1, 1)
            cal = self._platt.predict_proba(logits)[:, 1]
            return np.clip(cal, 0.01, 0.99)
        if self.method == "isotonic" and self._iso is not None:
            cal = self._iso.transform(probs)
            return np.clip(cal, 0.01, 0.99)
        return np.clip(probs, 0.01, 0.99)

    def transform_to_ints(self, raw_probs: np.ndarray) -> np.ndarray:
        cal = self.transform(raw_probs)
        return np.array([to_probability_int(float(p)) for p in cal], dtype=np.int64)
