"""Post-hoc probability calibration and integer [1, 99] conversion."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from nba_forecast.contracts import to_probability_int

CalibrationMethod = Literal[
    "platt", "brier_platt", "beta", "temperature", "isotonic", "identity"
]


def _safe_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(probs, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


class ProbabilityCalibrator:
    """Fits strictly causal post-hoc calibration on a chronological calibration slice.

    Supported methods:
    - ``platt``: L2-regularized logistic regression on log-odds (M1–M4 baseline).
    - ``brier_platt``: Brier-minimizing 2-parameter logit scaling
      ``sigmoid(a * logit(p) + b)`` with L2 shrinkage toward identity ``(a=1, b=0)``.
    - ``beta``: Brier-minimizing 3-parameter Beta calibration
      ``sigmoid(a * log(p) - b * log(1 - p) + c)`` shrunk toward ``(a=1, b=1, c=0)``.
    - ``temperature``: 1-parameter Brier-minimizing logit scaling
      ``sigmoid(a * logit(p))`` shrunk toward ``a=1``.
    - ``isotonic``: Non-parametric monotonic regression clamped to ``[0.01, 0.99]``.
    - ``identity``: Pass-through clamped to ``[0.01, 0.99]``.
    """

    def __init__(
        self,
        method: CalibrationMethod = "platt",
        *,
        reg_strength: float = 5.0,
    ) -> None:
        self.method: CalibrationMethod = method
        self.reg_strength: float = float(reg_strength)
        self._platt: LogisticRegression | None = None
        self._iso: IsotonicRegression | None = None
        self._params: np.ndarray | None = None

    def fit(
        self,
        raw_probs: np.ndarray,
        y_true: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
    ) -> ProbabilityCalibrator:
        probs = np.asarray(raw_probs, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.int64)
        if len(probs) != len(y) or len(probs) == 0:
            raise ValueError("Calibration inputs must be non-empty and same length")
        if self.method == "identity" or len(np.unique(y)) < 2:
            return self
        if self.method == "platt":
            logits = _safe_logit(probs).reshape(-1, 1)
            lr = LogisticRegression(alpha=1.0, solver="lbfgs")
            if sample_weight is not None:
                lr.fit(logits, y, sample_weight=sample_weight)
            else:
                lr.fit(logits, y)
            self._platt = lr
            return self
        if self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
            if sample_weight is not None:
                iso.fit(probs, y, sample_weight=sample_weight)
            else:
                iso.fit(probs, y)
            self._iso = iso
            return self

        yf = y.astype(np.float64)
        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64)
            w_mean = float(np.mean(w))
            w = w / w_mean if w_mean > 0.0 else np.ones_like(yf)
        else:
            w = np.ones_like(yf)
        reg = self.reg_strength * 1e-3

        if self.method == "brier_platt":
            logits = _safe_logit(probs)

            def _obj_bp(params: np.ndarray) -> float:
                a, b = float(params[0]), float(params[1])
                pred = expit(a * logits + b)
                loss = float(np.mean(w * (yf - pred) ** 2))
                return loss + reg * ((a - 1.0) ** 2 + b * b)

            res = minimize(
                _obj_bp,
                np.array([1.0, 0.0], dtype=np.float64),
                bounds=[(0.2, 2.5), (-1.5, 1.5)],
                method="L-BFGS-B",
            )
            self._params = np.asarray(res.x, dtype=np.float64)
            return self

        if self.method == "beta":
            clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
            log_p = np.log(clipped)
            log_1mp = np.log(1.0 - clipped)

            def _obj_beta(params: np.ndarray) -> float:
                a, b, c = float(params[0]), float(params[1]), float(params[2])
                pred = expit(a * log_p - b * log_1mp + c)
                loss = float(np.mean(w * (yf - pred) ** 2))
                return loss + reg * ((a - 1.0) ** 2 + (b - 1.0) ** 2 + c * c)

            res = minimize(
                _obj_beta,
                np.array([1.0, 1.0, 0.0], dtype=np.float64),
                bounds=[(0.0, 2.5), (0.0, 2.5), (-1.5, 1.5)],
                method="L-BFGS-B",
            )
            self._params = np.asarray(res.x, dtype=np.float64)
            return self

        if self.method == "temperature":
            logits = _safe_logit(probs)

            def _obj_temp(params: np.ndarray) -> float:
                a = float(params[0])
                pred = expit(a * logits)
                loss = float(np.mean(w * (yf - pred) ** 2))
                return loss + reg * ((a - 1.0) ** 2)

            res = minimize(
                _obj_temp,
                np.array([1.0], dtype=np.float64),
                bounds=[(0.2, 2.5)],
                method="L-BFGS-B",
            )
            self._params = np.asarray(res.x, dtype=np.float64)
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
        if self.method == "brier_platt" and self._params is not None:
            a, b = float(self._params[0]), float(self._params[1])
            cal = expit(a * _safe_logit(probs) + b)
            return np.clip(cal, 0.01, 0.99)
        if self.method == "beta" and self._params is not None:
            a, b, c = float(self._params[0]), float(self._params[1]), float(self._params[2])
            clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
            cal = expit(a * np.log(clipped) - b * np.log(1.0 - clipped) + c)
            return np.clip(cal, 0.01, 0.99)
        if self.method == "temperature" and self._params is not None:
            a = float(self._params[0])
            cal = expit(a * _safe_logit(probs))
            return np.clip(cal, 0.01, 0.99)
        return np.clip(probs, 0.01, 0.99)

    def transform_to_ints(self, raw_probs: np.ndarray) -> np.ndarray:
        cal = self.transform(raw_probs)
        return np.array([to_probability_int(float(p)) for p in cal], dtype=np.int64)
