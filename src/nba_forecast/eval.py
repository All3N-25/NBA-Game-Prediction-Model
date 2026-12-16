"""Strict chronological walk-forward Brier and calibration evaluation harness."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nba_forecast.contracts import ALL_PROPS, PropId
from nba_forecast.models.baselines import (
    CalibratedLGBMModel,
    ClimatologyModel,
    PropModel,
)
from nba_forecast.models.m3_models import M3PropModel
from nba_forecast.models.m4_models import M4PropModel
from nba_forecast.models.m5_models import M5PropModel
from nba_forecast.models.prop_models import PropSpecificEnsembleModel

AUX_GAME_COLUMNS: tuple[str, ...] = (
    "home_turnovers",
    "away_turnovers",
    "home_fouls",
    "away_fouls",
    "home_bench_pts",
    "away_bench_pts",
    "home_q1_pts",
    "away_q1_pts",
    "q3_abs_margin",
    "home_score",
    "away_score",
)


class RecentClimatologyModel:
    """Strictly causal recent-window base rate using only the calibration slice."""

    name = "recent_400_clim"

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
    ) -> RecentClimatologyModel:
        del x_train, y_train, x_cal
        self._rate = float(
            (y_cal.sum() + self.prior_alpha)
            / (len(y_cal) + self.prior_alpha + self.prior_beta)
        )
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        return np.full(len(x), self._rate, dtype=np.float64)

    def predict_ints(self, x: pd.DataFrame) -> np.ndarray:
        from nba_forecast.contracts import to_probability_int

        return np.full(len(x), to_probability_int(self._rate), dtype=np.int64)


@dataclass(frozen=True)
class ChronologicalFold:
    """Indices and date boundaries for one walk-forward monthly fold."""

    month_label: str
    train_idx: np.ndarray
    cal_idx: np.ndarray
    test_idx: np.ndarray


def compute_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Exact competition Brier score: mean((outcome - probability)^2)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    return float(np.mean((y - p) ** 2))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width bins in [0, 1]."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def generate_monthly_folds(
    games_df: pd.DataFrame,
    *,
    eval_seasons: tuple[int, ...] = (2025, 2026, 2027),
    cal_window_games: int = 400,
    min_train_games: int = 1200,
    min_fold_games: int = 20,
) -> list[ChronologicalFold]:
    """Generate strict chronological folds: max(train) < min(cal) <= max(cal) < min(test)."""
    df = games_df.reset_index(drop=True)
    dates = pd.to_datetime(df["game_date"]).dt.tz_localize(None)
    months = dates.dt.to_period("M")

    eval_mask = df["season"].isin(eval_seasons)
    candidate_months = sorted(months[eval_mask].unique())

    folds: list[ChronologicalFold] = []
    for m in candidate_months:
        test_mask = eval_mask & (months == m)
        test_idx = np.flatnonzero(test_mask.to_numpy())
        if len(test_idx) < min_fold_games:
            continue

        min_test_date = dates.iloc[test_idx].min()
        prior_idx = np.flatnonzero((dates < min_test_date).to_numpy())
        if len(prior_idx) < min_train_games + cal_window_games:
            continue

        # Split prior_idx strictly by date boundary so no same-day games straddle train/cal
        cal_start_idx = prior_idx[-cal_window_games]
        cal_boundary_date = dates.iloc[cal_start_idx]
        train_idx = prior_idx[dates.iloc[prior_idx] < cal_boundary_date]
        cal_idx = prior_idx[dates.iloc[prior_idx] >= cal_boundary_date]

        if len(train_idx) < min_train_games or len(cal_idx) < 100:
            continue

        # Assert strict chronological invariant
        assert dates.iloc[train_idx].max() < dates.iloc[cal_idx].min()
        assert dates.iloc[cal_idx].max() < dates.iloc[test_idx].min()

        folds.append(
            ChronologicalFold(
                month_label=str(m),
                train_idx=train_idx,
                cal_idx=cal_idx,
                test_idx=test_idx,
            )
        )
    return folds


def _instantiate_model(
    factory: Callable[..., PropModel],
    prop: PropId,
) -> PropModel:
    if "prop_id" in inspect.signature(factory).parameters:
        return factory(prop_id=prop)
    return factory()


def run_walk_forward_backtest(
    games_df: pd.DataFrame,
    features_df: pd.DataFrame,
    feature_names: list[str],
    model_factories: dict[str, Callable[..., PropModel]] | None = None,
    *,
    eval_seasons: tuple[int, ...] = (2025, 2026, 2027),
) -> dict:
    """Evaluate all models across all 10 Schedule A props on chronological monthly folds."""
    if model_factories is None:
        model_factories = {
            "climatology": ClimatologyModel,
            "recent_400_clim": RecentClimatologyModel,
            "calibrated_lgbm": CalibratedLGBMModel,
            "m2_prop_ensemble": PropSpecificEnsembleModel,
            "m3_prop_model": M3PropModel,
            "m4_prop_model": M4PropModel,
            "m5_prop_model": M5PropModel,
        }

    df = games_df.merge(features_df, on="game_id", how="inner").sort_values(
        ["game_date_time", "game_id"]
    ).reset_index(drop=True)
    folds = generate_monthly_folds(df, eval_seasons=eval_seasons)
    if not folds:
        raise ValueError("No valid chronological folds generated")

    x_all = df[feature_names]
    aux_cols = [c for c in AUX_GAME_COLUMNS if c in df.columns]
    aux_all = df[aux_cols] if aux_cols else None

    # Accumulate out-of-sample predictions per (model, prop)
    results_summary: dict[str, dict] = {}
    clim_brier_by_prop: dict[str, float] = {}
    rec400_brier_by_prop: dict[str, float] = {}

    priority = ["climatology", "recent_400_clim"]
    model_order = [k for k in priority if k in model_factories] + [
        k for k in model_factories if k not in priority
    ]
    for model_name in model_order:
        factory = model_factories[model_name]
        per_prop: dict[str, dict] = {}
        total_errors = 0

        for prop in ALL_PROPS:
            prop_col = prop.value
            y_all = df[prop_col].to_numpy(dtype=np.int64)

            y_oos: list[np.ndarray] = []
            p_raw_oos: list[np.ndarray] = []
            p_int_oos: list[np.ndarray] = []

            for fold in folds:
                model = _instantiate_model(factory, prop)
                if aux_all is not None and hasattr(model, "fit_with_aux"):
                    model.fit_with_aux(
                        x_all.iloc[fold.train_idx],
                        y_all[fold.train_idx],
                        x_all.iloc[fold.cal_idx],
                        y_all[fold.cal_idx],
                        aux_train=aux_all.iloc[fold.train_idx],
                        aux_cal=aux_all.iloc[fold.cal_idx],
                    )
                else:
                    model.fit(
                        x_all.iloc[fold.train_idx],
                        y_all[fold.train_idx],
                        x_all.iloc[fold.cal_idx],
                        y_all[fold.cal_idx],
                    )
                p_raw = model.predict_proba(x_all.iloc[fold.test_idx])
                p_int = model.predict_ints(x_all.iloc[fold.test_idx])

                # Enforce strict [1, 99] integer invariant
                if np.any((p_int < 1) | (p_int > 99)):
                    total_errors += int(np.sum((p_int < 1) | (p_int > 99)))
                    raise ValueError(f"Out-of-range integer prediction in {model_name}/{prop_col}")

                y_oos.append(y_all[fold.test_idx])
                p_raw_oos.append(p_raw)
                p_int_oos.append(p_int)

            y_cat = np.concatenate(y_oos)
            p_raw_cat = np.concatenate(p_raw_oos)
            p_int_cat = np.concatenate(p_int_oos)
            p_int_prob = p_int_cat.astype(np.float64) / 100.0

            brier_int = compute_brier(y_cat, p_int_prob)
            brier_raw = compute_brier(y_cat, p_raw_cat)
            ece_10 = compute_ece(y_cat, p_int_prob, n_bins=10)

            if model_name == "climatology":
                clim_brier_by_prop[prop_col] = brier_int
            elif model_name == "recent_400_clim":
                rec400_brier_by_prop[prop_col] = brier_int
            clim_ref = clim_brier_by_prop.get(prop_col, brier_int)
            rec_ref = rec400_brier_by_prop.get(prop_col, clim_ref)
            skill_pts = (clim_ref - brier_int) * 100.0
            skill_rec400 = (rec_ref - brier_int) * 100.0

            per_prop[prop_col] = {
                "n_games": int(len(y_cat)),
                "base_rate": round(float(y_cat.mean()), 5),
                "mean_pred": round(float(p_int_prob.mean()), 5),
                "brier_int": round(brier_int, 6),
                "brier_raw": round(brier_raw, 6),
                "ece_10": round(ece_10, 6),
                "skill_pts_vs_clim": round(skill_pts, 4),
                "skill_pts_vs_rec400": round(skill_rec400, 4),
            }

        mean_brier_int = float(np.mean([v["brier_int"] for v in per_prop.values()]))
        mean_ece_10 = float(np.mean([v["ece_10"] for v in per_prop.values()]))
        mean_skill_pts = float(np.mean([v["skill_pts_vs_clim"] for v in per_prop.values()]))
        total_skill_pts = float(
            sum(v["skill_pts_vs_clim"] * v["n_games"] for v in per_prop.values())
        )

        results_summary[model_name] = {
            "overall": {
                "mean_brier_int": round(mean_brier_int, 6),
                "mean_ece_10": round(mean_ece_10, 6),
                "mean_skill_pts_vs_clim": round(mean_skill_pts, 4),
                "total_skill_pts_vs_clim": round(total_skill_pts, 2),
                "n_folds": len(folds),
                "n_games_per_prop": int(sum(len(f.test_idx) for f in folds)),
                "n_errors": total_errors,
                "n_skipped": 0,
            },
            "per_prop": per_prop,
        }

    return {
        "eval_seasons": list(eval_seasons),
        "fold_months": [f.month_label for f in folds],
        "models": results_summary,
    }
