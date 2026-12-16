"""Strict chronological full-season NBA forecasting simulator (2025-26 + 2026-27 YTD).

Simulates realistic production walk-forward retraining across every game of the
2025-26 NBA regular season (season == 2026, 1,230 games, Oct 2025 - Apr 2026)
and the 2026-27 season-to-date slice (season == 2027, Oct - Dec 2026).

Causality guarantee:
- Every refit window (default: weekly expanding window; configurable via --cadence)
  enforces strict calendar-date separation:
      max(train_date) < min(cal_date) <= max(cal_date) < min(eval_date)
- No same-day games ever straddle train/cal or cal/eval boundaries.
- Every prediction is strictly validated as an integer in [1, 99].
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nba_forecast.contracts import ALL_PROPS
from nba_forecast.eval import (
    AUX_GAME_COLUMNS,
    RecentClimatologyModel,
    compute_brier,
    compute_ece,
)
from nba_forecast.models.baselines import ClimatologyModel
from nba_forecast.models.m3_models import M3PropModel
from nba_forecast.models.m4_models import M4PropModel
from nba_forecast.models.m5_models import M5PropModel
from nba_forecast.models.prop_models import PropSpecificEnsembleModel


@dataclass(frozen=True)
class SimulationWindow:
    """Strictly causal refit window for chronological season simulation."""

    window_label: str
    eval_date_min: str
    eval_date_max: str
    train_idx: np.ndarray
    cal_idx: np.ndarray
    eval_idx: np.ndarray


def generate_season_windows(
    df: pd.DataFrame,
    *,
    season: int,
    cadence: str = "weekly",
    cal_window_games: int = 400,
    min_train_games: int = 1200,
) -> list[SimulationWindow]:
    """Build strictly leak-free walk-forward windows covering 100% of a target season."""
    if cadence not in {"weekly", "monthly", "daily"}:
        raise ValueError(f"Unsupported cadence: {cadence!r}")

    dates = pd.to_datetime(df["game_date"]).dt.tz_localize(None)
    season_mask = df["season"] == season
    if not bool(season_mask.any()):
        raise ValueError(f"No games found for season={season}")

    if cadence == "weekly":
        iso = dates.dt.isocalendar()
        buckets = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    elif cadence == "monthly":
        buckets = dates.dt.to_period("M").astype(str)
    else:
        buckets = dates.dt.strftime("%Y-%m-%d")

    season_buckets = (
        pd.DataFrame({"bucket": buckets[season_mask], "date": dates[season_mask]})
        .groupby("bucket", as_index=False)["date"]
        .min()
        .sort_values("date")["bucket"]
        .tolist()
    )

    windows: list[SimulationWindow] = []
    covered_eval: list[int] = []

    for label in season_buckets:
        eval_mask = season_mask & (buckets == label)
        eval_idx = np.flatnonzero(eval_mask.to_numpy())
        if len(eval_idx) == 0:
            continue

        min_eval_date = dates.iloc[eval_idx].min()
        max_eval_date = dates.iloc[eval_idx].max()
        prior_idx = np.flatnonzero((dates < min_eval_date).to_numpy())
        if len(prior_idx) < min_train_games + cal_window_games:
            raise ValueError(
                f"Insufficient prior history before {min_eval_date.date()} "
                f"(have {len(prior_idx)}, need {min_train_games + cal_window_games})"
            )

        cal_start_idx = prior_idx[-cal_window_games]
        cal_boundary_date = dates.iloc[cal_start_idx]
        train_idx = prior_idx[dates.iloc[prior_idx] < cal_boundary_date]
        cal_idx = prior_idx[dates.iloc[prior_idx] >= cal_boundary_date]

        if len(train_idx) < min_train_games or len(cal_idx) < 100:
            raise ValueError(
                f"Invalid train/cal split for window {label}: "
                f"train={len(train_idx)}, cal={len(cal_idx)}"
            )

        # Strict chronological & disjointness invariants
        assert dates.iloc[train_idx].max() < dates.iloc[cal_idx].min(), (
            f"Train/cal date leakage in {label}"
        )
        assert dates.iloc[cal_idx].max() < dates.iloc[eval_idx].min(), (
            f"Cal/eval date leakage in {label}"
        )
        assert len(np.intersect1d(train_idx, cal_idx)) == 0
        assert len(np.intersect1d(prior_idx, eval_idx)) == 0

        covered_eval.extend(eval_idx.tolist())
        windows.append(
            SimulationWindow(
                window_label=str(label),
                eval_date_min=str(min_eval_date.date()),
                eval_date_max=str(max_eval_date.date()),
                train_idx=train_idx,
                cal_idx=cal_idx,
                eval_idx=eval_idx,
            )
        )

    expected_eval = np.flatnonzero(season_mask.to_numpy())
    assert sorted(covered_eval) == expected_eval.tolist(), (
        f"Windows did not cover 100% of season {season} games exactly once"
    )
    return windows


def paired_bootstrap_skill_ci(
    brier_base: np.ndarray,
    brier_cand: np.ndarray,
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI on per-game skill difference (base - cand) * 100 pts."""
    base = np.asarray(brier_base, dtype=np.float64)
    cand = np.asarray(brier_cand, dtype=np.float64)
    if base.shape != cand.shape or len(base) == 0:
        raise ValueError("brier_base and brier_cand must have identical non-empty shapes")

    diff_pts = (base - cand) * 100.0
    n = len(diff_pts)
    rng = np.random.default_rng(seed)

    # Chunked bootstrap to keep peak memory small even for large n_boot
    boot_means = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = diff_pts[idx].mean(axis=1)

    mean_diff = float(diff_pts.mean())
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    p_le_zero = float(np.mean(boot_means <= 0.0))
    return {
        "n_games": int(n),
        "mean_diff_pts": round(mean_diff, 4),
        "ci95_low_pts": round(float(ci_low), 4),
        "ci95_high_pts": round(float(ci_high), 4),
        "bootstrap_se_pts": round(float(np.std(boot_means, ddof=1)), 4),
        "p_boot_le_zero": round(p_le_zero, 5),
        "significant_95": bool(ci_low > 0.0 or ci_high < 0.0),
        "frac_games_improved": round(float(np.mean(diff_pts > 0.0)), 4),
    }


def _fit_and_predict_model(
    model_name: str,
    prop_idx_enum: Any,
    x_tr: pd.DataFrame,
    y_tr: np.ndarray,
    x_ca: pd.DataFrame,
    y_ca: np.ndarray,
    x_ev: pd.DataFrame,
    aux_tr: pd.DataFrame | None,
    aux_ca: pd.DataFrame | None,
) -> np.ndarray:
    if model_name == "climatology":
        model = ClimatologyModel().fit(x_tr, y_tr, x_ca, y_ca)
    elif model_name == "recent_400_clim":
        model = RecentClimatologyModel().fit(x_tr, y_tr, x_ca, y_ca)
    elif model_name == "m2_prop_ensemble":
        model = PropSpecificEnsembleModel(prop_id=prop_idx_enum).fit(x_tr, y_tr, x_ca, y_ca)
    elif model_name == "m3_prop_model":
        model = M3PropModel(prop_id=prop_idx_enum)
        model.fit_with_aux(x_tr, y_tr, x_ca, y_ca, aux_train=aux_tr, aux_cal=aux_ca)
    elif model_name == "m4_prop_model":
        model = M4PropModel(prop_id=prop_idx_enum)
        model.fit_with_aux(x_tr, y_tr, x_ca, y_ca, aux_train=aux_tr, aux_cal=aux_ca)
    elif model_name == "m5_prop_model":
        model = M5PropModel(prop_id=prop_idx_enum)
        model.fit_with_aux(x_tr, y_tr, x_ca, y_ca, aux_train=aux_tr, aux_cal=aux_ca)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    p_int = np.asarray(model.predict_ints(x_ev), dtype=np.int64)
    if p_int.ndim != 1 or len(p_int) != len(x_ev):
        raise ValueError(f"Unexpected prediction shape for {model_name}/{prop_idx_enum.value}")
    if np.any((p_int < 1) | (p_int > 99)):
        raise ValueError(f"Out-of-range [1, 99] integer prediction in {model_name}")
    return p_int


def simulate_season_slice(
    merged_df: pd.DataFrame,
    feature_names: list[str],
    *,
    season: int,
    cadence: str = "weekly",
    cal_window_games: int = 400,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    """Run full chronological walk-forward simulation for one NBA season."""
    t0 = time.perf_counter()
    windows = generate_season_windows(
        merged_df,
        season=season,
        cadence=cadence,
        cal_window_games=cal_window_games,
    )
    x_all = merged_df[feature_names]
    aux_cols = [c for c in AUX_GAME_COLUMNS if c in merged_df.columns]
    aux_all = merged_df[aux_cols] if aux_cols else None

    model_names = [
        "climatology",
        "recent_400_clim",
        "m2_prop_ensemble",
        "m3_prop_model",
        "m4_prop_model",
        "m5_prop_model",
    ]

    eval_indices = np.concatenate([w.eval_idx for w in windows])
    eval_meta = merged_df.iloc[eval_indices].copy().reset_index(drop=True)
    eval_dates = pd.to_datetime(eval_meta["game_date"]).dt.tz_localize(None)
    eval_months = eval_dates.dt.to_period("M").astype(str).to_numpy()
    n_games = len(eval_meta)

    preds_int: dict[str, dict[str, np.ndarray]] = {m: {} for m in model_names}
    per_game_sq_err: dict[str, np.ndarray] = {
        m: np.zeros((n_games, len(ALL_PROPS)), dtype=np.float64) for m in model_names
    }

    for p_i, prop in enumerate(ALL_PROPS):
        col = prop.value
        y_all = merged_df[col].to_numpy(dtype=np.int64)
        y_eval = eval_meta[col].to_numpy(dtype=np.float64)

        for mname in model_names:
            chunks: list[np.ndarray] = []
            for win in windows:
                tr, ca, ev = win.train_idx, win.cal_idx, win.eval_idx
                p_int = _fit_and_predict_model(
                    mname,
                    prop,
                    x_all.iloc[tr],
                    y_all[tr],
                    x_all.iloc[ca],
                    y_all[ca],
                    x_all.iloc[ev],
                    aux_all.iloc[tr] if aux_all is not None else None,
                    aux_all.iloc[ca] if aux_all is not None else None,
                )
                chunks.append(p_int)
            cat_int = np.concatenate(chunks)
            preds_int[mname][col] = cat_int
            p_prob = cat_int.astype(np.float64) / 100.0
            per_game_sq_err[mname][:, p_i] = (y_eval - p_prob) ** 2

    # Overall and per-prop metrics
    models_summary: dict[str, Any] = {}
    clim_brier_by_prop: dict[str, float] = {
        prop.value: compute_brier(
            eval_meta[prop.value].to_numpy(dtype=np.float64),
            preds_int["climatology"][prop.value].astype(np.float64) / 100.0,
        )
        for prop in ALL_PROPS
    }
    rec400_brier_by_prop: dict[str, float] = {
        prop.value: compute_brier(
            eval_meta[prop.value].to_numpy(dtype=np.float64),
            preds_int["recent_400_clim"][prop.value].astype(np.float64) / 100.0,
        )
        for prop in ALL_PROPS
    }

    for mname in model_names:
        per_prop: dict[str, Any] = {}
        for prop in ALL_PROPS:
            col = prop.value
            y_eval = eval_meta[col].to_numpy(dtype=np.float64)
            p_prob = preds_int[mname][col].astype(np.float64) / 100.0
            brier = compute_brier(y_eval, p_prob)
            ece = compute_ece(y_eval, p_prob, n_bins=10)

            per_prop[col] = {
                "n_games": int(n_games),
                "base_rate": round(float(y_eval.mean()), 5),
                "mean_pred": round(float(p_prob.mean()), 5),
                "brier_int": round(brier, 6),
                "ece_10": round(ece, 6),
                "skill_pts_vs_clim": round((clim_brier_by_prop[col] - brier) * 100.0, 4),
                "skill_pts_vs_rec400": round((rec400_brier_by_prop[col] - brier) * 100.0, 4),
            }

        mean_brier = float(np.mean([v["brier_int"] for v in per_prop.values()]))
        mean_ece = float(np.mean([v["ece_10"] for v in per_prop.values()]))
        mean_skill_clim = float(np.mean([v["skill_pts_vs_clim"] for v in per_prop.values()]))
        mean_skill_r4 = float(np.mean([v["skill_pts_vs_rec400"] for v in per_prop.values()]))
        models_summary[mname] = {
            "overall": {
                "mean_brier_int": round(mean_brier, 6),
                "mean_ece_10": round(mean_ece, 6),
                "mean_skill_pts_vs_clim": round(mean_skill_clim, 4),
                "mean_skill_pts_vs_rec400": round(mean_skill_r4, 4),
                "total_points_vs_clim": round(mean_skill_clim * n_games * len(ALL_PROPS), 2),
                "total_points_vs_rec400": round(mean_skill_r4 * n_games * len(ALL_PROPS), 2),
                "n_games": int(n_games),
                "n_predictions": int(n_games * len(ALL_PROPS)),
                "n_errors": 0,
            },
            "per_prop": per_prop,
        }

    # Monthly progression across the season
    unique_months = sorted(pd.unique(eval_months).tolist())
    monthly_progression: list[dict[str, Any]] = []
    cum_mask = np.zeros(n_games, dtype=bool)
    for m_label in unique_months:
        m_mask = eval_months == m_label
        cum_mask = cum_mask | m_mask
        n_m = int(m_mask.sum())

        m_briers = {m: float(per_game_sq_err[m][m_mask].mean()) for m in model_names}
        cum_m4 = float(per_game_sq_err["m4_prop_model"][cum_mask].mean())
        cum_m5 = float(per_game_sq_err["m5_prop_model"][cum_mask].mean())
        m4_eces = [
            compute_ece(
                eval_meta[p.value].to_numpy(dtype=np.float64)[m_mask],
                preds_int["m4_prop_model"][p.value][m_mask].astype(np.float64) / 100.0,
                n_bins=10,
            )
            for p in ALL_PROPS
        ]
        m5_eces = [
            compute_ece(
                eval_meta[p.value].to_numpy(dtype=np.float64)[m_mask],
                preds_int["m5_prop_model"][p.value][m_mask].astype(np.float64) / 100.0,
                n_bins=10,
            )
            for p in ALL_PROPS
        ]
        monthly_progression.append(
            {
                "month": m_label,
                "n_games": n_m,
                "n_predictions": int(n_m * len(ALL_PROPS)),
                "brier_climatology": round(m_briers["climatology"], 6),
                "brier_recent_400_clim": round(m_briers["recent_400_clim"], 6),
                "brier_m2": round(m_briers["m2_prop_ensemble"], 6),
                "brier_m3": round(m_briers["m3_prop_model"], 6),
                "brier_m4": round(m_briers["m4_prop_model"], 6),
                "brier_m5": round(m_briers["m5_prop_model"], 6),
                "m4_ece_10": round(float(np.mean(m4_eces)), 6),
                "m5_ece_10": round(float(np.mean(m5_eces)), 6),
                "m4_cum_brier": round(cum_m4, 6),
                "m5_cum_brier": round(cum_m5, 6),
                "m4_vs_rec400_pts": round(
                    (m_briers["recent_400_clim"] - m_briers["m4_prop_model"]) * 100.0, 4
                ),
                "m4_vs_m2_pts": round(
                    (m_briers["m2_prop_ensemble"] - m_briers["m4_prop_model"]) * 100.0, 4
                ),
                "m4_vs_m3_pts": round(
                    (m_briers["m3_prop_model"] - m_briers["m4_prop_model"]) * 100.0, 4
                ),
                "m5_vs_m4_pts": round(
                    (m_briers["m4_prop_model"] - m_briers["m5_prop_model"]) * 100.0, 4
                ),
                "m5_vs_m3_pts": round(
                    (m_briers["m3_prop_model"] - m_briers["m5_prop_model"]) * 100.0, 4
                ),
                "m5_vs_rec400_pts": round(
                    (m_briers["recent_400_clim"] - m_briers["m5_prop_model"]) * 100.0, 4
                ),
                "m4_total_pts_vs_rec400": round(
                    (m_briers["recent_400_clim"] - m_briers["m4_prop_model"])
                    * 100.0
                    * n_m
                    * len(ALL_PROPS),
                    2,
                ),
                "m5_total_pts_vs_rec400": round(
                    (m_briers["recent_400_clim"] - m_briers["m5_prop_model"])
                    * 100.0
                    * n_m
                    * len(ALL_PROPS),
                    2,
                ),
            }
        )

    # Paired per-game bootstrap comparisons
    game_mean_brier = {m: per_game_sq_err[m].mean(axis=1) for m in model_names}
    pairs = [
        ("m3_vs_m2", "m2_prop_ensemble", "m3_prop_model"),
        ("m4_vs_m2", "m2_prop_ensemble", "m4_prop_model"),
        ("m4_vs_m3", "m3_prop_model", "m4_prop_model"),
        ("m5_vs_m4", "m4_prop_model", "m5_prop_model"),
        ("m5_vs_m3", "m3_prop_model", "m5_prop_model"),
        ("m5_vs_m2", "m2_prop_ensemble", "m5_prop_model"),
        ("m5_vs_rec400", "recent_400_clim", "m5_prop_model"),
        ("m5_vs_clim", "climatology", "m5_prop_model"),
        ("m4_vs_rec400", "recent_400_clim", "m4_prop_model"),
        ("m4_vs_clim", "climatology", "m4_prop_model"),
        ("m3_vs_rec400", "recent_400_clim", "m3_prop_model"),
        ("m2_vs_rec400", "recent_400_clim", "m2_prop_ensemble"),
    ]
    paired_overall: dict[str, Any] = {}
    for idx, (label, base_m, cand_m) in enumerate(pairs):
        paired_overall[label] = paired_bootstrap_skill_ci(
            game_mean_brier[base_m],
            game_mean_brier[cand_m],
            n_boot=n_boot,
            seed=42 + idx,
        )

    paired_per_prop: dict[str, dict[str, Any]] = {
        "m5_vs_m4": {},
        "m5_vs_m3": {},
        "m5_vs_rec400": {},
        "m4_vs_m3": {},
        "m4_vs_m2": {},
        "m4_vs_rec400": {},
    }
    for p_i, prop in enumerate(ALL_PROPS):
        col = prop.value
        paired_per_prop["m5_vs_m4"][col] = paired_bootstrap_skill_ci(
            per_game_sq_err["m4_prop_model"][:, p_i],
            per_game_sq_err["m5_prop_model"][:, p_i],
            n_boot=n_boot,
            seed=400 + p_i,
        )
        paired_per_prop["m5_vs_m3"][col] = paired_bootstrap_skill_ci(
            per_game_sq_err["m3_prop_model"][:, p_i],
            per_game_sq_err["m5_prop_model"][:, p_i],
            n_boot=n_boot,
            seed=500 + p_i,
        )
        paired_per_prop["m5_vs_rec400"][col] = paired_bootstrap_skill_ci(
            per_game_sq_err["recent_400_clim"][:, p_i],
            per_game_sq_err["m5_prop_model"][:, p_i],
            n_boot=n_boot,
            seed=600 + p_i,
        )
        paired_per_prop["m4_vs_m3"][col] = paired_bootstrap_skill_ci(
            per_game_sq_err["m3_prop_model"][:, p_i],
            per_game_sq_err["m4_prop_model"][:, p_i],
            n_boot=n_boot,
            seed=100 + p_i,
        )
        paired_per_prop["m4_vs_m2"][col] = paired_bootstrap_skill_ci(
            per_game_sq_err["m2_prop_ensemble"][:, p_i],
            per_game_sq_err["m4_prop_model"][:, p_i],
            n_boot=n_boot,
            seed=200 + p_i,
        )
        paired_per_prop["m4_vs_rec400"][col] = paired_bootstrap_skill_ci(
            per_game_sq_err["recent_400_clim"][:, p_i],
            per_game_sq_err["m4_prop_model"][:, p_i],
            n_boot=n_boot,
            seed=300 + p_i,
        )

    elapsed = time.perf_counter() - t0
    return {
        "season": int(season),
        "cadence": cadence,
        "cal_window_games": int(cal_window_games),
        "n_refit_windows": len(windows),
        "date_min": str(eval_dates.min().date()),
        "date_max": str(eval_dates.max().date()),
        "n_games": int(n_games),
        "n_predictions": int(n_games * len(ALL_PROPS)),
        "elapsed_seconds": round(elapsed, 2),
        "refit_schedule_sample": [
            {
                "window": w.window_label,
                "eval_dates": f"{w.eval_date_min}..{w.eval_date_max}",
                "n_train": int(len(w.train_idx)),
                "n_cal": int(len(w.cal_idx)),
                "n_eval": int(len(w.eval_idx)),
            }
            for w in (windows[:3] + windows[-2:] if len(windows) > 5 else windows)
        ],
        "models": models_summary,
        "monthly_progression": monthly_progression,
        "paired_bootstrap_overall": paired_overall,
        "paired_bootstrap_per_prop": paired_per_prop,
    }


def run_simulation(
    data_dir: Path,
    *,
    cadence: str = "weekly",
    cal_window_games: int = 400,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    """Run full 2025-26 simulation plus 2026-27 YTD slice."""
    t0 = time.perf_counter()
    games_df = pd.read_parquet(data_dir / "games_and_labels.parquet")
    features_df = pd.read_parquet(data_dir / "pregame_features.parquet")
    feature_names = [c for c in features_df.columns if c != "game_id"]

    merged_df = (
        games_df.merge(features_df, on="game_id", how="inner")
        .sort_values(["game_date_time", "game_id"])
        .reset_index(drop=True)
    )

    sim_2026 = simulate_season_slice(
        merged_df,
        feature_names,
        season=2026,
        cadence=cadence,
        cal_window_games=cal_window_games,
        n_boot=n_boot,
    )
    sim_2027_ytd = simulate_season_slice(
        merged_df,
        feature_names,
        season=2027,
        cadence=cadence,
        cal_window_games=cal_window_games,
        n_boot=n_boot,
    )

    return {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_seconds": round(time.perf_counter() - t0, 2),
        "protocol": {
            "cadence": cadence,
            "cal_window_games": cal_window_games,
            "bootstrap_resamples": n_boot,
            "causality_invariant": (
                "For every refit window: max(train_date) < min(cal_date) "
                "<= max(cal_date) < min(eval_date). Strict [1, 99] integer output enforced."
            ),
            "note_on_2025_26_dates": (
                "NBA 2025-26 STD regular season spans 2025-10-21 through 2026-04-12 "
                "(1,230 games; playoffs are outside STD dataset)."
            ),
        },
        "season_2026_full": sim_2026,
        "season_2027_ytd": sim_2027_ytd,
    }


def _print_slice_summary(title: str, sl: dict[str, Any]) -> None:
    print(
        f"\n=== {title} | cadence={sl['cadence']} windows={sl['n_refit_windows']} "
        f"games={sl['n_games']} ({sl['date_min']}..{sl['date_max']}) "
        f"elapsed={sl['elapsed_seconds']}s ==="
    )
    ordered_models = (
        "climatology",
        "recent_400_clim",
        "m2_prop_ensemble",
        "m3_prop_model",
        "m4_prop_model",
        "m5_prop_model",
    )
    for mname in ordered_models:
        ov = sl["models"][mname]["overall"]
        print(
            f"  {mname:18s} brier={ov['mean_brier_int']:.6f} ece={ov['mean_ece_10']:.6f} "
            f"vs_clim={ov['mean_skill_pts_vs_clim']:+.4f}pts "
            f"vs_rec400={ov['mean_skill_pts_vs_rec400']:+.4f}pts"
        )
    print("  Paired per-game bootstrap 95% CIs (positive = candidate beats baseline):")
    for key in ("m3_vs_m2", "m4_vs_m3", "m5_vs_m4", "m5_vs_m3", "m5_vs_m2", "m5_vs_rec400"):
        c = sl["paired_bootstrap_overall"][key]
        print(
            f"    {key:14s}: {c['mean_diff_pts']:+.4f} pts "
            f"[{c['ci95_low_pts']:+.4f}, {c['ci95_high_pts']:+.4f}] "
            f"p_le_0={c['p_boot_le_zero']:.4f} sig95={c['significant_95']}"
        )
    print("  Monthly progression (M5 vs M4 / M3 / M2 / REC400):")
    for row in sl["monthly_progression"]:
        print(
            f"    {row['month']} (n={row['n_games']:3d}): "
            f"REC400={row['brier_recent_400_clim']:.5f} M2={row['brier_m2']:.5f} "
            f"M3={row['brier_m3']:.5f} M4={row['brier_m4']:.5f} M5={row['brier_m5']:.5f} "
            f"ECE={row['m5_ece_10']:.5f} M5-vs-M4={row['m5_vs_m4_pts']:+.3f}pts"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chronological full-season simulator for 2025-26 and 2026-27 YTD."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--cadence",
        choices=["weekly", "monthly", "daily"],
        default="weekly",
        help="Expanding-window refit cadence (default: weekly).",
    )
    parser.add_argument("--cal-window-games", type=int, default=400)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/season_2026_simulation.json"),
    )
    args = parser.parse_args(argv)

    report = run_simulation(
        args.data_dir,
        cadence=args.cadence,
        cal_window_games=args.cal_window_games,
        n_boot=args.n_boot,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, args.out)

    _print_slice_summary("2025-26 FULL SEASON (season==2026)", report["season_2026_full"])
    _print_slice_summary("2026-27 YTD SLICE (season==2027)", report["season_2027_ytd"])
    print(f"\nSaved simulation report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
