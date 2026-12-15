"""Past predictions audit and M4 out-of-sample error anatomy.

Evaluates:
1. Direct out-of-sample scoring of artifacts/dry_run_submissions.json (2026-12-10, 13 games)
   against actual outcomes in data/processed/games_and_labels.parquet.
2. Strictly causal out-of-sample scoring of newly completed games after 2026-12-10
   (e.g., 2026-12-12 and 2026-12-13).
3. Full 17-fold chronological walk-forward M4 OOS error anatomy across all 10 props:
   - Per-prop Brier, ECE, Murphy decomposition (reliability / resolution / uncertainty)
   - Logit calibration slope/intercept, sharpness, reliability curves
   - Worst individual (game, prop) misses and worst games
   - Regime breakdowns (season, stage, games played, spread, home/away fav, total,
     officials availability, B2B fatigue, missing star PPG, edge vs climatology)
   - Controlled test-time missing-feed stress tests (NaN spread, NaN total, missing officials)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from nba_forecast.contracts import ALL_PROPS
from nba_forecast.eval import (
    AUX_GAME_COLUMNS,
    RecentClimatologyModel,
    compute_brier,
    compute_ece,
    generate_monthly_folds,
)
from nba_forecast.models.baselines import ClimatologyModel
from nba_forecast.models.m3_models import M3PropModel
from nba_forecast.models.m4_models import M4PropModel
from nba_forecast.models.prop_models import PropSpecificEnsembleModel


def _safe_float(val: Any, digits: int = 6) -> float | None:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return None
    return round(float(val), digits)


def compute_murphy_decomposition(
    y: np.ndarray,
    p: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Murphy (1973) Brier decomposition into reliability, resolution, and uncertainty."""
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)
    n = len(y_arr)
    if n == 0:
        return {
            "brier": 0.0,
            "reliability": 0.0,
            "resolution": 0.0,
            "uncertainty": 0.0,
        }
    o_bar = float(y_arr.mean())
    uncertainty = o_bar * (1.0 - o_bar)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    reliability = 0.0
    resolution = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p_arr >= edges[i]) & (p_arr <= edges[i + 1])
        else:
            mask = (p_arr >= edges[i]) & (p_arr < edges[i + 1])
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        p_k = float(p_arr[mask].mean())
        o_k = float(y_arr[mask].mean())
        w = cnt / n
        reliability += w * (p_k - o_k) ** 2
        resolution += w * (o_k - o_bar) ** 2
    return {
        "brier": round(float(np.mean((y_arr - p_arr) ** 2)), 6),
        "reliability": round(reliability, 6),
        "resolution": round(resolution, 6),
        "uncertainty": round(uncertainty, 6),
        "murphy_approx_brier": round(uncertainty - resolution + reliability, 6),
    }


def compute_reliability_bins(
    y: np.ndarray,
    p: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Compute equal-width reliability curve bins in [0, 1]."""
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)
    n = len(y_arr)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (p_arr >= lo) & (p_arr <= hi)
        else:
            mask = (p_arr >= lo) & (p_arr < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mean_p = float(p_arr[mask].mean())
        emp_y = float(y_arr[mask].mean())
        bins.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}{']' if i == n_bins - 1 else ')'}",
                "n": cnt,
                "frac": round(cnt / n, 5),
                "mean_pred": round(mean_p, 5),
                "empirical_rate": round(emp_y, 5),
                "gap_pred_minus_obs": round(mean_p - emp_y, 5),
                "brier": round(float(np.mean((y_arr[mask] - p_arr[mask]) ** 2)), 6),
            }
        )
    return bins


def compute_calibration_diagnostics(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    """Compute logit calibration slope/intercept and oracle temperature scaling bound."""
    y_arr = np.asarray(y, dtype=np.float64)
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 0.005, 0.995)
    z = logit(p_clip)

    # Unpenalized logistic regression on logit(p): intercept ~ 0, slope ~ 1 if calibrated.
    # slope < 1 indicates overconfidence; slope > 1 indicates underconfidence.
    slope = None
    intercept = None
    if float(np.std(z)) > 1e-6 and len(np.unique(y_arr)) == 2:
        lr = LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=1000)
        lr.fit(z.reshape(-1, 1), y_arr.astype(int))
        slope = float(lr.coef_[0, 0])
        intercept = float(lr.intercept_[0])

    # Diagnostic oracle 1-parameter temperature scaling (shrinking logit around base rate)
    base_logit = float(logit(np.clip(y_arr.mean(), 0.01, 0.99)))
    orig_brier = float(np.mean((y_arr - p_clip) ** 2))

    def _temp_loss(scale: float) -> float:
        p_t = expit(base_logit + scale * (z - base_logit))
        return float(np.mean((y_arr - p_t) ** 2))

    res = minimize_scalar(_temp_loss, bounds=(0.0, 2.0), method="bounded")
    best_scale = float(res.x)
    oracle_temp_brier = float(res.fun)

    return {
        "logit_slope": _safe_float(slope, 4),
        "logit_intercept": _safe_float(intercept, 4),
        "confidence_diagnosis": (
            "overconfident"
            if (slope is not None and slope < 0.93)
            else ("underconfident" if (slope is not None and slope > 1.07) else "well_calibrated")
        ),
        "oracle_shrink_scale": round(best_scale, 4),
        "oracle_temp_brier": round(oracle_temp_brier, 6),
        "oracle_temp_gain_pts": round((orig_brier - oracle_temp_brier) * 100.0, 4),
    }


def load_milestone_progression(artifacts_dir: Path) -> dict[str, Any]:
    """Summarize milestone1..milestone4 backtest reports if present."""
    progression: dict[str, Any] = {}
    for idx in range(1, 5):
        path = artifacts_dir / f"milestone{idx}_backtest.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        models_summary: dict[str, Any] = {}
        for mname, mdata in data.get("models", {}).items():
            ov = mdata.get("overall", {})
            models_summary[mname] = {
                "mean_brier_int": ov.get("mean_brier_int"),
                "mean_ece_10": ov.get("mean_ece_10"),
                "mean_skill_pts_vs_clim": ov.get("mean_skill_pts_vs_clim"),
                "n_games_per_prop": ov.get("n_games_per_prop"),
            }
        progression[f"milestone{idx}"] = {
            "path": str(path),
            "n_folds": len(data.get("fold_months", [])),
            "models": models_summary,
        }
    return progression


def score_dry_run_submissions(
    dry_run_path: Path,
    games_df: pd.DataFrame,
) -> dict[str, Any]:
    """Score artifacts/dry_run_submissions.json directly against actual game outcomes."""
    if not dry_run_path.exists():
        return {"available": False, "reason": f"Missing {dry_run_path}"}

    raw = json.loads(dry_run_path.read_text(encoding="utf-8"))
    games_idx = games_df.copy()
    games_idx["game_id_str"] = games_idx["game_id"].astype(str)
    games_map = games_idx.set_index("game_id_str")

    matched_rows: list[dict[str, Any]] = []
    unmatched_ids: list[str] = []
    generated_at_vals: set[str] = set()

    for gid, payload in raw.items():
        if gid not in games_map.index:
            unmatched_ids.append(gid)
            continue
        row = games_map.loc[gid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        if payload.get("generated_at"):
            generated_at_vals.add(str(payload["generated_at"]))
        for ans in payload.get("answers", []):
            prop_id = ans["prop_id"]
            p_int = int(ans["probability"])
            y = int(row[prop_id])
            p = p_int / 100.0
            matched_rows.append(
                {
                    "game_id": gid,
                    "game_date": str(pd.Timestamp(row["game_date"]).date()),
                    "matchup": f"{row['away_abbreviation']}@{row['home_abbreviation']}",
                    "score": f"{int(row['away_score'])}-{int(row['home_score'])}",
                    "prop_id": prop_id,
                    "pred_int": p_int,
                    "pred_prob": p,
                    "actual": y,
                    "brier": (y - p) ** 2,
                }
            )

    if not matched_rows:
        return {
            "available": True,
            "n_games_in_file": len(raw),
            "n_matched_games": 0,
            "unmatched_game_ids": unmatched_ids,
        }

    res_df = pd.DataFrame(matched_rows)
    # Historical prior climatology strictly before the earliest dry-run game date
    min_date = pd.Timestamp(res_df["game_date"].min())
    prior_games = games_df[pd.to_datetime(games_df["game_date"]) < min_date]

    per_prop: dict[str, Any] = {}
    clim_briers: list[float] = []
    for prop in ALL_PROPS:
        col = prop.value
        sub = res_df[res_df["prop_id"] == col]
        y_arr = sub["actual"].to_numpy(dtype=np.float64)
        p_arr = sub["pred_prob"].to_numpy(dtype=np.float64)
        clim_p = float(prior_games[col].mean()) if len(prior_games) > 0 else 0.5
        b_model = compute_brier(y_arr, p_arr)
        b_clim = compute_brier(y_arr, np.full_like(p_arr, clim_p))
        clim_briers.append(b_clim)
        per_prop[col] = {
            "n_games": int(len(sub)),
            "actual_rate": round(float(y_arr.mean()), 4),
            "mean_pred": round(float(p_arr.mean()), 4),
            "brier": round(b_model, 6),
            "prior_clim_brier": round(b_clim, 6),
            "skill_pts_vs_clim": round((b_clim - b_model) * 100.0, 4),
        }

    per_game: list[dict[str, Any]] = []
    for gid, grp in res_df.groupby("game_id", sort=True):
        first = grp.iloc[0]
        per_game.append(
            {
                "game_id": gid,
                "game_date": first["game_date"],
                "matchup": first["matchup"],
                "score": first["score"],
                "mean_brier": round(float(grp["brier"].mean()), 6),
                "n_props": int(len(grp)),
                "home_win_pred": int(grp[grp["prop_id"] == "home_win"]["pred_int"].iloc[0]),
                "home_win_actual": int(grp[grp["prop_id"] == "home_win"]["actual"].iloc[0]),
            }
        )
    per_game.sort(key=lambda r: r["mean_brier"], reverse=True)

    miss_cols = [
        "game_id",
        "game_date",
        "matchup",
        "score",
        "prop_id",
        "pred_int",
        "actual",
        "brier",
    ]
    worst_misses = (
        res_df.sort_values("brier", ascending=False)
        .head(10)[miss_cols]
        .assign(brier=lambda d: d["brier"].round(6))
        .to_dict(orient="records")
    )

    mean_brier = float(res_df["brier"].mean())
    mean_clim = float(np.mean(clim_briers))
    return {
        "available": True,
        "provenance": (
            "Strictly out-of-sample M4 predictions produced by cli.py:cmd_dry_run_submit "
            "(trained on game_date < 2026-12-10, evaluated on 13 games played 2026-12-10)."
        ),
        "generated_at": sorted(generated_at_vals),
        "game_dates": sorted(res_df["game_date"].unique().tolist()),
        "n_games_in_file": len(raw),
        "n_matched_games": int(res_df["game_id"].nunique()),
        "n_predictions": int(len(res_df)),
        "unmatched_game_ids": unmatched_ids,
        "overall": {
            "mean_brier": round(mean_brier, 6),
            "prior_clim_brier": round(mean_clim, 6),
            "skill_pts_vs_clim": round((mean_clim - mean_brier) * 100.0, 4),
            "ece_10_pooled": round(
                compute_ece(res_df["actual"].to_numpy(), res_df["pred_prob"].to_numpy()), 6
            ),
            "actual_hit_rate": round(float(res_df["actual"].mean()), 4),
            "mean_pred": round(float(res_df["pred_prob"].mean()), 4),
        },
        "per_prop": per_prop,
        "per_game": per_game,
        "worst_misses": worst_misses,
    }


def score_post_cutoff_new_games(
    merged_df: pd.DataFrame,
    feature_names: list[str],
    cutoff_date: str = "2026-12-10",
) -> dict[str, Any]:
    """Score newly completed games strictly after cutoff_date using strictly prior training data."""
    dates = pd.to_datetime(merged_df["game_date"]).dt.tz_localize(None)
    cutoff_ts = pd.Timestamp(cutoff_date)
    new_df = merged_df[dates > cutoff_ts].copy().reset_index(drop=True)
    prior_df = merged_df[dates <= cutoff_ts].copy().reset_index(drop=True)
    if new_df.empty:
        return {"n_games": 0, "cutoff_date": cutoff_date}

    cal_split = max(1, len(prior_df) - 400)
    train_df = prior_df.iloc[:cal_split]
    cal_df = prior_df.iloc[cal_split:]
    aux_cols = [c for c in AUX_GAME_COLUMNS if c in prior_df.columns]

    factories = {
        "recent_400_clim": RecentClimatologyModel,
        "m2_prop_ensemble": PropSpecificEnsembleModel,
        "m3_prop_model": M3PropModel,
        "m4_prop_model": M4PropModel,
    }
    model_results: dict[str, Any] = {}
    for mname, factory in factories.items():
        per_prop: dict[str, Any] = {}
        for prop in ALL_PROPS:
            col = prop.value
            model = factory(prop_id=prop) if mname != "recent_400_clim" else factory()
            if aux_cols and hasattr(model, "fit_with_aux"):
                model.fit_with_aux(
                    train_df[feature_names],
                    train_df[col].to_numpy(dtype=np.int64),
                    cal_df[feature_names],
                    cal_df[col].to_numpy(dtype=np.int64),
                    aux_train=train_df[aux_cols],
                    aux_cal=cal_df[aux_cols],
                )
            else:
                model.fit(
                    train_df[feature_names],
                    train_df[col].to_numpy(dtype=np.int64),
                    cal_df[feature_names],
                    cal_df[col].to_numpy(dtype=np.int64),
                )
            p_int = model.predict_ints(new_df[feature_names])
            y_true = new_df[col].to_numpy(dtype=np.float64)
            p_prob = p_int.astype(np.float64) / 100.0
            per_prop[col] = {
                "brier": round(compute_brier(y_true, p_prob), 6),
                "mean_pred": round(float(p_prob.mean()), 4),
                "actual_rate": round(float(y_true.mean()), 4),
            }
        mean_brier = float(np.mean([v["brier"] for v in per_prop.values()]))
        model_results[mname] = {
            "mean_brier": round(mean_brier, 6),
            "per_prop": per_prop,
        }

    return {
        "cutoff_date": cutoff_date,
        "n_games": int(len(new_df)),
        "game_dates": sorted(
            pd.to_datetime(new_df["game_date"]).dt.strftime("%Y-%m-%d").unique().tolist()
        ),
        "train_games": int(len(train_df)),
        "cal_games": int(len(cal_df)),
        "models": model_results,
    }


def collect_walk_forward_oos(
    merged_df: pd.DataFrame,
    feature_names: list[str],
    *,
    eval_seasons: tuple[int, ...] = (2025, 2026, 2027),
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Run strict 17-fold monthly walk-forward OOS predictions and missing-feed stress tests."""
    folds = generate_monthly_folds(merged_df, eval_seasons=eval_seasons)
    x_all = merged_df[feature_names]
    aux_cols = [c for c in AUX_GAME_COLUMNS if c in merged_df.columns]
    aux_all = merged_df[aux_cols] if aux_cols else None

    test_indices = np.concatenate([f.test_idx for f in folds])
    fold_labels = np.concatenate(
        [np.full(len(f.test_idx), f.month_label, dtype=object) for f in folds]
    )
    oos_meta = merged_df.iloc[test_indices].copy().reset_index(drop=True)
    oos_meta["fold_month"] = fold_labels

    # Pre-construct masked test feature views for controlled missing-feed stress tests
    x_no_spread = x_all.copy()
    for col in ("market_home_spread", "market_abs_spread", "market_home_win_prob",
                "market_q4_closeness", "market_spread_close_4_5", "market_spread_blowout_10",
                "elo_vs_market_diff"):
        if col in x_no_spread.columns:
            x_no_spread[col] = np.nan

    x_no_total = x_all.copy()
    for col in ("market_total", "market_total_vs_team_exp", "market_implied_home_pts",
                "market_implied_away_pts", "market_implied_min_team_pts",
                "market_exp_home_q1", "market_exp_away_q1", "market_min_exp_q1",
                "market_q1_analytical_both_25"):
        if col in x_no_total.columns:
            x_no_total[col] = np.nan
    if "market_total_available" in x_no_total.columns:
        x_no_total["market_total_available"] = 0.0

    x_no_refs = x_all.copy()
    for col in ("ref_crew_foul_diff_eb", "ref_crew_total_fouls_eb", "ref_crew_home_more_fouls_eb",
                "ref_crew_chief_foul_diff_eb", "ref_crew_max_abs_foul_diff_eb",
                "ref_crew_foul_diff_delta", "ref_crew_total_fouls_delta",
                "ref_crew_vol_x_diff_foul_ewm25"):
        if col in x_no_refs.columns:
            x_no_refs[col] = np.nan
    if "ref_crew_known" in x_no_refs.columns:
        x_no_refs["ref_crew_known"] = 0.0

    preds: dict[str, dict[str, np.ndarray]] = {
        "climatology": {},
        "recent_400_clim": {},
        "m3_prop_model": {},
        "m4_prop_model": {},
        "m4_raw": {},
        "m4_stress_no_spread": {},
        "m4_stress_no_total": {},
        "m4_stress_no_refs": {},
    }

    for prop in ALL_PROPS:
        col = prop.value
        y_all = merged_df[col].to_numpy(dtype=np.int64)

        bufs: dict[str, list[np.ndarray]] = {k: [] for k in preds}
        for fold in folds:
            tr, ca, te = fold.train_idx, fold.cal_idx, fold.test_idx
            x_tr, y_tr = x_all.iloc[tr], y_all[tr]
            x_ca, y_ca = x_all.iloc[ca], y_all[ca]
            x_te = x_all.iloc[te]
            aux_tr = aux_all.iloc[tr] if aux_all is not None else None
            aux_ca = aux_all.iloc[ca] if aux_all is not None else None

            clim = ClimatologyModel().fit(x_tr, y_tr, x_ca, y_ca)
            bufs["climatology"].append(clim.predict_ints(x_te))

            r400 = RecentClimatologyModel().fit(x_tr, y_tr, x_ca, y_ca)
            bufs["recent_400_clim"].append(r400.predict_ints(x_te))

            m3 = M3PropModel(prop_id=prop)
            m3.fit_with_aux(x_tr, y_tr, x_ca, y_ca, aux_train=aux_tr, aux_cal=aux_ca)
            bufs["m3_prop_model"].append(m3.predict_ints(x_te))

            m4 = M4PropModel(prop_id=prop)
            m4.fit_with_aux(x_tr, y_tr, x_ca, y_ca, aux_train=aux_tr, aux_cal=aux_ca)
            bufs["m4_prop_model"].append(m4.predict_ints(x_te))
            bufs["m4_raw"].append(m4.predict_proba(x_te))

            bufs["m4_stress_no_spread"].append(m4.predict_ints(x_no_spread.iloc[te]))
            bufs["m4_stress_no_total"].append(m4.predict_ints(x_no_total.iloc[te]))
            bufs["m4_stress_no_refs"].append(m4.predict_ints(x_no_refs.iloc[te]))

        for k in preds:
            preds[k][col] = np.concatenate(bufs[k])

    fold_info = {
        "n_folds": len(folds),
        "fold_months": [f.month_label for f in folds],
        "n_games_per_prop": int(len(oos_meta)),
    }
    return oos_meta, preds, fold_info


def _regime_summary(
    oos_meta: pd.DataFrame,
    preds: dict[str, dict[str, np.ndarray]],
    mask: np.ndarray,
    label: str,
) -> dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        return {"regime": label, "n_games": 0}

    per_prop_brier: dict[str, float] = {}
    per_prop_skill: dict[str, float] = {}
    per_prop_ece: dict[str, float] = {}
    m4_briers: list[float] = []
    r4_briers: list[float] = []
    eces: list[float] = []

    for prop in ALL_PROPS:
        col = prop.value
        y = oos_meta[col].to_numpy(dtype=np.float64)[mask]
        p_m4 = preds["m4_prop_model"][col][mask].astype(np.float64) / 100.0
        p_r4 = preds["recent_400_clim"][col][mask].astype(np.float64) / 100.0
        b_m4 = compute_brier(y, p_m4)
        b_r4 = compute_brier(y, p_r4)
        ece = compute_ece(y, p_m4, n_bins=10)
        m4_briers.append(b_m4)
        r4_briers.append(b_r4)
        eces.append(ece)
        per_prop_brier[col] = round(b_m4, 6)
        per_prop_skill[col] = round((b_r4 - b_m4) * 100.0, 3)
        per_prop_ece[col] = round(ece, 5)

    mean_m4 = float(np.mean(m4_briers))
    mean_r4 = float(np.mean(r4_briers))
    return {
        "regime": label,
        "n_games": n,
        "mean_brier_m4": round(mean_m4, 6),
        "mean_brier_rec400": round(mean_r4, 6),
        "skill_pts_vs_rec400": round((mean_r4 - mean_m4) * 100.0, 4),
        "mean_ece_10": round(float(np.mean(eces)), 5),
        "per_prop_brier": per_prop_brier,
        "per_prop_skill_pts_vs_rec400": per_prop_skill,
    }


def analyze_regimes(
    oos_meta: pd.DataFrame,
    preds: dict[str, dict[str, np.ndarray]],
) -> dict[str, list[dict[str, Any]]]:
    """Slice M4 OOS performance across operational and domain regimes."""
    dates = pd.to_datetime(oos_meta["game_date"]).dt.tz_localize(None)
    month_num = dates.dt.month.to_numpy()
    min_gp = np.minimum(
        oos_meta["home_season_game_num"].to_numpy(dtype=np.float64),
        oos_meta["away_season_game_num"].to_numpy(dtype=np.float64),
    )
    spread = oos_meta["market_home_spread"].to_numpy(dtype=np.float64)
    abs_spread = np.abs(spread)
    total = oos_meta["market_total"].to_numpy(dtype=np.float64)
    ref_known = oos_meta["ref_crew_known"].to_numpy(dtype=np.float64)
    ref_min_g = oos_meta["ref_crew_min_games"].to_numpy(dtype=np.float64)
    h_b2b = oos_meta["home_is_b2b"].to_numpy(dtype=np.float64) > 0.5
    a_b2b = oos_meta["away_is_b2b"].to_numpy(dtype=np.float64) > 0.5
    miss_star = oos_meta["sum_missing_star_pts"].to_numpy(dtype=np.float64)
    season = oos_meta["season"].to_numpy(dtype=np.int64)

    regimes: dict[str, list[dict[str, Any]]] = {
        "by_season": [
            _regime_summary(oos_meta, preds, season == 2025, "season_2025 (2024-25)"),
            _regime_summary(oos_meta, preds, season == 2026, "season_2026 (2025-26)"),
            _regime_summary(oos_meta, preds, season == 2027, "season_2027_ytd (2026-27)"),
        ],
        "by_calendar_stage": [
            _regime_summary(oos_meta, preds, np.isin(month_num, [10, 11]), "early_oct_nov"),
            _regime_summary(oos_meta, preds, np.isin(month_num, [12, 1, 2]), "mid_dec_feb"),
            _regime_summary(oos_meta, preds, np.isin(month_num, [3, 4]), "late_mar_apr"),
        ],
        "by_team_games_played": [
            _regime_summary(oos_meta, preds, min_gp <= 5, "very_early_gp_le_5"),
            _regime_summary(oos_meta, preds, (min_gp > 5) & (min_gp <= 15), "early_gp_6_15"),
            _regime_summary(oos_meta, preds, (min_gp > 15) & (min_gp <= 55), "mid_gp_16_55"),
            _regime_summary(oos_meta, preds, min_gp > 55, "late_gp_gt_55"),
        ],
        "by_spread_closeness": [
            _regime_summary(oos_meta, preds, abs_spread <= 4.5, "close_spread_le_4.5"),
            _regime_summary(
                oos_meta, preds, (abs_spread > 4.5) & (abs_spread <= 9.5), "medium_spread_4.5_9.5"
            ),
            _regime_summary(oos_meta, preds, abs_spread > 9.5, "blowout_spread_gt_9.5"),
        ],
        "by_favorite_side": [
            _regime_summary(oos_meta, preds, spread > 0, "home_favorite"),
            _regime_summary(oos_meta, preds, spread < 0, "away_favorite"),
            _regime_summary(oos_meta, preds, spread == 0, "pickem_spread_0"),
        ],
        "by_market_total": [
            _regime_summary(oos_meta, preds, total < 220.0, "low_total_lt_220"),
            _regime_summary(
                oos_meta, preds, (total >= 220.0) & (total <= 232.0), "mid_total_220_232"
            ),
            _regime_summary(oos_meta, preds, total > 232.0, "high_total_gt_232"),
        ],
        "by_officials_availability": [
            _regime_summary(oos_meta, preds, ref_known == 1.0, "officials_known"),
            _regime_summary(oos_meta, preds, ref_known == 0.0, "officials_missing"),
            _regime_summary(oos_meta, preds, ref_min_g < 10.0, "officials_low_sample_lt_10g"),
            _regime_summary(oos_meta, preds, ref_min_g >= 10.0, "officials_established_ge_10g"),
        ],
        "by_back_to_back": [
            _regime_summary(oos_meta, preds, (~h_b2b) & (~a_b2b), "neither_b2b"),
            _regime_summary(oos_meta, preds, h_b2b & (~a_b2b), "home_b2b_only"),
            _regime_summary(oos_meta, preds, (~h_b2b) & a_b2b, "away_b2b_only"),
            _regime_summary(oos_meta, preds, h_b2b & a_b2b, "both_b2b"),
        ],
        "by_missing_star_ppg": [
            _regime_summary(oos_meta, preds, miss_star < 10.0, "low_missing_star_lt_10"),
            _regime_summary(
                oos_meta, preds, (miss_star >= 10.0) & (miss_star < 25.0), "mod_missing_star_10_25"
            ),
            _regime_summary(oos_meta, preds, miss_star >= 25.0, "heavy_missing_star_ge_25"),
        ],
    }

    # Edge-magnitude buckets across all (game, prop) pairs (for selective skipping analysis)
    edge_buckets = [
        ("edge_lt_0.02", 0.0, 0.02),
        ("edge_0.02_0.05", 0.02, 0.05),
        ("edge_0.05_0.10", 0.05, 0.10),
        ("edge_0.10_0.20", 0.10, 0.20),
        ("edge_ge_0.20", 0.20, 1.01),
    ]
    edge_rows: list[dict[str, Any]] = []
    all_y, all_m4, all_r4 = [], [], []
    for prop in ALL_PROPS:
        col = prop.value
        all_y.append(oos_meta[col].to_numpy(dtype=np.float64))
        all_m4.append(preds["m4_prop_model"][col].astype(np.float64) / 100.0)
        all_r4.append(preds["recent_400_clim"][col].astype(np.float64) / 100.0)
    cat_y = np.concatenate(all_y)
    cat_m4 = np.concatenate(all_m4)
    cat_r4 = np.concatenate(all_r4)
    abs_edge = np.abs(cat_m4 - cat_r4)
    for label, lo, hi in edge_buckets:
        m = (abs_edge >= lo) & (abs_edge < hi)
        if int(m.sum()) == 0:
            continue
        b_m4 = compute_brier(cat_y[m], cat_m4[m])
        b_r4 = compute_brier(cat_y[m], cat_r4[m])
        edge_rows.append(
            {
                "regime": label,
                "n_predictions": int(m.sum()),
                "frac_predictions": round(float(m.mean()), 4),
                "brier_m4": round(b_m4, 6),
                "brier_rec400": round(b_r4, 6),
                "skill_pts_vs_rec400": round((b_r4 - b_m4) * 100.0, 4),
            }
        )
    regimes["by_edge_vs_rec400_all_props"] = edge_rows
    return regimes


def analyze_missing_feed_stress(
    oos_meta: pd.DataFrame,
    preds: dict[str, dict[str, np.ndarray]],
) -> dict[str, Any]:
    """Quantify M4 Brier degradation when live feeds (spread, total, officials) are missing."""
    scenarios = {
        "missing_spread_elo_fallback": "m4_stress_no_spread",
        "missing_total_feed": "m4_stress_no_total",
        "missing_officials_feed": "m4_stress_no_refs",
    }
    out: dict[str, Any] = {}
    for label, key in scenarios.items():
        per_prop: dict[str, Any] = {}
        deltas: list[float] = []
        base_briers: list[float] = []
        stress_briers: list[float] = []
        for prop in ALL_PROPS:
            col = prop.value
            y = oos_meta[col].to_numpy(dtype=np.float64)
            p_base = preds["m4_prop_model"][col].astype(np.float64) / 100.0
            p_stress = preds[key][col].astype(np.float64) / 100.0
            b_base = compute_brier(y, p_base)
            b_stress = compute_brier(y, p_stress)
            delta_pts = (b_base - b_stress) * 100.0  # negative = degradation
            base_briers.append(b_base)
            stress_briers.append(b_stress)
            deltas.append(delta_pts)
            if abs(delta_pts) >= 1e-4:
                per_prop[col] = {
                    "brier_base": round(b_base, 6),
                    "brier_stress": round(b_stress, 6),
                    "delta_pts": round(delta_pts, 4),
                }
        out[label] = {
            "mean_brier_base": round(float(np.mean(base_briers)), 6),
            "mean_brier_stress": round(float(np.mean(stress_briers)), 6),
            "mean_delta_pts": round(float(np.mean(deltas)), 4),
            "affected_props": per_prop,
        }
    return out


def build_audit_report(
    data_dir: Path,
    artifacts_dir: Path,
) -> dict[str, Any]:
    """Execute complete audit and return JSON-serializable report dict."""
    t0 = time.perf_counter()
    games_df = pd.read_parquet(data_dir / "games_and_labels.parquet")
    features_df = pd.read_parquet(data_dir / "pregame_features.parquet")
    feature_names = [c for c in features_df.columns if c != "game_id"]

    merged_df = (
        games_df.merge(features_df, on="game_id", how="inner")
        .sort_values(["game_date_time", "game_id"])
        .reset_index(drop=True)
    )

    milestone_prog = load_milestone_progression(artifacts_dir)
    dry_run_audit = score_dry_run_submissions(artifacts_dir / "dry_run_submissions.json", games_df)
    post_cutoff_audit = score_post_cutoff_new_games(
        merged_df, feature_names, cutoff_date="2026-12-10"
    )

    oos_meta, preds, fold_info = collect_walk_forward_oos(merged_df, feature_names)

    # Parity check against frozen Dec-13 milestone4_backtest.json (game_date <= 2026-12-10)
    dates_oos = pd.to_datetime(oos_meta["game_date"]).dt.tz_localize(None)
    m4_frozen_mask = (dates_oos <= pd.Timestamp("2026-12-10")).to_numpy()
    frozen_m4_briers = [
        compute_brier(
            oos_meta[p.value].to_numpy(dtype=np.float64)[m4_frozen_mask],
            preds["m4_prop_model"][p.value][m4_frozen_mask].astype(np.float64) / 100.0,
        )
        for p in ALL_PROPS
    ]
    frozen_m4_eces = [
        compute_ece(
            oos_meta[p.value].to_numpy(dtype=np.float64)[m4_frozen_mask],
            preds["m4_prop_model"][p.value][m4_frozen_mask].astype(np.float64) / 100.0,
        )
        for p in ALL_PROPS
    ]

    # Full per-prop error anatomy
    per_prop_anatomy: dict[str, Any] = {}
    all_miss_records: list[dict[str, Any]] = []
    game_brier_sum = np.zeros(len(oos_meta), dtype=np.float64)

    for prop in ALL_PROPS:
        col = prop.value
        y = oos_meta[col].to_numpy(dtype=np.float64)
        p_int = preds["m4_prop_model"][col]
        p = p_int.astype(np.float64) / 100.0
        p_raw = preds["m4_raw"][col]
        p_clim = preds["climatology"][col].astype(np.float64) / 100.0
        p_r4 = preds["recent_400_clim"][col].astype(np.float64) / 100.0
        p_m3 = preds["m3_prop_model"][col].astype(np.float64) / 100.0

        b_m4 = compute_brier(y, p)
        b_raw = compute_brier(y, p_raw)
        b_clim = compute_brier(y, p_clim)
        b_r4 = compute_brier(y, p_r4)
        b_m3 = compute_brier(y, p_m3)
        ece = compute_ece(y, p, n_bins=10)

        sq_err = (y - p) ** 2
        game_brier_sum += sq_err

        murphy = compute_murphy_decomposition(y, p, n_bins=10)
        cal_diag = compute_calibration_diagnostics(y, p)
        rel_bins = compute_reliability_bins(y, p, n_bins=10)
        base_rate = float(y.mean())

        per_prop_anatomy[col] = {
            "n_games": int(len(y)),
            "base_rate": round(base_rate, 5),
            "mean_pred": round(float(p.mean()), 5),
            "bias_pred_minus_obs": round(float(p.mean() - base_rate), 5),
            "brier_int": round(b_m4, 6),
            "brier_raw": round(b_raw, 6),
            "quantization_cost_pts": round((b_raw - b_m4) * 100.0, 5),
            "ece_10": round(ece, 6),
            "skill_pts_vs_clim": round((b_clim - b_m4) * 100.0, 4),
            "skill_pts_vs_rec400": round((b_r4 - b_m4) * 100.0, 4),
            "skill_pts_vs_m3": round((b_m3 - b_m4) * 100.0, 4),
            "murphy": murphy,
            "calibration": cal_diag,
            "sharpness": {
                "pred_std": round(float(np.std(p)), 5),
                "pred_min_int": int(p_int.min()),
                "pred_p05_int": int(np.percentile(p_int, 5)),
                "pred_p25_int": int(np.percentile(p_int, 25)),
                "pred_p50_int": int(np.percentile(p_int, 50)),
                "pred_p75_int": int(np.percentile(p_int, 75)),
                "pred_p95_int": int(np.percentile(p_int, 95)),
                "pred_max_int": int(p_int.max()),
                "frac_extreme_lt15_or_gt85": round(float(np.mean((p_int < 15) | (p_int > 85))), 4),
                "frac_near_base_rate_3pct": round(
                    float(np.mean(np.abs(p - base_rate) < 0.03)), 4
                ),
            },
            "reliability_bins": rel_bins,
        }

        # Top 5 worst misses per prop for global worst-misses pool
        worst_idx = np.argsort(sq_err)[::-1][:10]
        for idx in worst_idx:
            row = oos_meta.iloc[int(idx)]
            all_miss_records.append(
                {
                    "game_id": str(row["game_id"]),
                    "game_date": str(pd.Timestamp(row["game_date"]).date()),
                    "season": int(row["season"]),
                    "matchup": f"{row['away_abbreviation']}@{row['home_abbreviation']}",
                    "score": f"{int(row['away_score'])}-{int(row['home_score'])}",
                    "market_home_spread": _safe_float(row["market_home_spread"], 2),
                    "market_total": _safe_float(row["market_total"], 2),
                    "prop_id": col,
                    "pred_int": int(p_int[idx]),
                    "actual": int(y[idx]),
                    "brier": round(float(sq_err[idx]), 6),
                }
            )

    all_miss_records.sort(key=lambda r: r["brier"], reverse=True)
    top_25_misses = all_miss_records[:25]

    mean_game_brier = game_brier_sum / len(ALL_PROPS)
    worst_game_idx = np.argsort(mean_game_brier)[::-1][:15]
    worst_games: list[dict[str, Any]] = []
    for idx in worst_game_idx:
        row = oos_meta.iloc[int(idx)]
        worst_games.append(
            {
                "game_id": str(row["game_id"]),
                "game_date": str(pd.Timestamp(row["game_date"]).date()),
                "season": int(row["season"]),
                "matchup": f"{row['away_abbreviation']}@{row['home_abbreviation']}",
                "score": f"{int(row['away_score'])}-{int(row['home_score'])}",
                "market_home_spread": _safe_float(row["market_home_spread"], 2),
                "market_total": _safe_float(row["market_total"], 2),
                "mean_10prop_brier": round(float(mean_game_brier[idx]), 6),
                "home_win_pred": int(preds["m4_prop_model"]["home_win"][idx]),
                "home_win_actual": int(row["home_win"]),
            }
        )

    regimes = analyze_regimes(oos_meta, preds)
    stress_tests = analyze_missing_feed_stress(oos_meta, preds)

    overall_m4_brier = float(np.mean([v["brier_int"] for v in per_prop_anatomy.values()]))
    overall_m4_ece = float(np.mean([v["ece_10"] for v in per_prop_anatomy.values()]))
    overall_rel = float(np.mean([v["murphy"]["reliability"] for v in per_prop_anatomy.values()]))
    overall_res = float(np.mean([v["murphy"]["resolution"] for v in per_prop_anatomy.values()]))
    overall_unc = float(np.mean([v["murphy"]["uncertainty"] for v in per_prop_anatomy.values()]))

    # Rank props by biggest headroom: low skill vs rec400 + high reliability error + high raw Brier
    opportunities = sorted(
        [
            {
                "prop_id": col,
                "brier_int": v["brier_int"],
                "ece_10": v["ece_10"],
                "skill_pts_vs_rec400": v["skill_pts_vs_rec400"],
                "reliability_pts": round(v["murphy"]["reliability"] * 100.0, 4),
                "resolution_pts": round(v["murphy"]["resolution"] * 100.0, 4),
                "logit_slope": v["calibration"]["logit_slope"],
                "oracle_temp_gain_pts": v["calibration"]["oracle_temp_gain_pts"],
                "pred_std": v["sharpness"]["pred_std"],
            }
            for col, v in per_prop_anatomy.items()
        ],
        key=lambda r: (r["brier_int"], -r["skill_pts_vs_rec400"]),
        reverse=True,
    )

    elapsed = time.perf_counter() - t0
    return {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(elapsed, 2),
        "dataset_snapshot": {
            "total_games": int(len(merged_df)),
            "n_features": int(len(feature_names)),
            "date_min": str(pd.to_datetime(merged_df["game_date"]).min().date()),
            "date_max": str(pd.to_datetime(merged_df["game_date"]).max().date()),
            "games_by_season": {
                str(int(k)): int(v)
                for k, v in merged_df["season"].value_counts().sort_index().items()
            },
            "parity_check_thru_2026_12_10": {
                "n_games": int(m4_frozen_mask.sum()),
                "mean_brier_int": round(float(np.mean(frozen_m4_briers)), 6),
                "mean_ece_10": round(float(np.mean(frozen_m4_eces)), 6),
                "milestone4_artifact_mean_brier": milestone_prog.get("milestone4", {})
                .get("models", {})
                .get("m4_prop_model", {})
                .get("mean_brier_int"),
            },
        },
        "sportspredict_api_note": {
            "read_only_get_methods": [
                "SportsPredictClient.list_predictions(lobby_id) -> GET /predictions",
                "SportsPredictClient.list_results(lobby_id) -> GET /results",
            ],
            "called": False,
            "reason": (
                "Sandbox blocks outbound network and credentials in .env are untouched by policy. "
                "Audit evaluated local dry_run_submissions.json (13 completed games), 14 newly "
                "completed post-Dec-10 games, and full 17-fold chronological walk-forward OOS."
            ),
        },
        "milestone_progression": milestone_prog,
        "dry_run_submissions_audit": dry_run_audit,
        "post_cutoff_new_games_audit": post_cutoff_audit,
        "m4_oos_walk_forward": {
            "fold_info": fold_info,
            "overall": {
                "mean_brier_int": round(overall_m4_brier, 6),
                "mean_ece_10": round(overall_m4_ece, 6),
                "mean_murphy_uncertainty": round(overall_unc, 6),
                "mean_murphy_resolution": round(overall_res, 6),
                "mean_murphy_reliability": round(overall_rel, 6),
                "mean_skill_pts_vs_clim": round(
                    float(np.mean([v["skill_pts_vs_clim"] for v in per_prop_anatomy.values()])), 4
                ),
                "mean_skill_pts_vs_rec400": round(
                    float(np.mean([v["skill_pts_vs_rec400"] for v in per_prop_anatomy.values()])), 4
                ),
            },
            "per_prop": per_prop_anatomy,
            "worst_25_prop_misses": top_25_misses,
            "worst_15_games": worst_games,
            "regimes": regimes,
            "missing_feed_stress_tests": stress_tests,
            "ranked_opportunities": opportunities,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit past predictions and M4 OOS error anatomy.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/past_predictions_audit.json"),
    )
    args = parser.parse_args(argv)

    report = build_audit_report(args.data_dir, args.artifacts_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, args.out)

    ov = report["m4_oos_walk_forward"]["overall"]
    dr = report["dry_run_submissions_audit"]
    pc = report["post_cutoff_new_games_audit"]
    print(f"Wrote audit report to {args.out} ({report['elapsed_seconds']}s)")
    print(
        f"Dry-run 2026-12-10 ({dr.get('n_matched_games', 0)} games): "
        f"mean_brier={dr.get('overall', {}).get('mean_brier')} "
        f"skill_vs_clim={dr.get('overall', {}).get('skill_pts_vs_clim'):+.4f}pts"
    )
    if pc.get("n_games", 0) > 0:
        print(
            f"Post-Dec-10 new games ({pc['n_games']} games, {pc['game_dates']}): "
            f"M4={pc['models']['m4_prop_model']['mean_brier']:.6f} "
            f"M3={pc['models']['m3_prop_model']['mean_brier']:.6f} "
            f"M2={pc['models']['m2_prop_ensemble']['mean_brier']:.6f} "
            f"REC400={pc['models']['recent_400_clim']['mean_brier']:.6f}"
        )
    n_oos = report["m4_oos_walk_forward"]["fold_info"]["n_games_per_prop"]
    print(
        f"Full 17-fold M4 OOS ({n_oos} games): "
        f"brier={ov['mean_brier_int']:.6f} ece={ov['mean_ece_10']:.6f} "
        f"rel={ov['mean_murphy_reliability']:.6f} res={ov['mean_murphy_resolution']:.6f} "
        f"skill_vs_rec400={ov['mean_skill_pts_vs_rec400']:+.4f}pts"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
