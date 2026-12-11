"""Exact Schedule A 10-prop label builder from NBA schedules, box scores, and PBP."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from nba_forecast.contracts import ALL_PROPS, PropId

LABEL_COLUMNS: tuple[str, ...] = tuple(p.value for p in ALL_PROPS)


def filter_regular_season_schedule(schedule_df: pd.DataFrame) -> pd.DataFrame:
    """Keep only completed standard regular-season NBA games."""
    mask = (
        (schedule_df["season_type"] == 2)
        & (schedule_df["status_type_completed"] == True)  # noqa: E712
        & (schedule_df["type_abbreviation"] == "STD")
    )
    cols = [
        "game_id",
        "season",
        "game_date",
        "game_date_time",
        "home_id",
        "away_id",
        "home_abbreviation",
        "away_abbreviation",
        "home_score",
        "away_score",
        "neutral_site",
    ]
    out = schedule_df.loc[mask, cols].drop_duplicates(subset=["game_id"]).copy()
    out["game_date"] = pd.to_datetime(out["game_date"]).dt.tz_localize(None)
    out["game_date_time"] = pd.to_datetime(out["game_date_time"], utc=True)
    return out.sort_values(["game_date_time", "game_id"]).reset_index(drop=True)


def compute_team_box_labels(games_df: pd.DataFrame, team_box_df: pd.DataFrame) -> pd.DataFrame:
    """Compute home_win, home_more_turnovers, and home_more_personal_fouls."""
    valid_ids = set(games_df["game_id"])
    tb = team_box_df[team_box_df["game_id"].isin(valid_ids)].drop_duplicates(
        subset=["game_id", "team_home_away"]
    ).copy()
    if "turnovers" in tb.columns:
        tb["total_turnovers"] = tb["total_turnovers"].fillna(tb["turnovers"])

    home = tb[tb["team_home_away"] == "home"][
        ["game_id", "team_score", "total_turnovers", "fouls"]
    ].rename(
        columns={
            "team_score": "tb_home_score",
            "total_turnovers": "home_turnovers",
            "fouls": "home_fouls",
        }
    )
    away = tb[tb["team_home_away"] == "away"][
        ["game_id", "team_score", "total_turnovers", "fouls"]
    ].rename(
        columns={
            "team_score": "tb_away_score",
            "total_turnovers": "away_turnovers",
            "fouls": "away_fouls",
        }
    )

    merged = games_df[["game_id"]].merge(home, on="game_id", how="left").merge(
        away, on="game_id", how="left"
    )
    merged[PropId.HOME_WIN.value] = (merged["tb_home_score"] > merged["tb_away_score"]).astype(
        "int8"
    )
    merged[PropId.HOME_MORE_TURNOVERS.value] = (
        merged["home_turnovers"] > merged["away_turnovers"]
    ).astype("int8")
    merged[PropId.HOME_MORE_PERSONAL_FOULS.value] = (
        merged["home_fouls"] > merged["away_fouls"]
    ).astype("int8")
    return merged


def compute_player_box_labels(
    games_df: pd.DataFrame,
    player_box_df: pd.DataFrame,
    home_win_series: pd.Series,
) -> pd.DataFrame:
    """Compute double-doubles, bench scoring, 30+ pts, 5+ 3PM, and losing-team 25+ pts."""
    valid_ids = set(games_df["game_id"])
    pb = player_box_df[player_box_df["game_id"].isin(valid_ids)].copy()

    # Fill NaNs for DNP players so stat checks are safe
    stat_cols = [
        "points",
        "rebounds",
        "assists",
        "steals",
        "blocks",
        "three_point_field_goals_made",
    ]
    for col in stat_cols:
        pb[col] = pd.to_numeric(pb[col], errors="coerce").fillna(0)

    dd_cats = (
        (pb["points"] >= 10).astype(int)
        + (pb["rebounds"] >= 10).astype(int)
        + (pb["assists"] >= 10).astype(int)
        + (pb["steals"] >= 10).astype(int)
        + (pb["blocks"] >= 10).astype(int)
    )
    pb["is_dd"] = (dd_cats >= 2).astype(int)
    pb["bench_pts"] = np.where(pb["starter"] == False, pb["points"], 0)  # noqa: E712

    game_agg = pb.groupby("game_id", as_index=False).agg(
        n_double_doubles=("is_dd", "sum"),
        max_pts=("points", "max"),
        max_3pm=("three_point_field_goals_made", "max"),
    )

    team_bench = pb.groupby(["game_id", "team_id"], as_index=False).agg(
        bench_pts=("bench_pts", "sum"),
        team_max_pts=("points", "max"),
    )

    base = games_df[["game_id", "home_id", "away_id"]].copy()
    base["home_win"] = home_win_series.values
    base["losing_team_id"] = np.where(base["home_win"] == 1, base["away_id"], base["home_id"])

    home_bench = team_bench[["game_id", "team_id", "bench_pts"]].rename(
        columns={"team_id": "home_id", "bench_pts": "home_bench_pts"}
    )
    away_bench = team_bench[["game_id", "team_id", "bench_pts"]].rename(
        columns={"team_id": "away_id", "bench_pts": "away_bench_pts"}
    )
    losing_pts = team_bench[["game_id", "team_id", "team_max_pts"]].rename(
        columns={"team_id": "losing_team_id", "team_max_pts": "losing_team_max_pts"}
    )

    out = (
        base.merge(game_agg, on="game_id", how="left")
        .merge(home_bench, on=["game_id", "home_id"], how="left")
        .merge(away_bench, on=["game_id", "away_id"], how="left")
        .merge(losing_pts, on=["game_id", "losing_team_id"], how="left")
    )

    out[PropId.TWO_PLUS_DOUBLE_DOUBLES.value] = (out["n_double_doubles"] >= 2).astype("int8")
    out[PropId.HOME_BENCH_OUTSCORES_AWAY.value] = (
        out["home_bench_pts"] > out["away_bench_pts"]
    ).astype("int8")
    out[PropId.ANY_PLAYER_30_PLUS_PTS.value] = (out["max_pts"] >= 30).astype("int8")
    out[PropId.ANY_PLAYER_5_PLUS_3PM.value] = (out["max_3pm"] >= 5).astype("int8")
    out[PropId.LOSING_TEAM_PLAYER_25_PLUS_PTS.value] = (
        out["losing_team_max_pts"] >= 25
    ).astype("int8")

    return out[
        [
            "game_id",
            PropId.TWO_PLUS_DOUBLE_DOUBLES.value,
            PropId.HOME_BENCH_OUTSCORES_AWAY.value,
            PropId.ANY_PLAYER_30_PLUS_PTS.value,
            PropId.ANY_PLAYER_5_PLUS_3PM.value,
            PropId.LOSING_TEAM_PLAYER_25_PLUS_PTS.value,
            "home_bench_pts",
            "away_bench_pts",
        ]
    ]


def compute_pbp_labels(games_df: pd.DataFrame, pbp_df: pd.DataFrame) -> pd.DataFrame:
    """Compute both_score_25_q1 and both_lead_q4 strictly from regulation PBP."""
    valid_ids = set(games_df["game_id"])
    cols = ["game_id", "period_number", "sequence_number", "home_score", "away_score"]
    pbp = pbp_df.loc[pbp_df["game_id"].isin(valid_ids), cols].copy()
    pbp = pbp.sort_values(["game_id", "period_number", "sequence_number"], kind="mergesort")

    # Q1 ending score: last event of period 1 per game
    q1 = pbp[pbp["period_number"] == 1].groupby("game_id", as_index=False).last()
    q1 = q1[["game_id", "home_score", "away_score"]].rename(
        columns={"home_score": "home_q1_pts", "away_score": "away_q1_pts"}
    )

    # Opening Q4 state: end of period <= 3 per game
    pre_q4 = (
        pbp[pbp["period_number"] <= 3]
        .groupby("game_id", as_index=False)
        .last()[["game_id", "home_score", "away_score"]]
        .assign(
            open_home_led=lambda d: d["home_score"] > d["away_score"],
            open_away_led=lambda d: d["away_score"] > d["home_score"],
            q3_abs_margin=lambda d: (d["home_score"] - d["away_score"]).abs(),
        )[["game_id", "open_home_led", "open_away_led", "q3_abs_margin"]]
    )

    # Regulation Q4 events only (exclude period >= 5 OT)
    q4 = pbp[pbp["period_number"] == 4].assign(
        q4_home_led=lambda d: d["home_score"] > d["away_score"],
        q4_away_led=lambda d: d["away_score"] > d["home_score"],
    )
    q4_agg = q4.groupby("game_id", as_index=False).agg(
        q4_home_led=("q4_home_led", "any"),
        q4_away_led=("q4_away_led", "any"),
    )

    out = (
        games_df[["game_id"]]
        .merge(q1, on="game_id", how="left")
        .merge(pre_q4, on="game_id", how="left")
        .merge(q4_agg, on="game_id", how="left")
    )
    home_led = (
        out["open_home_led"].astype("boolean").fillna(False)
        | out["q4_home_led"].astype("boolean").fillna(False)
    )
    away_led = (
        out["open_away_led"].astype("boolean").fillna(False)
        | out["q4_away_led"].astype("boolean").fillna(False)
    )

    out[PropId.BOTH_SCORE_25_Q1.value] = (
        (out["home_q1_pts"] >= 25) & (out["away_q1_pts"] >= 25)
    ).astype("int8")
    out[PropId.BOTH_LEAD_Q4.value] = (home_led & away_led).astype("int8")

    return out[
        [
            "game_id",
            PropId.BOTH_SCORE_25_Q1.value,
            PropId.BOTH_LEAD_Q4.value,
            "home_q1_pts",
            "away_q1_pts",
            "q3_abs_margin",
        ]
    ]


def build_games_and_labels(
    schedule_df: pd.DataFrame,
    team_box_df: pd.DataFrame,
    player_box_df: pd.DataFrame,
    pbp_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build the complete game-level dataset with all 10 Schedule A binary labels."""
    games = filter_regular_season_schedule(schedule_df)
    tb_labels = compute_team_box_labels(games, team_box_df)
    pb_labels = compute_player_box_labels(
        games, player_box_df, tb_labels[PropId.HOME_WIN.value]
    )
    pbp_labels = compute_pbp_labels(games, pbp_df)

    merged = (
        games.merge(tb_labels, on="game_id", how="inner")
        .merge(pb_labels, on="game_id", how="inner")
        .merge(pbp_labels, on="game_id", how="inner")
    )
    for col in LABEL_COLUMNS:
        if merged[col].isna().any():
            raise ValueError(f"NaN found in label column {col}")
    return merged


def load_raw_and_build_labels(
    seasons: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026, 2027),
    raw_dir: Path = Path("data/raw"),
    out_path: Path = Path("data/processed/games_and_labels.parquet"),
) -> pd.DataFrame:
    """Load raw seasonal Parquet files per season to keep memory bounded, then save labels."""
    frames: list[pd.DataFrame] = []
    for season in seasons:
        sched = pd.read_parquet(raw_dir / "schedule" / f"{season}.parquet")
        tb = pd.read_parquet(raw_dir / "team_box" / f"{season}.parquet")
        pb = pd.read_parquet(raw_dir / "player_box" / f"{season}.parquet")
        pbp = pd.read_parquet(
            raw_dir / "pbp" / f"{season}.parquet",
            columns=["game_id", "period_number", "sequence_number", "home_score", "away_score"],
        )
        frames.append(build_games_and_labels(sched, tb, pb, pbp))

    full = pd.concat(frames, ignore_index=True)
    full = full.sort_values(["game_date_time", "game_id"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".parquet.tmp")
    full.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, out_path)
    return full
