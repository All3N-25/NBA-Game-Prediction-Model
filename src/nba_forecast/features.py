"""Strictly causal pre-game feature engineering for Schedule A 10-prop models."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.stats import norm

from nba_forecast.contracts import PropId
from nba_forecast.features_player import build_player_pregame_features


def _elo_expected(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def _compute_pregame_elo(
    games_df: pd.DataFrame,
    *,
    base_elo: float = 1500.0,
    home_adv: float = 65.0,
    k_factor: float = 20.0,
    season_reversion: float = 0.25,
) -> pd.DataFrame:
    """Compute strictly pre-game Elo ratings updated only after each game finishes."""
    elos: dict[int, float] = {}
    last_season: dict[int, int] = {}

    home_elos = np.empty(len(games_df), dtype=np.float64)
    away_elos = np.empty(len(games_df), dtype=np.float64)
    elo_probs = np.empty(len(games_df), dtype=np.float64)

    for idx, row in enumerate(games_df.itertuples(index=False)):
        season = int(row.season)
        hid = int(row.home_id)
        aid = int(row.away_id)

        for tid in (hid, aid):
            if tid not in elos:
                elos[tid] = base_elo
                last_season[tid] = season
            elif last_season[tid] != season:
                elos[tid] = elos[tid] * (1.0 - season_reversion) + base_elo * season_reversion
                last_season[tid] = season

        h_elo = elos[hid]
        a_elo = elos[aid]
        home_elos[idx] = h_elo
        away_elos[idx] = a_elo

        adj = 0.0 if bool(getattr(row, "neutral_site", False)) else home_adv
        p_home = _elo_expected(h_elo + adj, a_elo)
        elo_probs[idx] = p_home

        # Update only AFTER recording pre-game values
        outcome = float(row.home_win)
        margin = abs(float(row.home_score) - float(row.away_score))
        mov_mult = np.log1p(margin) * (2.2 / ((abs(h_elo + adj - a_elo) * 0.001) + 2.2))
        delta = k_factor * mov_mult * (outcome - p_home)
        elos[hid] = h_elo + delta
        elos[aid] = a_elo - delta

    return pd.DataFrame(
        {
            "game_id": games_df["game_id"].values,
            "home_elo": home_elos,
            "away_elo": away_elos,
            "elo_diff": home_elos - away_elos,
            "elo_home_prob": elo_probs,
        }
    )


def _build_team_game_rows(
    games_df: pd.DataFrame,
    team_box_df: pd.DataFrame,
    player_box_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create one row per (game_id, team_id) with box-score stats for causal rolling."""
    valid_ids = set(games_df["game_id"])
    tb = team_box_df[team_box_df["game_id"].isin(valid_ids)].drop_duplicates(
        subset=["game_id", "team_id"]
    ).copy()
    if "turnovers" in tb.columns:
        tb["total_turnovers"] = tb["total_turnovers"].fillna(tb["turnovers"])
    pb = player_box_df[player_box_df["game_id"].isin(valid_ids)].copy()
    stat_cols = (
        "points",
        "rebounds",
        "assists",
        "steals",
        "blocks",
        "three_point_field_goals_made",
    )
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
    pb["is_30"] = (pb["points"] >= 30).astype(int)
    pb["is_5_3pm"] = (pb["three_point_field_goals_made"] >= 5).astype(int)
    pb["is_25"] = (pb["points"] >= 25).astype(int)

    # Team-level starter vs. bench decomposition from player box (shifted strictly by 1 game later)
    is_bench = pb["starter"] == False  # noqa: E712
    pb["starter_pts"] = np.where(~is_bench, pb["points"], 0.0)
    for col in ("field_goals_attempted", "free_throws_attempted", "turnovers", "fouls"):
        if col in pb.columns:
            vals = pd.to_numeric(pb[col], errors="coerce").fillna(0.0)
        else:
            vals = pd.Series(np.nan, index=pb.index, dtype=np.float64)
        pb[f"_pb_{col}"] = vals
        pb[f"_pb_bench_{col}"] = np.where(is_bench, vals, 0.0)
        pb[f"_pb_starter_{col}"] = np.where(~is_bench, vals, 0.0)

    has_pb_fga = "field_goals_attempted" in pb.columns
    has_pb_fta = "free_throws_attempted" in pb.columns
    has_pb_tov = "turnovers" in pb.columns
    has_pb_fouls = "fouls" in pb.columns

    team_player_agg = pb.groupby(["game_id", "team_id"], as_index=False).agg(
        team_dd_count=("is_dd", "sum"),
        team_has_30=("is_30", "max"),
        team_has_5_3pm=("is_5_3pm", "max"),
        team_has_25=("is_25", "max"),
        starter_pts=("starter_pts", "sum"),
        _pb_b_fga=("_pb_bench_field_goals_attempted", "sum"),
        _pb_t_fga=("_pb_field_goals_attempted", "sum"),
        _pb_b_fta=("_pb_bench_free_throws_attempted", "sum"),
        _pb_t_fta=("_pb_free_throws_attempted", "sum"),
        _pb_b_tov=("_pb_bench_turnovers", "sum"),
        _pb_t_tov=("_pb_turnovers", "sum"),
        _pb_s_fouls=("_pb_starter_fouls", "sum"),
        _pb_t_fouls=("_pb_fouls", "sum"),
    )
    if has_pb_fga:
        team_player_agg["bench_fga_share"] = (
            team_player_agg["_pb_b_fga"] / team_player_agg["_pb_t_fga"].clip(lower=40.0)
        ).clip(0.0, 0.70)
    else:
        team_player_agg["bench_fga_share"] = np.nan

    if has_pb_fga and has_pb_fta and has_pb_tov:
        b_usg = (
            team_player_agg["_pb_b_fga"]
            + 0.44 * team_player_agg["_pb_b_fta"]
            + team_player_agg["_pb_b_tov"]
        )
        t_usg = (
            team_player_agg["_pb_t_fga"]
            + 0.44 * team_player_agg["_pb_t_fta"]
            + team_player_agg["_pb_t_tov"]
        ).clip(lower=50.0)
        team_player_agg["bench_usage_share"] = (b_usg / t_usg).clip(0.0, 0.70)
    else:
        team_player_agg["bench_usage_share"] = np.nan

    if has_pb_fouls:
        team_player_agg["starter_foul_share"] = (
            team_player_agg["_pb_s_fouls"] / team_player_agg["_pb_t_fouls"].clip(lower=5.0)
        ).clip(0.20, 1.0)
    else:
        team_player_agg["starter_foul_share"] = np.nan

    team_player_agg = team_player_agg[
        [
            "game_id",
            "team_id",
            "team_dd_count",
            "team_has_30",
            "team_has_5_3pm",
            "team_has_25",
            "starter_pts",
            "bench_fga_share",
            "bench_usage_share",
            "starter_foul_share",
        ]
    ]
    opp_starter_agg = team_player_agg[["game_id", "team_id", "starter_pts"]].rename(
        columns={"team_id": "opp_id", "starter_pts": "opp_starter_pts"}
    )

    # Map game-level Q1, bench, and Q4-lead-change context to each team row
    home_rows = games_df[
        [
            "game_id",
            "season",
            "game_date",
            "game_date_time",
            "home_id",
            "away_id",
            "home_score",
            "away_score",
            "home_q1_pts",
            "away_q1_pts",
            "home_bench_pts",
            "away_bench_pts",
            PropId.BOTH_LEAD_Q4.value,
        ]
    ].rename(
        columns={
            "home_id": "team_id",
            "away_id": "opp_id",
            "home_score": "pts_for",
            "away_score": "pts_against",
            "home_q1_pts": "q1_for",
            "away_q1_pts": "q1_against",
            "home_bench_pts": "bench_for",
            "away_bench_pts": "bench_against",
        }
    )
    home_rows["is_home"] = 1

    away_rows = games_df[
        [
            "game_id",
            "season",
            "game_date",
            "game_date_time",
            "away_id",
            "home_id",
            "away_score",
            "home_score",
            "away_q1_pts",
            "home_q1_pts",
            "away_bench_pts",
            "home_bench_pts",
            PropId.BOTH_LEAD_Q4.value,
        ]
    ].rename(
        columns={
            "away_id": "team_id",
            "home_id": "opp_id",
            "away_score": "pts_for",
            "home_score": "pts_against",
            "away_q1_pts": "q1_for",
            "home_q1_pts": "q1_against",
            "away_bench_pts": "bench_for",
            "home_bench_pts": "bench_against",
        }
    )
    away_rows["is_home"] = 0

    long = pd.concat([home_rows, away_rows], ignore_index=True)

    base_tb_cols = [
        "game_id",
        "team_id",
        "total_turnovers",
        "fouls",
        "three_point_field_goals_made",
        "three_point_field_goals_attempted",
        "field_goals_attempted",
        "free_throws_attempted",
        "offensive_rebounds",
    ]
    opt_tb_cols = [
        "steals",
        "points_in_paint",
        "fast_break_points",
        "assists",
        "total_rebounds",
        "largest_lead",
        "blocks",
        "field_goals_made",
    ]
    present_opt = [c for c in opt_tb_cols if c in tb.columns]
    tb_cols = tb[base_tb_cols + present_opt].rename(
        columns={
            "total_turnovers": "tov",
            "three_point_field_goals_made": "fg3m",
            "three_point_field_goals_attempted": "fg3a",
            "field_goals_attempted": "fga",
            "free_throws_attempted": "fta",
            "offensive_rebounds": "oreb",
        }
    )
    for c in opt_tb_cols:
        if c not in tb_cols.columns:
            tb_cols[c] = np.nan
        else:
            tb_cols[c] = pd.to_numeric(tb_cols[c], errors="coerce")

    opp_tb = tb_cols.rename(
        columns={
            "team_id": "opp_id",
            "tov": "opp_tov",
            "fouls": "opp_fouls",
            "fg3m": "opp_fg3m",
            "fg3a": "opp_fg3a",
            "fga": "opp_fga",
            "fta": "opp_fta",
            "oreb": "opp_oreb",
            "steals": "opp_steals",
            "points_in_paint": "opp_points_in_paint",
            "fast_break_points": "opp_fast_break_points",
            "assists": "opp_assists",
            "total_rebounds": "opp_total_rebounds",
            "largest_lead": "opp_largest_lead",
            "blocks": "opp_blocks",
            "field_goals_made": "opp_field_goals_made",
        }
    )

    long = (
        long.merge(tb_cols, on=["game_id", "team_id"], how="left")
        .merge(opp_tb, on=["game_id", "opp_id"], how="left")
        .merge(team_player_agg, on=["game_id", "team_id"], how="left")
        .merge(opp_starter_agg, on=["game_id", "opp_id"], how="left")
    )

    long["win"] = (long["pts_for"] > long["pts_against"]).astype(np.float64)
    long["margin"] = (long["pts_for"] - long["pts_against"]).astype(np.float64)
    long["q1_ge25"] = (long["q1_for"] >= 25).astype(np.float64)
    long["q1_opp_ge25"] = (long["q1_against"] >= 25).astype(np.float64)
    if "q3_abs_margin" in games_df.columns:
        q3m = games_df[["game_id", "q3_abs_margin"]].drop_duplicates("game_id")
        long = long.merge(q3m, on="game_id", how="left")
    else:
        long["q3_abs_margin"] = np.abs(long["pts_for"] - long["pts_against"]) * 0.75
    # Standard possessions proxy: FGA - OREB + TOV + 0.44 * FTA
    long["pace_proxy"] = (
        long["fga"] - long["oreb"] + long["tov"] + 0.44 * long["fta"]
    ).astype(np.float64)
    pace_safe = long["pace_proxy"].clip(lower=60.0)
    fga_safe = long["fga"].clip(lower=50.0)
    opp_fga_safe = long["opp_fga"].clip(lower=50.0)
    long["tov_rate"] = long["tov"] / pace_safe
    long["opp_tov_rate"] = long["opp_tov"] / pace_safe
    long["foul_rate"] = long["fouls"] / pace_safe
    long["opp_foul_rate"] = long["opp_fouls"] / pace_safe
    long["fta_rate"] = long["fta"] / fga_safe
    long["opp_fta_rate"] = long["opp_fta"] / opp_fga_safe
    long["fg3a_rate"] = long["fg3a"] / fga_safe
    long["off_rtg"] = (long["pts_for"] / pace_safe) * 100.0
    long["def_rtg"] = (long["pts_against"] / pace_safe) * 100.0
    pts_safe = long["pts_for"].clip(lower=60.0)
    long["unforced_tov"] = (long["tov"] - long["opp_steals"]).clip(lower=0.0)
    long["efg_pct"] = (long["field_goals_made"] + 0.5 * long["fg3m"]) / fga_safe
    long["opp_efg_pct"] = (long["opp_field_goals_made"] + 0.5 * long["opp_fg3m"]) / opp_fga_safe
    long["opp_fg3_pct"] = long["opp_fg3m"] / long["opp_fg3a"].clip(lower=10.0)
    long["bench_pts_share"] = (long["bench_for"] / pts_safe).clip(0.0, 0.70)
    long["q3_close_5"] = (long["q3_abs_margin"] <= 5.0).astype(np.float64)
    long["q3_close_8"] = (long["q3_abs_margin"] <= 8.0).astype(np.float64)
    return long.sort_values(["team_id", "game_date_time", "game_id"]).reset_index(drop=True)


def _add_causal_team_rolling(long_df: pd.DataFrame) -> pd.DataFrame:
    """Shift all team stats strictly by 1 game before computing rolling/expanding means."""
    df = long_df.sort_values(["team_id", "game_date_time", "game_id"]).reset_index(drop=True)

    # Rest and schedule density are strictly pre-game (derived from prior game_date only)
    prev_date = df.groupby("team_id")["game_date"].shift(1)
    rest_days = (df["game_date"] - prev_date).dt.days.clip(lower=0, upper=14).fillna(7.0)
    df["rest_days"] = rest_days
    df["is_b2b"] = (rest_days <= 1.0).astype(np.float64)
    df["season_game_num"] = df.groupby(["team_id", "season"]).cumcount().astype(np.float64)

    # Games played in the prior 7 days (strictly prior to current game_date)
    dates_ns = df["game_date"].to_numpy(dtype="datetime64[D]")
    team_ids = df["team_id"].to_numpy()
    games_7d = np.zeros(len(df), dtype=np.float64)
    start = 0
    n = len(df)
    while start < n:
        end = start + 1
        tid = team_ids[start]
        while end < n and team_ids[end] == tid:
            end += 1
        tdates = dates_ns[start:end]
        for i in range(end - start):
            d_cur = tdates[i]
            cnt = 0
            for j in range(i - 1, -1, -1):
                diff = int((d_cur - tdates[j]).astype(int))
                if 0 < diff <= 7:
                    cnt += 1
                elif diff > 7:
                    break
            games_7d[start + i] = float(cnt)
        start = end
    df["games_last_7d"] = games_7d

    stat_cols = [
        "win",
        "margin",
        "pts_for",
        "pts_against",
        "pace_proxy",
        "q1_for",
        "q1_against",
        "q1_ge25",
        "q1_opp_ge25",
        "q3_abs_margin",
        "bench_for",
        "bench_against",
        "tov",
        "opp_tov",
        "fouls",
        "opp_fouls",
        "fta",
        "fg3m",
        "fg3a",
        "opp_fg3m",
        "team_dd_count",
        "team_has_30",
        "team_has_5_3pm",
        "team_has_25",
        PropId.BOTH_LEAD_Q4.value,
    ]

    feat_cols: list[str] = ["rest_days", "is_b2b", "season_game_num", "games_last_7d"]
    grouped = df.groupby("team_id", sort=False)

    new_cols: dict[str, pd.Series] = {}
    for col in stat_cols:
        shifted = grouped[col].shift(1)
        # Expanding (all prior games) + rolling 15 + rolling 5 across shifted series
        s_grp = shifted.groupby(df["team_id"], sort=False)
        exp_mean = s_grp.expanding(min_periods=1).mean().reset_index(level=0, drop=True)
        r15_mean = s_grp.rolling(15, min_periods=1).mean().reset_index(level=0, drop=True)
        r5_mean = s_grp.rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)

        c_exp = f"{col}_exp"
        c_r15 = f"{col}_r15"
        c_r5 = f"{col}_r5"
        new_cols[c_exp] = exp_mean
        new_cols[c_r15] = r15_mean
        new_cols[c_r5] = r5_mean
        feat_cols.extend([c_exp, c_r15, c_r5])

    for col in ("q1_for", "q1_against"):
        shifted = grouped[col].shift(1)
        s_grp = shifted.groupby(df["team_id"], sort=False)
        new_cols[f"{col}_std15"] = (
            s_grp.rolling(15, min_periods=2).std().reset_index(level=0, drop=True)
        )

    ewm_cols = (
        "tov",
        "opp_tov",
        "tov_rate",
        "opp_tov_rate",
        "steals",
        "opp_steals",
        "fouls",
        "opp_fouls",
        "foul_rate",
        "opp_foul_rate",
        "fta",
        "opp_fta",
        "fta_rate",
        "opp_fta_rate",
        "points_in_paint",
        "opp_points_in_paint",
        "fg3a_rate",
        "fg3a",
        "opp_fg3a",
        "pace_proxy",
        "off_rtg",
        "def_rtg",
        "q1_for",
        "q1_against",
        "bench_for",
        "bench_against",
        "total_rebounds",
        "opp_total_rebounds",
        "largest_lead",
        "fast_break_points",
        "assists",
    )
    for col in ewm_cols:
        shifted = grouped[col].shift(1)
        s_grp = shifted.groupby(df["team_id"], sort=False)
        new_cols[f"{col}_ewm25"] = s_grp.transform(
            lambda s: s.ewm(span=25, min_periods=1).mean()
        )
        new_cols[f"{col}_ewm60"] = s_grp.transform(
            lambda s: s.ewm(span=60, min_periods=1).mean()
        )

    extra_ewm_specs: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("opp_fast_break_points", (25,)),
        ("unforced_tov", (25, 60)),
        ("blocks", (25,)),
        ("starter_foul_share", (25,)),
        ("efg_pct", (60,)),
        ("opp_efg_pct", (60,)),
        ("opp_fg3_pct", (60,)),
        ("bench_pts_share", (25,)),
        ("bench_fga_share", (25,)),
        ("bench_usage_share", (10, 25)),
        ("starter_pts", (25,)),
        ("opp_starter_pts", (25,)),
        ("q3_close_5", (60,)),
        ("q3_close_8", (60,)),
    )
    for col, spans in extra_ewm_specs:
        shifted = grouped[col].shift(1)
        s_grp = shifted.groupby(df["team_id"], sort=False)
        for sp in spans:
            new_cols[f"{col}_ewm{sp}"] = s_grp.transform(
                lambda s, sp=sp: s.ewm(span=sp, min_periods=1).mean()
            )

    out = pd.concat(
        [
            df[["game_id", "team_id", "is_home"]],
            df[feat_cols[:4]],
            pd.DataFrame(new_cols, index=df.index),
        ],
        axis=1,
    )
    return out


def _compute_causal_referee_features(
    ordered_games: pd.DataFrame,
    team_box_df: pd.DataFrame,
    espn_context_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Compute strictly causal Empirical-Bayes referee crew foul tendencies per game."""
    valid_ids = set(ordered_games["game_id"])
    tb = team_box_df[team_box_df["game_id"].isin(valid_ids)].drop_duplicates(
        subset=["game_id", "team_id"]
    )
    foul_lookup: dict[tuple[int, int], float] = {}
    for row in tb[["game_id", "team_id", "fouls"]].itertuples(index=False):
        val = pd.to_numeric(row.fouls, errors="coerce")
        if pd.notna(val) and np.isfinite(val):
            foul_lookup[(int(row.game_id), int(row.team_id))] = float(val)

    crew_lookup: dict[int, tuple[str, ...]] = {}
    if espn_context_df is not None and "officials" in espn_context_df.columns:
        for row in espn_context_df[["game_id", "officials"]].drop_duplicates("game_id").itertuples(
            index=False
        ):
            raw_off = row.officials
            if pd.notna(raw_off) and str(raw_off).strip():
                names = tuple(p.strip() for p in str(raw_off).split("|") if p.strip())
                if names:
                    crew_lookup[int(row.game_id)] = names

    n_games = len(ordered_games)
    out: dict[str, np.ndarray] = {
        "ref_crew_known": np.zeros(n_games, dtype=np.float64),
        "ref_crew_foul_diff_eb": np.zeros(n_games, dtype=np.float64),
        "ref_crew_total_fouls_eb": np.zeros(n_games, dtype=np.float64),
        "ref_crew_home_more_fouls_eb": np.zeros(n_games, dtype=np.float64),
        "ref_crew_chief_foul_diff_eb": np.zeros(n_games, dtype=np.float64),
        "ref_crew_max_abs_foul_diff_eb": np.zeros(n_games, dtype=np.float64),
        "ref_crew_min_games": np.zeros(n_games, dtype=np.float64),
        "ref_crew_foul_diff_delta": np.zeros(n_games, dtype=np.float64),
        "ref_crew_total_fouls_delta": np.zeros(n_games, dtype=np.float64),
    }

    prior_weight = 50.0
    lg_n = 0
    lg_diff_sum = 0.0
    lg_tot_sum = 0.0
    lg_hmf_sum = 0.0
    ref_n: dict[str, int] = {}
    ref_diff_sum: dict[str, float] = {}
    ref_tot_sum: dict[str, float] = {}
    ref_hmf_sum: dict[str, float] = {}

    for idx, row in enumerate(ordered_games.itertuples(index=False)):
        gid = int(row.game_id)
        hid = int(row.home_id)
        aid = int(row.away_id)

        prior_diff = lg_diff_sum / lg_n if lg_n > 0 else -0.4
        prior_tot = lg_tot_sum / lg_n if lg_n > 0 else 40.0
        prior_hmf = lg_hmf_sum / lg_n if lg_n > 0 else 0.45

        crew = crew_lookup.get(gid, ())
        if not crew:
            out["ref_crew_known"][idx] = 0.0
            out["ref_crew_foul_diff_eb"][idx] = prior_diff
            out["ref_crew_total_fouls_eb"][idx] = prior_tot
            out["ref_crew_home_more_fouls_eb"][idx] = prior_hmf
            out["ref_crew_chief_foul_diff_eb"][idx] = prior_diff
            out["ref_crew_max_abs_foul_diff_eb"][idx] = prior_diff
            out["ref_crew_min_games"][idx] = 0.0
            out["ref_crew_foul_diff_delta"][idx] = 0.0
            out["ref_crew_total_fouls_delta"][idx] = 0.0
        else:
            s_diffs: list[float] = []
            s_tots: list[float] = []
            s_hmfs: list[float] = []
            counts: list[int] = []
            for r in crew:
                rn = ref_n.get(r, 0)
                denom = rn + prior_weight
                counts.append(rn)
                s_diffs.append(
                    (ref_diff_sum.get(r, 0.0) + prior_weight * prior_diff) / denom
                )
                s_tots.append(
                    (ref_tot_sum.get(r, 0.0) + prior_weight * prior_tot) / denom
                )
                s_hmfs.append(
                    (ref_hmf_sum.get(r, 0.0) + prior_weight * prior_hmf) / denom
                )

            mean_diff = float(np.mean(s_diffs))
            mean_tot = float(np.mean(s_tots))
            mean_hmf = float(np.mean(s_hmfs))
            max_idx = int(np.argmax([abs(d - prior_diff) for d in s_diffs]))

            out["ref_crew_known"][idx] = 1.0
            out["ref_crew_foul_diff_eb"][idx] = mean_diff
            out["ref_crew_total_fouls_eb"][idx] = mean_tot
            out["ref_crew_home_more_fouls_eb"][idx] = mean_hmf
            out["ref_crew_chief_foul_diff_eb"][idx] = s_diffs[0]
            out["ref_crew_max_abs_foul_diff_eb"][idx] = s_diffs[max_idx]
            out["ref_crew_min_games"][idx] = float(min(counts))
            out["ref_crew_foul_diff_delta"][idx] = mean_diff - prior_diff
            out["ref_crew_total_fouls_delta"][idx] = mean_tot - prior_tot

        # Update referee & league state ONLY AFTER recording pre-game features
        hf = foul_lookup.get((gid, hid))
        af = foul_lookup.get((gid, aid))
        if hf is not None and af is not None:
            diff = hf - af
            tot = hf + af
            hmf = 1.0 if hf > af else 0.0
            lg_n += 1
            lg_diff_sum += diff
            lg_tot_sum += tot
            lg_hmf_sum += hmf
            for r in crew:
                ref_n[r] = ref_n.get(r, 0) + 1
                ref_diff_sum[r] = ref_diff_sum.get(r, 0.0) + diff
                ref_tot_sum[r] = ref_tot_sum.get(r, 0.0) + tot
                ref_hmf_sum[r] = ref_hmf_sum.get(r, 0.0) + hmf

    res = pd.DataFrame({"game_id": ordered_games["game_id"].values})
    for col, arr in out.items():
        res[col] = arr
    return res


def _brownian_q4_both_lead_prob(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Analytical P(both teams lead in Q4) under Brownian margin process M(t).

    Models end-of-Q3 margin M(3/4) ~ N(0.75*mu, 0.75*sigma^2) and integrates the
    reflection-principle zero-crossing probability over Q4 using 21-point
    Gauss-Hermite quadrature. Strictly pre-game (uses only market spread & total).
    """
    nodes, weights = np.polynomial.hermite.hermgauss(21)
    z = np.sqrt(2.0) * nodes[None, :]
    w = weights[None, :] / np.sqrt(np.pi)

    mu_col = mu[:, None]
    sig_col = np.clip(sigma[:, None], 4.0, 30.0)
    mu3 = 0.75 * mu_col
    s3 = np.sqrt(0.75) * sig_col
    mu4 = 0.25 * mu_col
    s4 = 0.5 * sig_col

    x = mu3 + s3 * z
    ax = np.abs(x)
    signed_mu4 = np.where(x >= 0.0, mu4, -mu4)

    term1 = norm.cdf((-ax - signed_mu4) / s4)
    expo = -2.0 * signed_mu4 * ax / (s4**2)
    log_term2 = expo + norm.logcdf((-ax + signed_mu4) / s4)
    term2 = np.exp(np.clip(log_term2, -500.0, 0.0))
    p_cross = np.clip(term1 + term2, 0.0, 1.0)
    return np.sum(w * p_cross, axis=1)


def _compute_online_opponent_adjusted_ratings(
    ordered_games: pd.DataFrame,
    team_box_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute strictly causal, game_date-batched online opponent-adjusted bench & 3PM ratings."""
    valid_ids = set(ordered_games["game_id"])
    tb = team_box_df[team_box_df["game_id"].isin(valid_ids)].drop_duplicates(
        subset=["game_id", "team_id"]
    )
    fg3m_tb = tb[["game_id", "team_id", "three_point_field_goals_made"]].copy()
    fg3m_tb["fg3m"] = pd.to_numeric(fg3m_tb["three_point_field_goals_made"], errors="coerce")

    h_fg3 = fg3m_tb[["game_id", "team_id", "fg3m"]].rename(
        columns={"team_id": "home_id", "fg3m": "home_fg3m"}
    )
    a_fg3 = fg3m_tb[["game_id", "team_id", "fg3m"]].rename(
        columns={"team_id": "away_id", "fg3m": "away_fg3m"}
    )

    g = (
        ordered_games[
            [
                "game_id",
                "season",
                "game_date",
                "home_id",
                "away_id",
                "neutral_site",
                "home_score",
                "away_score",
                "home_bench_pts",
                "away_bench_pts",
            ]
        ]
        .merge(h_fg3, on=["game_id", "home_id"], how="left")
        .merge(a_fg3, on=["game_id", "away_id"], how="left")
    )

    specs: dict[str, tuple[str, str, float, float, float]] = {
        "bench": ("home_bench_pts", "away_bench_pts", 0.05, 0.35, 35.0),
        "fg3m": ("home_fg3m", "away_fg3m", 0.05, 0.35, 13.0),
    }
    n = len(g)
    out: dict[str, np.ndarray] = {
        "adj_bench_exp_diff": np.zeros(n, dtype=np.float64),
        "adj_fg3m_exp_h": np.zeros(n, dtype=np.float64),
        "adj_fg3m_exp_a": np.zeros(n, dtype=np.float64),
        "adj_fg3m_exp_sum": np.zeros(n, dtype=np.float64),
    }
    state: dict[str, dict] = {
        prefix: {
            "off": {},
            "def": {},
            "last_season": {},
            "lg_mean": init_mean,
            "ha": 0.0,
        }
        for prefix, (_hc, _ac, _lr, _rev, init_mean) in specs.items()
    }

    dates = g["game_date"].to_numpy()
    seasons = g["season"].to_numpy(dtype=np.int64)
    hids = g["home_id"].to_numpy(dtype=np.int64)
    aids = g["away_id"].to_numpy(dtype=np.int64)
    neutrals = g["neutral_site"].to_numpy(dtype=bool)
    h_scores = pd.to_numeric(g["home_score"], errors="coerce").to_numpy(dtype=np.float64)
    a_scores = pd.to_numeric(g["away_score"], errors="coerce").to_numpy(dtype=np.float64)
    obs: dict[str, tuple[np.ndarray, np.ndarray]] = {
        prefix: (
            pd.to_numeric(g[hc], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(g[ac], errors="coerce").to_numpy(dtype=np.float64),
        )
        for prefix, (hc, ac, *_rest) in specs.items()
    }

    i = 0
    while i < n:
        d = dates[i]
        j = i + 1
        while j < n and dates[j] == d:
            j += 1

        # Step 1: Record pre-game ratings for all games on date d BEFORE any updates
        for k in range(i, j):
            s = int(seasons[k])
            hid = int(hids[k])
            aid = int(aids[k])
            is_neut = bool(neutrals[k])
            for prefix, (_hc, _ac, _lr, rev, _init_mean) in specs.items():
                st = state[prefix]
                for tid in (hid, aid):
                    if tid not in st["off"]:
                        st["off"][tid] = 0.0
                        st["def"][tid] = 0.0
                        st["last_season"][tid] = s
                    elif st["last_season"][tid] != s:
                        st["off"][tid] *= 1.0 - rev
                        st["def"][tid] *= 1.0 - rev
                        st["last_season"][tid] = s
                ha_eff = 0.0 if is_neut else st["ha"]
                exp_h = st["lg_mean"] + ha_eff + st["off"][hid] + st["def"][aid]
                exp_a = st["lg_mean"] - ha_eff + st["off"][aid] + st["def"][hid]
                if prefix == "bench":
                    out["adj_bench_exp_diff"][k] = exp_h - exp_a
                else:
                    out["adj_fg3m_exp_h"][k] = exp_h
                    out["adj_fg3m_exp_a"][k] = exp_a
                    out["adj_fg3m_exp_sum"][k] = exp_h + exp_a

        # Step 2: Update ratings strictly AFTER recording all games on date d
        for k in range(i, j):
            # Skip unplayed upcoming 0-0 stub rows cleanly
            if h_scores[k] == 0.0 and a_scores[k] == 0.0:
                continue
            hid = int(hids[k])
            aid = int(aids[k])
            is_neut = bool(neutrals[k])
            for prefix, (_hc, _ac, lr, _rev, _init_mean) in specs.items():
                yh, ya = obs[prefix][0][k], obs[prefix][1][k]
                if not (np.isfinite(yh) and np.isfinite(ya)):
                    continue
                st = state[prefix]
                ha_eff = 0.0 if is_neut else st["ha"]
                pred_h = st["lg_mean"] + ha_eff + st["off"][hid] + st["def"][aid]
                pred_a = st["lg_mean"] - ha_eff + st["off"][aid] + st["def"][hid]
                eh = yh - pred_h
                ea = ya - pred_a
                decay = 1.0 - 0.005
                st["off"][hid] = st["off"][hid] * decay + lr * eh
                st["def"][aid] = st["def"][aid] * decay + lr * eh
                st["off"][aid] = st["off"][aid] * decay + lr * ea
                st["def"][hid] = st["def"][hid] * decay + lr * ea
                st["lg_mean"] += 0.005 * (0.5 * (yh + ya) - st["lg_mean"])
                if not is_neut:
                    st["ha"] += 0.005 * (0.5 * (yh - ya) - st["ha"])

        i = j

    res = pd.DataFrame({"game_id": ordered_games["game_id"].values})
    for col, arr in out.items():
        res[col] = arr
    return res


def build_pregame_features(
    games_df: pd.DataFrame,
    team_box_df: pd.DataFrame,
    player_box_df: pd.DataFrame,
    *,
    pbp_spread_df: pd.DataFrame | None = None,
    injured_out_by_game: Mapping[int, frozenset[int]] | None = None,
    espn_context_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal pre-game feature matrix aligned with games_df."""
    ordered_games = games_df.sort_values(["game_date_time", "game_id"]).reset_index(drop=True)
    elo_df = _compute_pregame_elo(ordered_games)
    long_df = _build_team_game_rows(ordered_games, team_box_df, player_box_df)
    team_feats = _add_causal_team_rolling(long_df)

    base_feat_names = [c for c in team_feats.columns if c not in {"game_id", "team_id", "is_home"}]
    home_feats = team_feats[team_feats["is_home"] == 1].drop(columns=["team_id", "is_home"]).rename(
        columns={c: f"home_{c}" for c in base_feat_names}
    )
    away_feats = team_feats[team_feats["is_home"] == 0].drop(columns=["team_id", "is_home"]).rename(
        columns={c: f"away_{c}" for c in base_feat_names}
    )

    merged = (
        ordered_games[["game_id"]]
        .merge(elo_df, on="game_id", how="left")
        .merge(home_feats, on="game_id", how="left")
        .merge(away_feats, on="game_id", how="left")
    )

    # Pre-game market spread (positive = home team favored)
    if pbp_spread_df is not None and "home_team_spread" in pbp_spread_df.columns:
        sp = pbp_spread_df[["game_id", "home_team_spread"]].drop_duplicates("game_id")
        merged = merged.merge(sp, on="game_id", how="left")
        raw_spread = pd.to_numeric(merged["home_team_spread"], errors="coerce")
        fallback_spread = (merged["elo_diff"] + 65.0) / 28.0
        market_spread = raw_spread.fillna(fallback_spread)
        merged = merged.drop(columns=["home_team_spread"])
    else:
        market_spread = (merged["elo_diff"] + 65.0) / 28.0

    abs_spread = market_spread.abs()
    market_win_prob = pd.Series(norm.cdf(market_spread.to_numpy() / 12.0), index=merged.index)

    # Player-level causal Poisson-binomial & projected rotation features
    player_feats = build_player_pregame_features(
        ordered_games,
        player_box_df,
        home_win_probs=market_win_prob.to_numpy(dtype=np.float64),
        injured_out_by_game=injured_out_by_game,
    )
    merged = merged.merge(player_feats, on="game_id", how="left")
    ref_feats = _compute_causal_referee_features(ordered_games, team_box_df, espn_context_df)
    merged = merged.merge(ref_feats, on="game_id", how="left")
    adj_feats = _compute_online_opponent_adjusted_ratings(ordered_games, team_box_df)
    merged = merged.merge(adj_feats, on="game_id", how="left")

    # Pairwise diffs and sums for key symmetry / game-total props
    diff_sum_pairs = [
        ("rest_days", True, False),
        ("margin_r15", True, False),
        ("pts_for_r15", True, True),
        ("pace_proxy_r15", False, True),
        ("q1_for_r15", True, True),
        ("q1_against_r15", True, True),
        ("bench_for_r15", True, False),
        ("tov_r15", True, True),
        ("opp_tov_r15", True, True),
        ("fouls_r15", True, True),
        ("opp_fouls_r15", True, True),
        ("fta_r15", True, False),
        ("fg3m_r15", True, True),
        ("fg3a_r15", False, True),
        ("team_dd_count_r15", False, True),
        ("team_has_30_r15", False, True),
        ("team_has_5_3pm_r15", False, True),
        ("team_has_25_r15", False, True),
        (f"{PropId.BOTH_LEAD_Q4.value}_r15", False, True),
        (f"{PropId.BOTH_LEAD_Q4.value}_exp", False, True),
    ]
    extra_cols: dict[str, pd.Series] = {
        "market_home_spread": market_spread,
        "market_abs_spread": abs_spread,
        "market_spread_close_4_5": (abs_spread <= 4.5).astype(np.float64),
        "market_spread_blowout_10": (abs_spread >= 10.0).astype(np.float64),
        "market_home_win_prob": market_win_prob,
        "market_q4_closeness": np.exp(-abs_spread / 6.0),
        "abs_elo_diff": merged["elo_diff"].abs(),
        "elo_vs_market_diff": merged["elo_home_prob"] - market_win_prob,
        "diff_foul_margin_r15": (merged["home_fouls_r15"] - merged["home_opp_fouls_r15"])
        - (merged["away_fouls_r15"] - merged["away_opp_fouls_r15"]),
        "diff_tov_margin_r15": (merged["home_tov_r15"] - merged["home_opp_tov_r15"])
        - (merged["away_tov_r15"] - merged["away_opp_tov_r15"]),
    }
    for col, want_diff, want_sum in diff_sum_pairs:
        hc = f"home_{col}"
        ac = f"away_{col}"
        if want_diff:
            extra_cols[f"diff_{col}"] = merged[hc] - merged[ac]
        if want_sum:
            extra_cols[f"sum_{col}"] = merged[hc] + merged[ac]

    # Q1 analytical scoring expectations (shrunk toward 28.0 when early season)
    exp_home_q1 = 0.5 * (
        merged["home_q1_for_r15"].fillna(28.0) + merged["away_q1_against_r15"].fillna(28.0)
    )
    exp_away_q1 = 0.5 * (
        merged["away_q1_for_r15"].fillna(28.0) + merged["home_q1_against_r15"].fillna(28.0)
    )
    extra_cols["exp_home_q1"] = exp_home_q1
    extra_cols["exp_away_q1"] = exp_away_q1
    extra_cols["min_exp_q1"] = np.minimum(exp_home_q1, exp_away_q1)
    extra_cols["sum_exp_q1"] = exp_home_q1 + exp_away_q1
    p_h_q1_25 = 1.0 - norm.cdf((24.5 - exp_home_q1.to_numpy()) / 6.2)
    p_a_q1_25 = 1.0 - norm.cdf((24.5 - exp_away_q1.to_numpy()) / 6.2)
    extra_cols["q1_analytical_both_25"] = pd.Series(p_h_q1_25 * p_a_q1_25, index=merged.index)

    # Spread-adjusted Q1 expectations and EWMA pace/scoring context
    exp_home_q1_sp = exp_home_q1 + 0.25 * market_spread
    exp_away_q1_sp = exp_away_q1 - 0.25 * market_spread
    extra_cols["exp_home_q1_spread"] = exp_home_q1_sp
    extra_cols["exp_away_q1_spread"] = exp_away_q1_sp
    p_h_q1_sp = 1.0 - norm.cdf((24.5 - exp_home_q1_sp.to_numpy()) / 6.2)
    p_a_q1_sp = 1.0 - norm.cdf((24.5 - exp_away_q1_sp.to_numpy()) / 6.2)
    extra_cols["q1_spread_analytical_both_25"] = pd.Series(
        p_h_q1_sp * p_a_q1_sp, index=merged.index
    )
    extra_cols["sum_pace_ewm25"] = merged["home_pace_proxy_ewm25"] + merged["away_pace_proxy_ewm25"]
    extra_cols["sum_off_rtg_ewm25"] = merged["home_off_rtg_ewm25"] + merged["away_off_rtg_ewm25"]
    extra_cols["sum_def_rtg_ewm25"] = merged["home_def_rtg_ewm25"] + merged["away_def_rtg_ewm25"]
    extra_cols["diff_tov_ewm25"] = merged["home_tov_ewm25"] - merged["away_tov_ewm25"]
    extra_cols["diff_foul_ewm25"] = merged["home_fouls_ewm25"] - merged["away_fouls_ewm25"]
    extra_cols["diff_bench_ewm25"] = merged["home_bench_for_ewm25"] - merged["away_bench_for_ewm25"]

    # Pre-game market over/under total with causal scoring-based fallback
    fallback_total = 0.5 * (
        merged["home_pts_for_r15"].fillna(113.0) + merged["away_pts_against_r15"].fillna(113.0)
    ) + 0.5 * (
        merged["away_pts_for_r15"].fillna(113.0) + merged["home_pts_against_r15"].fillna(113.0)
    )
    if espn_context_df is not None and "over_under" in espn_context_df.columns:
        ou_map = espn_context_df[["game_id", "over_under"]].drop_duplicates("game_id")
        ou_merged = merged[["game_id"]].merge(ou_map, on="game_id", how="left")
        raw_total = pd.to_numeric(ou_merged["over_under"], errors="coerce")
        raw_total = raw_total.where((raw_total >= 170.0) & (raw_total <= 290.0))
        raw_total.index = merged.index
    else:
        raw_total = pd.Series(np.nan, index=merged.index, dtype=np.float64)

    market_total = raw_total.fillna(fallback_total)
    market_implied_home_pts = 0.5 * (market_total + market_spread)
    market_implied_away_pts = 0.5 * (market_total - market_spread)
    market_exp_home_q1 = 0.25 * market_implied_home_pts
    market_exp_away_q1 = 0.25 * market_implied_away_pts
    p_h_mkt_q1 = 1.0 - norm.cdf((24.5 - market_exp_home_q1.to_numpy()) / 6.2)
    p_a_mkt_q1 = 1.0 - norm.cdf((24.5 - market_exp_away_q1.to_numpy()) / 6.2)

    extra_cols["market_total_available"] = raw_total.notna().astype(np.float64)
    extra_cols["market_total"] = market_total
    extra_cols["market_total_vs_team_exp"] = market_total - fallback_total
    extra_cols["market_implied_home_pts"] = market_implied_home_pts
    extra_cols["market_implied_away_pts"] = market_implied_away_pts
    extra_cols["market_implied_min_team_pts"] = np.minimum(
        market_implied_home_pts, market_implied_away_pts
    )
    extra_cols["market_exp_home_q1"] = market_exp_home_q1
    extra_cols["market_exp_away_q1"] = market_exp_away_q1
    extra_cols["market_min_exp_q1"] = np.minimum(market_exp_home_q1, market_exp_away_q1)
    extra_cols["market_q1_analytical_both_25"] = pd.Series(
        p_h_mkt_q1 * p_a_mkt_q1, index=merged.index
    )
    extra_cols["ref_crew_vol_x_diff_foul_ewm25"] = (
        merged["ref_crew_total_fouls_eb"] / 40.0
    ) * (merged["home_fouls_ewm25"] - merged["away_fouls_ewm25"])

    # --- Prop-specific team, game-flow, rotation, and market interaction features ---
    exp_pace_25 = 0.5 * (
        merged["home_pace_proxy_ewm25"].fillna(99.0) + merged["away_pace_proxy_ewm25"].fillna(99.0)
    )
    mkt_sp_arr = market_spread.to_numpy(dtype=np.float64)
    mkt_tot_arr = market_total.to_numpy(dtype=np.float64)
    mkt_h_pts_arr = market_implied_home_pts.to_numpy(dtype=np.float64)
    mkt_a_pts_arr = market_implied_away_pts.to_numpy(dtype=np.float64)

    # 1. Q4 lead-change closeness & clutch history
    sig_q4_tot = 12.0 * np.sqrt(np.clip(mkt_tot_arr, 180.0, 270.0) / 225.0)
    extra_cols["market_spread_gauss_pdf"] = pd.Series(
        norm.pdf(mkt_sp_arr / 12.0), index=merged.index
    )
    extra_cols["bb_q4_both_lead_prob_tot"] = pd.Series(
        _brownian_q4_both_lead_prob(mkt_sp_arr, sig_q4_tot), index=merged.index
    )
    extra_cols["sum_q3_close_5_ewm60"] = (
        merged["home_q3_close_5_ewm60"] + merged["away_q3_close_5_ewm60"]
    )
    extra_cols["sum_q3_close_8_ewm60"] = (
        merged["home_q3_close_8_ewm60"] + merged["away_q3_close_8_ewm60"]
    )

    # 2. Early-season market-blended Q1 expectation & EWMA matchup scoring
    exp_h_q1_ewm25 = 0.5 * (
        merged["home_q1_for_ewm25"].fillna(28.0) + merged["away_q1_against_ewm25"].fillna(28.0)
    )
    exp_a_q1_ewm25 = 0.5 * (
        merged["away_q1_for_ewm25"].fillna(28.0) + merged["home_q1_against_ewm25"].fillna(28.0)
    )
    w_gp_h = merged["home_season_game_num"] / (merged["home_season_game_num"] + 10.0)
    w_gp_a = merged["away_season_game_num"] / (merged["away_season_game_num"] + 10.0)
    gp_blend_h_q1 = w_gp_h * exp_h_q1_ewm25 + (1.0 - w_gp_h) * market_exp_home_q1
    gp_blend_a_q1 = w_gp_a * exp_a_q1_ewm25 + (1.0 - w_gp_a) * market_exp_away_q1
    extra_cols["gp_blend_home_q1"] = gp_blend_h_q1
    extra_cols["gp_blend_away_q1"] = gp_blend_a_q1
    extra_cols["gp_blend_q1_both_25"] = pd.Series(
        (1.0 - norm.cdf((24.5 - gp_blend_h_q1.to_numpy()) / 6.2))
        * (1.0 - norm.cdf((24.5 - gp_blend_a_q1.to_numpy()) / 6.2)),
        index=merged.index,
    )
    extra_cols["exp_home_pts_ewm25"] = (
        0.5 * (merged["home_off_rtg_ewm25"] + merged["away_def_rtg_ewm25"]) * exp_pace_25 / 100.0
    )
    extra_cols["exp_away_pts_ewm25"] = (
        0.5 * (merged["away_off_rtg_ewm25"] + merged["home_def_rtg_ewm25"]) * exp_pace_25 / 100.0
    )

    # 3. Bench rotation share, usage/FGA decomposition & market-implied bench differential
    h_bench_sh = merged["home_bench_pts_share_ewm25"].fillna(0.31)
    a_bench_sh = merged["away_bench_pts_share_ewm25"].fillna(0.31)
    diff_bench_sh = merged["home_bench_pts_share_ewm25"] - merged["away_bench_pts_share_ewm25"]
    mkt_bench_h = pd.Series(mkt_h_pts_arr * h_bench_sh.to_numpy(), index=merged.index)
    mkt_bench_a = pd.Series(mkt_a_pts_arr * a_bench_sh.to_numpy(), index=merged.index)
    diff_bench_usg_25 = (
        merged["home_bench_usage_share_ewm25"] - merged["away_bench_usage_share_ewm25"]
    )
    diff_bench_usg_10 = (
        merged["home_bench_usage_share_ewm10"] - merged["away_bench_usage_share_ewm10"]
    )
    diff_bench_fga_25 = merged["home_bench_fga_share_ewm25"] - merged["away_bench_fga_share_ewm25"]
    mkt_bench_usg_diff = pd.Series(
        mkt_h_pts_arr * merged["home_bench_usage_share_ewm25"].fillna(0.31).to_numpy()
        - mkt_a_pts_arr * merged["away_bench_usage_share_ewm25"].fillna(0.31).to_numpy(),
        index=merged.index,
    )
    extra_cols["diff_bench_pts_share_ewm25"] = diff_bench_sh
    extra_cols["market_exp_home_bench"] = mkt_bench_h
    extra_cols["market_exp_away_bench"] = mkt_bench_a
    extra_cols["market_exp_bench_diff"] = mkt_bench_h - mkt_bench_a
    extra_cols["spread_x_bench_share_diff"] = abs_spread * diff_bench_sh
    extra_cols["diff_bench_usage_share_ewm25"] = diff_bench_usg_25
    extra_cols["diff_bench_usage_share_ewm10"] = diff_bench_usg_10
    extra_cols["diff_bench_fga_share_ewm25"] = diff_bench_fga_25
    extra_cols["market_exp_bench_usage_diff"] = mkt_bench_usg_diff
    extra_cols["spread_x_bench_usage_diff"] = abs_spread * diff_bench_usg_25

    # 4. Turnovers transition & unforced-turnover decomposition
    extra_cols["diff_fast_break_matchup_ewm25"] = (
        merged["away_fast_break_points_ewm25"] - merged["home_fast_break_points_ewm25"]
    ) + (merged["home_opp_fast_break_points_ewm25"] - merged["away_opp_fast_break_points_ewm25"])
    extra_cols["diff_unforced_tov_ewm25"] = (
        merged["home_unforced_tov_ewm25"] - merged["away_unforced_tov_ewm25"]
    )
    extra_cols["diff_unforced_tov_ewm60"] = (
        merged["home_unforced_tov_ewm60"] - merged["away_unforced_tov_ewm60"]
    )

    # 5. Fouls rim-protection & matchup differential composites
    extra_cols["diff_blocks_ewm25"] = merged["home_blocks_ewm25"] - merged["away_blocks_ewm25"]
    extra_cols["exp_foul_diff_ewm25"] = 0.5 * (
        (merged["home_fouls_ewm25"] + merged["away_opp_fouls_ewm25"])
        - (merged["away_fouls_ewm25"] + merged["home_opp_fouls_ewm25"])
    )
    extra_cols["exp_foul_diff_ewm60"] = 0.5 * (
        (merged["home_fouls_ewm60"] + merged["away_opp_fouls_ewm60"])
        - (merged["away_fouls_ewm60"] + merged["home_opp_fouls_ewm60"])
    )

    # 6. Team/game-environment composites for 3PM, 30+, losing-25+, and 2+ DD
    extra_cols["sum_pace_x_fg3a_rate_ewm25"] = exp_pace_25 * (
        merged["home_fg3a_rate_ewm25"] + merged["away_fg3a_rate_ewm25"]
    )
    extra_cols["sum_opp_fg3_pct_ewm60"] = (
        merged["home_opp_fg3_pct_ewm60"] + merged["away_opp_fg3_pct_ewm60"]
    )
    extra_cols["sum_efg_pct_ewm60"] = merged["home_efg_pct_ewm60"] + merged["away_efg_pct_ewm60"]
    extra_cols["sum_opp_efg_pct_ewm60"] = (
        merged["home_opp_efg_pct_ewm60"] + merged["away_opp_efg_pct_ewm60"]
    )
    extra_cols["exp_home_starter_pts_ewm25"] = 0.5 * (
        merged["home_starter_pts_ewm25"] + merged["away_opp_starter_pts_ewm25"]
    )
    extra_cols["exp_away_starter_pts_ewm25"] = 0.5 * (
        merged["away_starter_pts_ewm25"] + merged["home_opp_starter_pts_ewm25"]
    )
    extra_cols["sum_is_b2b"] = merged["home_is_b2b"] + merged["away_is_b2b"]

    merged = pd.concat([merged, pd.DataFrame(extra_cols, index=merged.index)], axis=1)
    feature_names = [c for c in merged.columns if c != "game_id"]
    return merged, feature_names
