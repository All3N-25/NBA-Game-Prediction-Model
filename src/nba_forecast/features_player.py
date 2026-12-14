"""Strictly causal player-level rolling stats and Poisson-binomial prop probabilities."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from math import exp

import numpy as np
import pandas as pd
from scipy.stats import norm


def _poisson_binomial_at_least_two(probs: list[float]) -> float:
    """Exact P(X >= 2) for independent Bernoulli(p_i) via 3-state DP [P(0), P(1)]."""
    p0 = 1.0
    p1 = 0.0
    for p in probs:
        q = 1.0 - p
        p1 = p1 * q + p0 * p
        p0 = p0 * q
    return float(max(0.0, min(1.0, 1.0 - p0 - p1)))


def _prob_any(probs: list[float]) -> float:
    prod_not = 1.0
    for p in probs:
        prod_not *= 1.0 - p
    return float(max(0.0, min(1.0, 1.0 - prod_not)))


def _cont_p30(rot: list[tuple[float, tuple[float, ...]]]) -> list[float]:
    return [
        float(max(0.0, min(0.99, (1.0 - norm.cdf((29.5 - info[1]) / info[2])) * wt)))
        for wt, info in rot
    ]


def _cont_p25(rot: list[tuple[float, tuple[float, ...]]]) -> list[float]:
    return [
        float(max(0.0, min(0.99, (1.0 - norm.cdf((24.5 - info[1]) / info[2])) * wt)))
        for wt, info in rot
    ]


def _cont_p5(rot: list[tuple[float, tuple[float, ...]]]) -> list[float]:
    res: list[float] = []
    for wt, info in rot:
        lam = max(0.01, info[7] * info[8])
        cdf4 = exp(-lam) * (1.0 + lam + lam**2 / 2.0 + lam**3 / 6.0 + lam**4 / 24.0)
        res.append(float(max(0.0, min(0.99, (1.0 - cdf4) * wt))))
    return res


def _cont_pdd(rot: list[tuple[float, tuple[float, ...]]]) -> list[float]:
    res: list[float] = []
    for wt, info in rot:
        pp = float(1.0 - norm.cdf((9.5 - info[1]) / info[2]))
        pr = float(1.0 - norm.cdf((9.5 - info[3]) / info[4]))
        pa = float(1.0 - norm.cdf((9.5 - info[5]) / info[6]))
        pdd = pp * pr + pp * pa + pr * pa - 2.0 * pp * pr * pa
        res.append(float(max(0.0, min(0.99, pdd * wt))))
    return res


def build_player_pregame_features(
    games_df: pd.DataFrame,
    player_box_df: pd.DataFrame,
    *,
    home_win_probs: np.ndarray | None = None,
    injured_out_by_game: Mapping[int, frozenset[int]] | None = None,
) -> pd.DataFrame:
    """Compute strictly causal player-rotation and Poisson-binomial features per game.

    All player stats are shifted strictly by 1 game per athlete_id, and projected
    rotations for game g use ONLY players who appeared in that team's prior 3 games.
    """
    ordered_games = games_df.sort_values(["game_date_time", "game_id"]).reset_index(drop=True)
    valid_ids = set(ordered_games["game_id"])
    pb = player_box_df[player_box_df["game_id"].isin(valid_ids)].copy()

    # Build strictly post-game DNP lookup tables before filtering to active appearances
    game_team_dnp_inj: dict[tuple[int, int], set[int]] = {}
    game_team_dnp_cd: dict[tuple[int, int], set[int]] = {}
    if "did_not_play" in pb.columns and "athlete_id" in pb.columns:
        dnp_rows = pb[(pb["did_not_play"] == True) & pb["athlete_id"].notna()]  # noqa: E712
        has_reason = "reason" in dnp_rows.columns
        for row in dnp_rows.itertuples(index=False):
            key = (int(row.game_id), int(row.team_id))
            pid = int(row.athlete_id)
            reason = str(getattr(row, "reason", "") or "").upper() if has_reason else ""
            if "COACH" in reason:
                game_team_dnp_cd.setdefault(key, set()).add(pid)
            else:
                game_team_dnp_inj.setdefault(key, set()).add(pid)

    # Keep only active appearances (did_not_play == False and minutes > 0)
    if "did_not_play" in pb.columns:
        pb = pb[pb["did_not_play"] != True]  # noqa: E712
    pb["minutes"] = pd.to_numeric(pb["minutes"], errors="coerce").fillna(0.0)
    pb = pb[pb["minutes"] > 0.0].copy()

    for col in (
        "points",
        "rebounds",
        "assists",
        "steals",
        "blocks",
        "three_point_field_goals_made",
        "three_point_field_goals_attempted",
    ):
        if col in pb.columns:
            pb[col] = pd.to_numeric(pb[col], errors="coerce").fillna(0.0)
        else:
            pb[col] = 0.0

    # Ensure athlete_id exists (synthetic tests may omit it)
    if "athlete_id" not in pb.columns:
        pb["athlete_id"] = np.arange(len(pb), dtype=np.int64)
    if "starter" in pb.columns:
        pb["is_starter"] = (pb["starter"] == True).astype(np.float64)  # noqa: E712
    else:
        pb["is_starter"] = (pb["minutes"] >= 24.0).astype(np.float64)

    # Align chronological order from ordered_games
    g_order = ordered_games[["game_id", "game_date_time"]].drop_duplicates("game_id")
    pb = pb.drop(columns=["game_date_time"], errors="ignore").merge(
        g_order, on="game_id", how="inner"
    )
    pb = pb.sort_values(["athlete_id", "game_date_time", "game_id"]).reset_index(drop=True)

    dd_cats = (
        (pb["points"] >= 10).astype(int)
        + (pb["rebounds"] >= 10).astype(int)
        + (pb["assists"] >= 10).astype(int)
        + (pb["steals"] >= 10).astype(int)
        + (pb["blocks"] >= 10).astype(int)
    )
    pb["is_dd"] = (dd_cats >= 2).astype(np.float64)
    pb["is_30"] = (pb["points"] >= 30).astype(np.float64)
    pb["is_25"] = (pb["points"] >= 25).astype(np.float64)
    pb["is_5_3pm"] = (pb["three_point_field_goals_made"] >= 5).astype(np.float64)
    pb["fg3a"] = pb["three_point_field_goals_attempted"].astype(np.float64)

    # Empirical Bayes shrinkage priors (m=5 games)
    priors = {
        "is_dd": (0.09, 5.0),
        "is_30": (0.05, 5.0),
        "is_25": (0.11, 5.0),
        "is_5_3pm": (0.04, 5.0),
        "points": (10.0, 5.0),
        "fg3a": (3.0, 5.0),
        "minutes": (20.0, 3.0),
    }

    # Build chronological player state & team recent-3-game roster state in one fast pass
    # Index pb rows by (game_id, team_id) for post-game state updates ONLY
    PlayerTuple = tuple[int, float, float, float, float, float, float, float, float, float, float]
    game_team_players: dict[tuple[int, int], list[PlayerTuple]] = {}
    for row in pb[
        [
            "game_id",
            "team_id",
            "athlete_id",
            "is_dd",
            "is_30",
            "is_25",
            "is_5_3pm",
            "points",
            "fg3a",
            "minutes",
            "rebounds",
            "assists",
            "three_point_field_goals_made",
            "is_starter",
        ]
    ].itertuples(index=False):
        key = (int(row.game_id), int(row.team_id))
        game_team_players.setdefault(key, []).append(
            (
                int(row.athlete_id),
                float(row.is_dd),
                float(row.is_30),
                float(row.is_25),
                float(row.is_5_3pm),
                float(row.points),
                float(row.fg3a),
                float(row.minutes),
                float(row.rebounds),
                float(row.assists),
                float(row.three_point_field_goals_made),
                float(row.is_starter),
            )
        )

    # Per-player rolling window (last 15 games) for M2 features
    player_hist: dict[int, deque[tuple[float, float, float, float, float, float, float]]] = {}
    # Per-player continuous EWMA state for M3 features:
    # [n, min_m, pts_m, pts_v, reb_m, reb_v, ast_m, ast_v, s3m, s3a, m3a, starter_m]
    cont_state: dict[int, list[float]] = {}
    # Per-team last 3 games' active athlete_ids (M2/M3) and 5-game history (M4 DNP)
    team_recent_rosters: dict[int, deque[list[int]]] = {}
    team_recent_rosters_5: dict[int, deque[list[int]]] = {}
    team_recent_games: dict[int, deque[int]] = {}
    ewm_alpha = 0.08

    def _cont_rates(aid: int) -> tuple[float, ...]:
        st = cont_state.get(aid)
        if st is None:
            return (18.0, 9.0, 25.0, 3.5, 6.0, 2.0, 4.0, 0.35, 2.5, 0.4)
        ng, mm, pm, pv, rm, rv, am, av, s3m, s3a, m3a, stm = st
        w = ng / (ng + 6.0)
        pts_m = w * pm + (1.0 - w) * 9.0
        pts_sd = float(np.sqrt(max(12.0, w * pv + (1.0 - w) * 30.0)))
        reb_m = w * rm + (1.0 - w) * 3.5
        reb_sd = float(np.sqrt(max(3.0, w * rv + (1.0 - w) * 6.0)))
        ast_m = w * am + (1.0 - w) * 2.0
        ast_sd = float(np.sqrt(max(2.0, w * av + (1.0 - w) * 4.0)))
        p3 = (s3m + 35.0 * 0.36) / (s3a + 35.0)
        a3 = w * m3a + (1.0 - w) * 2.5
        return (
            w * mm + (1.0 - w) * 18.0,
            pts_m,
            pts_sd,
            reb_m,
            reb_sd,
            ast_m,
            ast_sd,
            p3,
            a3,
            w * stm + (1.0 - w) * 0.4,
        )

    def _cont_rotation(
        tid: int, out_ids: frozenset[int]
    ) -> list[tuple[float, tuple[float, ...]]]:
        recent = team_recent_rosters.get(tid)
        if not recent:
            return []
        rec_w: dict[int, float] = {}
        n_rec = len(recent)
        for pos, roster in enumerate(recent):
            # Most recent game gets weight 1.0, 1 game ago 0.75, 2 games ago 0.5
            wt = 1.0 - 0.25 * (n_rec - 1 - pos)
            for pid in roster:
                if pid not in out_ids:
                    rec_w[pid] = max(rec_w.get(pid, 0.0), wt)
        arr: list[tuple[float, float, tuple[float, ...]]] = []
        for pid, wt in rec_w.items():
            info = _cont_rates(pid)
            arr.append((info[0] * wt, wt, info))
        arr.sort(key=lambda item: item[0], reverse=True)
        return [(item[1], item[2]) for item in arr[:10]]

    def _dnp_rotation(
        tid: int, out_ids: frozenset[int]
    ) -> tuple[list[tuple[float, tuple[float, ...]]], dict[str, float]]:
        recent_r = team_recent_rosters_5.get(tid)
        recent_g = team_recent_games.get(tid)
        empty_meta = {
            "missing_star_pts": 0.0,
            "prior_dnp_inj_pts": 0.0,
            "top1_avail_prob": 0.90,
            "avail_pts_ratio": 1.0,
        }
        if not recent_r or not recent_g:
            return [], empty_meta

        last_gid = recent_g[-1]
        last_inj = game_team_dnp_inj.get((last_gid, tid), set())
        last_cd = game_team_dnp_cd.get((last_gid, tid), set())

        cand_ago: dict[int, int] = {}
        n_rec = len(recent_r)
        for pos, roster in enumerate(recent_r):
            ago = n_rec - 1 - pos
            for pid in roster:
                cand_ago[pid] = min(cand_ago.get(pid, 99), ago)

        arr: list[tuple[float, float, tuple[float, ...]]] = []
        total_pts_pool = 0.0
        avail_pts_pool = 0.0
        missing_star_pts = 0.0
        prior_dnp_inj_pts = 0.0
        top1_pts = -1.0
        top1_avail = 0.90

        for pid, ago in cand_ago.items():
            info = _cont_rates(pid)
            pts_m = info[1]
            is_hi = info[0] >= 24.0
            total_pts_pool += pts_m

            if pid in out_ids:
                p_avail = 0.0
            elif ago == 0:
                p_avail = 0.92 if is_hi else 0.80
            elif ago == 1:
                if pid in last_inj:
                    p_avail = 0.61 if is_hi else 0.52
                elif pid in last_cd:
                    p_avail = 0.47
                else:
                    p_avail = 0.49 if is_hi else 0.25
            elif ago == 2:
                if pid in last_inj:
                    p_avail = 0.45 if is_hi else 0.30
                elif pid in last_cd:
                    p_avail = 0.36 if is_hi else 0.43
                else:
                    p_avail = 0.24 if is_hi else 0.14
            else:
                if pid in last_inj:
                    p_avail = 0.25 if is_hi else 0.15
                else:
                    p_avail = 0.10 if is_hi else 0.06

            if pts_m > top1_pts:
                top1_pts = pts_m
                top1_avail = p_avail

            avail_pts_pool += pts_m * p_avail
            if ago >= 1:
                missing_star_pts += pts_m * (1.0 - p_avail)
                if pid in last_inj:
                    prior_dnp_inj_pts += pts_m

            if p_avail > 0.0:
                arr.append((info[0] * p_avail, p_avail, info))

        arr.sort(key=lambda item: item[0], reverse=True)
        meta = {
            "missing_star_pts": float(missing_star_pts),
            "prior_dnp_inj_pts": float(prior_dnp_inj_pts),
            "top1_avail_prob": float(top1_avail),
            "avail_pts_ratio": float(avail_pts_pool / max(1.0, total_pts_pool)),
        }
        return [(item[1], item[2]) for item in arr[:10]], meta

    def _player_rates(aid: int) -> tuple[float, float, float, float, float, float, float]:
        hist = player_hist.get(aid)
        if not hist:
            return (
                priors["is_dd"][0],
                priors["is_30"][0],
                priors["is_25"][0],
                priors["is_5_3pm"][0],
                priors["points"][0],
                priors["fg3a"][0],
                priors["minutes"][0],
            )
        n = len(hist)
        s_dd = sum(x[0] for x in hist)
        s_30 = sum(x[1] for x in hist)
        s_25 = sum(x[2] for x in hist)
        s_5 = sum(x[3] for x in hist)
        s_pts = sum(x[4] for x in hist)
        s_3pa = sum(x[5] for x in hist)
        s_min = sum(x[6] for x in hist)
        return (
            (s_dd + priors["is_dd"][0] * priors["is_dd"][1]) / (n + priors["is_dd"][1]),
            (s_30 + priors["is_30"][0] * priors["is_30"][1]) / (n + priors["is_30"][1]),
            (s_25 + priors["is_25"][0] * priors["is_25"][1]) / (n + priors["is_25"][1]),
            (s_5 + priors["is_5_3pm"][0] * priors["is_5_3pm"][1]) / (n + priors["is_5_3pm"][1]),
            (s_pts + priors["points"][0] * priors["points"][1]) / (n + priors["points"][1]),
            (s_3pa + priors["fg3a"][0] * priors["fg3a"][1]) / (n + priors["fg3a"][1]),
            (s_min + priors["minutes"][0] * priors["minutes"][1]) / (n + priors["minutes"][1]),
        )

    def _projected_rotation(tid: int, out_ids: frozenset[int]) -> list[tuple[float, ...]]:
        recent = team_recent_rosters.get(tid)
        if not recent:
            return []
        candidates: set[int] = set()
        for roster in recent:
            candidates.update(roster)
        candidates.difference_update(out_ids)
        rated = [_player_rates(aid) for aid in candidates]
        rated.sort(key=lambda r: r[6], reverse=True)  # sort by projected minutes desc
        return rated[:10]

    n_games = len(ordered_games)
    out_cols: dict[str, np.ndarray] = {
        "pb_prob_any_30_pts": np.zeros(n_games, dtype=np.float64),
        "pb_prob_any_5_3pm": np.zeros(n_games, dtype=np.float64),
        "pb_prob_2plus_dd": np.zeros(n_games, dtype=np.float64),
        "pb_prob_home_25": np.zeros(n_games, dtype=np.float64),
        "pb_prob_away_25": np.zeros(n_games, dtype=np.float64),
        "pb_expected_losing_25": np.zeros(n_games, dtype=np.float64),
        "proj_home_bench_pts": np.zeros(n_games, dtype=np.float64),
        "proj_away_bench_pts": np.zeros(n_games, dtype=np.float64),
        "proj_bench_pts_diff": np.zeros(n_games, dtype=np.float64),
        "top1_pts_sum": np.zeros(n_games, dtype=np.float64),
        "top1_pts_max": np.zeros(n_games, dtype=np.float64),
        "top2_3pa_sum": np.zeros(n_games, dtype=np.float64),
        "team_max_p30_home": np.zeros(n_games, dtype=np.float64),
        "team_max_p30_away": np.zeros(n_games, dtype=np.float64),
        "team_max_p5_3pm_home": np.zeros(n_games, dtype=np.float64),
        "team_max_p5_3pm_away": np.zeros(n_games, dtype=np.float64),
        "sum_p_dd_total": np.zeros(n_games, dtype=np.float64),
        "cont_pb_any_30_pts": np.zeros(n_games, dtype=np.float64),
        "cont_pb_any_5_3pm": np.zeros(n_games, dtype=np.float64),
        "cont_pb_2plus_dd": np.zeros(n_games, dtype=np.float64),
        "cont_pb_home_25": np.zeros(n_games, dtype=np.float64),
        "cont_pb_away_25": np.zeros(n_games, dtype=np.float64),
        "cont_pb_expected_losing_25": np.zeros(n_games, dtype=np.float64),
        "cont_proj_home_bench_pts": np.zeros(n_games, dtype=np.float64),
        "cont_proj_away_bench_pts": np.zeros(n_games, dtype=np.float64),
        "cont_proj_bench_diff": np.zeros(n_games, dtype=np.float64),
        "cont_sum_p_dd": np.zeros(n_games, dtype=np.float64),
        "cont_top1_pts_sum": np.zeros(n_games, dtype=np.float64),
        "cont_top1_pts_max": np.zeros(n_games, dtype=np.float64),
        "cont_top2_3pm_lambda_sum": np.zeros(n_games, dtype=np.float64),
        "cont_team_max_p30_home": np.zeros(n_games, dtype=np.float64),
        "cont_team_max_p30_away": np.zeros(n_games, dtype=np.float64),
        "cont_team_max_p5_3pm_home": np.zeros(n_games, dtype=np.float64),
        "cont_team_max_p5_3pm_away": np.zeros(n_games, dtype=np.float64),
        "dnp_pb_any_30_pts": np.zeros(n_games, dtype=np.float64),
        "dnp_pb_any_5_3pm": np.zeros(n_games, dtype=np.float64),
        "dnp_pb_2plus_dd": np.zeros(n_games, dtype=np.float64),
        "dnp_pb_home_25": np.zeros(n_games, dtype=np.float64),
        "dnp_pb_away_25": np.zeros(n_games, dtype=np.float64),
        "dnp_pb_expected_losing_25": np.zeros(n_games, dtype=np.float64),
        "dnp_sum_p_dd": np.zeros(n_games, dtype=np.float64),
        "dnp_top1_pts_sum": np.zeros(n_games, dtype=np.float64),
        "dnp_top1_pts_max": np.zeros(n_games, dtype=np.float64),
        "dnp_top2_3pm_lambda_sum": np.zeros(n_games, dtype=np.float64),
        "dnp_team_max_p30_home": np.zeros(n_games, dtype=np.float64),
        "dnp_team_max_p30_away": np.zeros(n_games, dtype=np.float64),
        "dnp_team_max_p5_3pm_home": np.zeros(n_games, dtype=np.float64),
        "dnp_team_max_p5_3pm_away": np.zeros(n_games, dtype=np.float64),
        "dnp_proj_home_bench_pts": np.zeros(n_games, dtype=np.float64),
        "dnp_proj_away_bench_pts": np.zeros(n_games, dtype=np.float64),
        "dnp_proj_bench_diff": np.zeros(n_games, dtype=np.float64),
        "home_missing_star_pts": np.zeros(n_games, dtype=np.float64),
        "away_missing_star_pts": np.zeros(n_games, dtype=np.float64),
        "sum_missing_star_pts": np.zeros(n_games, dtype=np.float64),
        "diff_missing_star_pts": np.zeros(n_games, dtype=np.float64),
        "home_prior_dnp_inj_pts": np.zeros(n_games, dtype=np.float64),
        "away_prior_dnp_inj_pts": np.zeros(n_games, dtype=np.float64),
        "sum_prior_dnp_inj_pts": np.zeros(n_games, dtype=np.float64),
        "home_top1_avail_prob": np.zeros(n_games, dtype=np.float64),
        "away_top1_avail_prob": np.zeros(n_games, dtype=np.float64),
        "min_top1_avail_prob": np.zeros(n_games, dtype=np.float64),
        "home_avail_pts_ratio": np.zeros(n_games, dtype=np.float64),
        "away_avail_pts_ratio": np.zeros(n_games, dtype=np.float64),
        "sum_avail_pts_ratio": np.zeros(n_games, dtype=np.float64),
    }

    inj_map = injured_out_by_game or {}
    for idx, row in enumerate(ordered_games.itertuples(index=False)):
        gid = int(row.game_id)
        hid = int(row.home_id)
        aid = int(row.away_id)
        out_ids = inj_map.get(gid, frozenset())

        h_rot = _projected_rotation(hid, out_ids)
        a_rot = _projected_rotation(aid, out_ids)
        both = h_rot + a_rot

        p30_list = [r[1] for r in both]
        p5_list = [r[3] for r in both]
        pdd_list = [r[0] for r in both]
        p25_h = [r[2] for r in h_rot]
        p25_a = [r[2] for r in a_rot]

        pb_h25 = _prob_any(p25_h)
        pb_a25 = _prob_any(p25_a)
        p_home = float(home_win_probs[idx]) if home_win_probs is not None else 0.55

        h_bench = sum(r[4] for r in h_rot[5:10])
        a_bench = sum(r[4] for r in a_rot[5:10])
        h_top1 = max((r[4] for r in h_rot), default=18.0)
        a_top1 = max((r[4] for r in a_rot), default=18.0)
        top_3pas = sorted((r[5] for r in both), reverse=True)[:2]

        out_cols["pb_prob_any_30_pts"][idx] = _prob_any(p30_list)
        out_cols["pb_prob_any_5_3pm"][idx] = _prob_any(p5_list)
        out_cols["pb_prob_2plus_dd"][idx] = _poisson_binomial_at_least_two(pdd_list)
        out_cols["pb_prob_home_25"][idx] = pb_h25
        out_cols["pb_prob_away_25"][idx] = pb_a25
        out_cols["pb_expected_losing_25"][idx] = p_home * pb_a25 + (1.0 - p_home) * pb_h25
        out_cols["proj_home_bench_pts"][idx] = h_bench
        out_cols["proj_away_bench_pts"][idx] = a_bench
        out_cols["proj_bench_pts_diff"][idx] = h_bench - a_bench
        out_cols["top1_pts_sum"][idx] = h_top1 + a_top1
        out_cols["top1_pts_max"][idx] = max(h_top1, a_top1)
        out_cols["top2_3pa_sum"][idx] = sum(top_3pas)
        out_cols["team_max_p30_home"][idx] = max((r[1] for r in h_rot), default=0.05)
        out_cols["team_max_p30_away"][idx] = max((r[1] for r in a_rot), default=0.05)
        out_cols["team_max_p5_3pm_home"][idx] = max((r[3] for r in h_rot), default=0.04)
        out_cols["team_max_p5_3pm_away"][idx] = max((r[3] for r in a_rot), default=0.04)
        out_cols["sum_p_dd_total"][idx] = sum(pdd_list)

        # Continuous EWMA player distribution features (M3 intact)
        ch_rot = _cont_rotation(hid, out_ids)
        ca_rot = _cont_rotation(aid, out_ids)
        c_both = ch_rot + ca_rot

        cp30_h = _cont_p30(ch_rot)
        cp30_a = _cont_p30(ca_rot)
        cp5_h = _cont_p5(ch_rot)
        cp5_a = _cont_p5(ca_rot)
        cpdd_all = _cont_pdd(c_both)
        cp25_h = _prob_any(_cont_p25(ch_rot))
        cp25_a = _prob_any(_cont_p25(ca_rot))
        ch_bench = sum(info[1] * (1.0 - info[9]) * wt for wt, info in ch_rot)
        ca_bench = sum(info[1] * (1.0 - info[9]) * wt for wt, info in ca_rot)
        ch_top1 = max((info[1] for _, info in ch_rot), default=18.0)
        ca_top1 = max((info[1] for _, info in ca_rot), default=18.0)
        top_lam = sorted((info[7] * info[8] * wt for wt, info in c_both), reverse=True)[:2]

        out_cols["cont_pb_any_30_pts"][idx] = _prob_any(cp30_h + cp30_a)
        out_cols["cont_pb_any_5_3pm"][idx] = _prob_any(cp5_h + cp5_a)
        out_cols["cont_pb_2plus_dd"][idx] = _poisson_binomial_at_least_two(cpdd_all)
        out_cols["cont_pb_home_25"][idx] = cp25_h
        out_cols["cont_pb_away_25"][idx] = cp25_a
        out_cols["cont_pb_expected_losing_25"][idx] = p_home * cp25_a + (1.0 - p_home) * cp25_h
        out_cols["cont_proj_home_bench_pts"][idx] = ch_bench
        out_cols["cont_proj_away_bench_pts"][idx] = ca_bench
        out_cols["cont_proj_bench_diff"][idx] = ch_bench - ca_bench
        out_cols["cont_sum_p_dd"][idx] = sum(cpdd_all)
        out_cols["cont_top1_pts_sum"][idx] = ch_top1 + ca_top1
        out_cols["cont_top1_pts_max"][idx] = max(ch_top1, ca_top1)
        out_cols["cont_top2_3pm_lambda_sum"][idx] = sum(top_lam)
        out_cols["cont_team_max_p30_home"][idx] = max(cp30_h, default=0.05)
        out_cols["cont_team_max_p30_away"][idx] = max(cp30_a, default=0.05)
        out_cols["cont_team_max_p5_3pm_home"][idx] = max(cp5_h, default=0.04)
        out_cols["cont_team_max_p5_3pm_away"][idx] = max(cp5_a, default=0.04)

        # Prior-game DNP / availability-weighted player distribution features (M4)
        dh_rot, dh_meta = _dnp_rotation(hid, out_ids)
        da_rot, da_meta = _dnp_rotation(aid, out_ids)
        d_both = dh_rot + da_rot

        dp30_h = _cont_p30(dh_rot)
        dp30_a = _cont_p30(da_rot)
        dp5_h = _cont_p5(dh_rot)
        dp5_a = _cont_p5(da_rot)
        dpdd_all = _cont_pdd(d_both)
        dp25_h = _prob_any(_cont_p25(dh_rot))
        dp25_a = _prob_any(_cont_p25(da_rot))
        dh_bench = sum(info[1] * (1.0 - info[9]) * wt for wt, info in dh_rot)
        da_bench = sum(info[1] * (1.0 - info[9]) * wt for wt, info in da_rot)
        dh_top1 = max((info[1] for _, info in dh_rot), default=18.0)
        da_top1 = max((info[1] for _, info in da_rot), default=18.0)
        d_top_lam = sorted((info[7] * info[8] * wt for wt, info in d_both), reverse=True)[:2]

        out_cols["dnp_pb_any_30_pts"][idx] = _prob_any(dp30_h + dp30_a)
        out_cols["dnp_pb_any_5_3pm"][idx] = _prob_any(dp5_h + dp5_a)
        out_cols["dnp_pb_2plus_dd"][idx] = _poisson_binomial_at_least_two(dpdd_all)
        out_cols["dnp_pb_home_25"][idx] = dp25_h
        out_cols["dnp_pb_away_25"][idx] = dp25_a
        out_cols["dnp_pb_expected_losing_25"][idx] = p_home * dp25_a + (1.0 - p_home) * dp25_h
        out_cols["dnp_sum_p_dd"][idx] = sum(dpdd_all)
        out_cols["dnp_top1_pts_sum"][idx] = dh_top1 + da_top1
        out_cols["dnp_top1_pts_max"][idx] = max(dh_top1, da_top1)
        out_cols["dnp_top2_3pm_lambda_sum"][idx] = sum(d_top_lam)
        out_cols["dnp_team_max_p30_home"][idx] = max(dp30_h, default=0.05)
        out_cols["dnp_team_max_p30_away"][idx] = max(dp30_a, default=0.05)
        out_cols["dnp_team_max_p5_3pm_home"][idx] = max(dp5_h, default=0.04)
        out_cols["dnp_team_max_p5_3pm_away"][idx] = max(dp5_a, default=0.04)
        out_cols["dnp_proj_home_bench_pts"][idx] = dh_bench
        out_cols["dnp_proj_away_bench_pts"][idx] = da_bench
        out_cols["dnp_proj_bench_diff"][idx] = dh_bench - da_bench

        out_cols["home_missing_star_pts"][idx] = dh_meta["missing_star_pts"]
        out_cols["away_missing_star_pts"][idx] = da_meta["missing_star_pts"]
        out_cols["sum_missing_star_pts"][idx] = (
            dh_meta["missing_star_pts"] + da_meta["missing_star_pts"]
        )
        out_cols["diff_missing_star_pts"][idx] = (
            dh_meta["missing_star_pts"] - da_meta["missing_star_pts"]
        )
        out_cols["home_prior_dnp_inj_pts"][idx] = dh_meta["prior_dnp_inj_pts"]
        out_cols["away_prior_dnp_inj_pts"][idx] = da_meta["prior_dnp_inj_pts"]
        out_cols["sum_prior_dnp_inj_pts"][idx] = (
            dh_meta["prior_dnp_inj_pts"] + da_meta["prior_dnp_inj_pts"]
        )
        out_cols["home_top1_avail_prob"][idx] = dh_meta["top1_avail_prob"]
        out_cols["away_top1_avail_prob"][idx] = da_meta["top1_avail_prob"]
        out_cols["min_top1_avail_prob"][idx] = min(
            dh_meta["top1_avail_prob"], da_meta["top1_avail_prob"]
        )
        out_cols["home_avail_pts_ratio"][idx] = dh_meta["avail_pts_ratio"]
        out_cols["away_avail_pts_ratio"][idx] = da_meta["avail_pts_ratio"]
        out_cols["sum_avail_pts_ratio"][idx] = (
            dh_meta["avail_pts_ratio"] + da_meta["avail_pts_ratio"]
        )

        # Update player & team state ONLY AFTER recording pre-game features
        for tid in (hid, aid):
            players = game_team_players.get((gid, tid))
            if not players:
                continue
            roster_ids: list[int] = []
            for p_tuple in players:
                pid = p_tuple[0]
                roster_ids.append(pid)
                dq = player_hist.get(pid)
                if dq is None:
                    dq = deque(maxlen=15)
                    player_hist[pid] = dq
                dq.append(p_tuple[1:8])

                _, _, _, _, _, pts, fg3a, mins, reb, ast, fg3m, st_flag = p_tuple
                old = cont_state.get(pid)
                if old is None:
                    cont_state[pid] = [
                        1.0,
                        mins,
                        pts,
                        30.0,
                        reb,
                        6.0,
                        ast,
                        4.0,
                        fg3m,
                        fg3a,
                        fg3a,
                        st_flag,
                    ]
                else:
                    ng, mm, pm, pv, rm, rv, am, av, s3m, s3a, m3a, stm = old
                    a = max(ewm_alpha, 1.0 / (ng + 1.0))
                    cont_state[pid] = [
                        ng + 1.0,
                        (1.0 - a) * mm + a * mins,
                        (1.0 - a) * pm + a * pts,
                        (1.0 - a) * pv + a * (pts - pm) ** 2,
                        (1.0 - a) * rm + a * reb,
                        (1.0 - a) * rv + a * (reb - rm) ** 2,
                        (1.0 - a) * am + a * ast,
                        (1.0 - a) * av + a * (ast - am) ** 2,
                        s3m * 0.97 + fg3m,
                        s3a * 0.97 + fg3a,
                        (1.0 - a) * m3a + a * fg3a,
                        (1.0 - a) * stm + a * st_flag,
                    ]
            t_dq = team_recent_rosters.get(tid)
            if t_dq is None:
                t_dq = deque(maxlen=3)
                team_recent_rosters[tid] = t_dq
            t_dq.append(roster_ids)

            t_dq5 = team_recent_rosters_5.get(tid)
            if t_dq5 is None:
                t_dq5 = deque(maxlen=5)
                team_recent_rosters_5[tid] = t_dq5
            t_dq5.append(roster_ids)

            g_dq = team_recent_games.get(tid)
            if g_dq is None:
                g_dq = deque(maxlen=5)
                team_recent_games[tid] = g_dq
            g_dq.append(gid)

    res = pd.DataFrame({"game_id": ordered_games["game_id"].values})
    for col, arr in out_cols.items():
        res[col] = arr
    return res
