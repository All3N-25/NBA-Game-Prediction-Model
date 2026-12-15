"""Strictly causal player-level rolling stats and Poisson-binomial prop probabilities."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from math import erfc, exp, log, sqrt

import numpy as np
import pandas as pd
from scipy.stats import norm

_SQRT2 = sqrt(2.0)
_INV_SQRT_2PI = 1.0 / sqrt(2.0 * np.pi)


def _norm_sf(x: float, mu: float, sd: float) -> float:
    """Fast exact Normal survival function P(X >= x) via erfc."""
    return 0.5 * erfc((x - mu) / (max(1e-6, sd) * _SQRT2))


def _logit(p: float) -> float:
    pc = max(0.005, min(0.995, p))
    return log(pc / (1.0 - pc))


def _nb_p_ge5(mu: float, var: float) -> float:
    """Exact P(X >= 5) for overdispersed Negative Binomial(mean=mu, var=var)."""
    if mu <= 1e-4:
        return 0.0
    if var <= mu * 1.01:
        cdf4 = exp(-mu) * (1.0 + mu + mu**2 / 2.0 + mu**3 / 6.0 + mu**4 / 24.0)
        return float(max(0.0, min(0.99, 1.0 - cdf4)))
    r = (mu * mu) / (var - mu)
    p = mu / var
    q = 1.0 - p
    pk = exp(r * log(max(1e-12, p)))
    cdf = pk
    for k in range(1, 5):
        pk = pk * ((r + k - 1.0) * q / k)
        cdf += pk
    return float(max(0.0, min(0.99, 1.0 - cdf)))


def _sigmoid(x: float) -> float:
    if x >= 20.0:
        return 1.0
    if x <= -20.0:
        return 0.0
    return 1.0 / (1.0 + exp(-x))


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
        "field_goals_attempted",
        "free_throws_attempted",
        "offensive_rebounds",
        "turnovers",
        "fouls",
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
    pb["near_dd"] = (
        (pb["points"] >= 8.0) & ((pb["rebounds"] >= 8.0) | (pb["assists"] >= 8.0))
    ).astype(np.float64)
    pb["usg_num"] = (
        pb["field_goals_attempted"] + 0.44 * pb["free_throws_attempted"] + pb["turnovers"]
    ).astype(np.float64)
    pb["fg2a"] = (
        pb["field_goals_attempted"] - pb["three_point_field_goals_attempted"]
    ).clip(lower=0.0).astype(np.float64)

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
    PlayerTuple = tuple[
        int,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
    ]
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
            "turnovers",
            "steals",
            "fouls",
            "free_throws_attempted",
            "usg_num",
            "near_dd",
            "field_goals_attempted",
            "fg2a",
            "offensive_rebounds",
            "blocks",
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
                float(row.turnovers),
                float(row.steals),
                float(row.fouls),
                float(row.free_throws_attempted),
                float(row.usg_num),
                float(row.near_dd),
                float(row.field_goals_attempted),
                float(row.fg2a),
                float(row.offensive_rebounds),
                float(row.blocks),
            )
        )

    # Per-player rolling window (last 15 games) for M2 features
    player_hist: dict[int, deque[tuple[float, float, float, float, float, float, float]]] = {}
    # Per-player continuous EWMA state for M3 features:
    # [n, min_m, pts_m, pts_v, reb_m, reb_v, ast_m, ast_v, s3m, s3a, m3a, starter_m]
    cont_state: dict[int, list[float]] = {}
    # Per-player extended EWMA state for V2 player-prop features (strictly causal):
    # [ng, pts_fast, min_fast, starter_fast, n_starts, pts_start_m, n_bench, pts_bench_m,
    #  min_bench_m, emp_dd_m, emp_30_m, emp_25_m, emp_5_3pm_m, fg3m_m, fg3m_v,
    #  tov_m, stl_m, pf_m, fta_m, usg_m, near_dd_m, fga_m, fg2a_m, oreb_m, blk_m, stl_fast]
    rich_state: dict[int, list[float]] = {}
    # Strictly causal team/opponent matchup context from player_box:
    # [nt, pts_for, pts_allowed, opp_max_pts, opp_has_30, opp_has_25, opp_dd_cnt,
    #  opp_reb, opp_ast, opp_3pm, opp_has_5_3pm, opp_bench_pts, n_losses, has_25_in_loss,
    #  n_wins, opp_has_25_in_win]
    team_ctx: dict[int, list[float]] = {}
    team_last_starters: dict[int, set[int]] = {}
    team_season_rosters_5: dict[int, deque[list[int]]] = {}
    team_season_games_5: dict[int, deque[int]] = {}
    team_last_season: dict[int, int] = {}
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

    def _team_ctx_vals(tid: int) -> tuple[float, ...]:
        st = team_ctx.get(tid)
        if st is None:
            return (
                113.0,
                113.0,
                29.0,
                0.42,
                0.72,
                1.80,
                44.0,
                26.0,
                13.0,
                0.38,
                36.0,
                0.62,
                0.62,
            )
        nt, pf, pa, omp, o30, o25, odd, oreb, oast, o3m, o5, obp, nl, h25l, nw, oh25w = st
        w = nt / (nt + 8.0)
        wl = nl / (nl + 6.0)
        ww = nw / (nw + 6.0)
        return (
            w * pf + (1.0 - w) * 113.0,
            w * pa + (1.0 - w) * 113.0,
            w * omp + (1.0 - w) * 29.0,
            w * o30 + (1.0 - w) * 0.42,
            w * o25 + (1.0 - w) * 0.72,
            w * odd + (1.0 - w) * 1.80,
            w * oreb + (1.0 - w) * 44.0,
            w * oast + (1.0 - w) * 26.0,
            w * o3m + (1.0 - w) * 13.0,
            w * o5 + (1.0 - w) * 0.38,
            w * obp + (1.0 - w) * 36.0,
            wl * h25l + (1.0 - wl) * 0.62,
            ww * oh25w + (1.0 - ww) * 0.62,
        )

    def _v2_team_candidates(
        tid: int, out_ids: frozenset[int], cur_season: int | None
    ) -> tuple[list[dict[str, float]], dict[str, float]]:
        """Build availability-weighted rotation with usage redistribution & starter promotion."""
        # Prefer current-season recent games when available (eliminates April->Oct stale rosters!)
        if (
            cur_season is not None
            and team_last_season.get(tid) == cur_season
            and team_season_rosters_5.get(tid)
        ):
            recent_r = team_season_rosters_5.get(tid)
            recent_g = team_season_games_5.get(tid)
        else:
            recent_r = team_recent_rosters_5.get(tid)
            recent_g = team_recent_games.get(tid)
        empty_summary = {
            "missing_starters": 0.0,
            "missing_usg_share": 0.0,
            "missing_min_frac": 0.0,
            "missing_tov": 0.0,
            "missing_fta": 0.0,
            "promo_bench_pts": 35.0,
            "promo_bench_min": 80.0,
            "bench_top1_pts": 11.0,
            "bench_top2_pts": 19.0,
            "bench_depth_cnt": 3.0,
            "bench_usg": 28.0,
            "starter_min": 160.0,
            "implied_bench_min": 80.0,
            "implied_bench_pts": 35.0,
            "proj_tov": 13.5,
            "proj_stl": 7.5,
            "proj_stl_fast": 7.5,
            "starter_stl": 4.8,
            "starter_tov": 9.0,
            "proj_tov_per_usg": 0.12,
            "proj_pf": 19.5,
            "proj_fta": 22.0,
            "starter_fta": 15.0,
            "top2_fta": 10.0,
            "proj_2pa": 52.0,
            "proj_fta_rate": 0.25,
            "proj_oreb": 10.5,
            "proj_blk": 5.0,
            "proj_reb": 44.0,
            "proj_ast": 26.0,
            "rot_pts_sum": 110.0,
        }
        if not recent_r or not recent_g:
            return [], empty_summary

        last_gid = recent_g[-1]
        last_inj = game_team_dnp_inj.get((last_gid, tid), set())
        last_cd = game_team_dnp_cd.get((last_gid, tid), set())
        last_st = team_last_starters.get(tid, set())

        cand_ago: dict[int, int] = {}
        n_rec = len(recent_r)
        for pos, roster in enumerate(recent_r):
            ago = n_rec - 1 - pos
            for pid in roster:
                cand_ago[pid] = min(cand_ago.get(pid, 99), ago)

        cands: list[dict[str, float]] = []
        tot_usg_pool = 0.0
        miss_usg_pool = 0.0
        tot_min_pool = 0.0
        miss_min_pool = 0.0
        missing_starters = 0.0
        missing_tov = 0.0
        missing_fta = 0.0

        for pid, ago in cand_ago.items():
            info = _cont_rates(pid)
            rst = rich_state.get(pid)
            min_m, pts_m, pts_sd, reb_m, reb_sd, ast_m, ast_sd, p3, a3, st_m = info
            if rst is None:
                ng_r = 0.0
                pts_fast = pts_m
                min_fast = min_m
                st_fast = st_m
                pts_bench_eb = pts_m * 0.68
                min_bench_eb = min_m * 0.68
                emp_dd = 0.05
                emp_30 = 0.02
                emp_25 = 0.06
                emp_5 = 0.02
                fg3m_m = p3 * a3
                fg3m_v = fg3m_m * 1.25
                tov_m = 1.2
                stl_m = 0.7
                pf_m = 1.9
                fta_m = 2.0
                usg_m = 10.0
                near_dd = 0.08
                fga_m = 7.5
                fg2a_m = 5.0
                oreb_m = 1.0
                blk_m = 0.45
                stl_fast = 0.7
            else:
                (
                    ng_r,
                    pts_fast,
                    min_fast,
                    st_fast,
                    _ns,
                    _pts_st,
                    nb,
                    pts_b,
                    min_b,
                    emp_dd,
                    emp_30,
                    emp_25,
                    emp_5,
                    fg3m_m,
                    fg3m_v,
                    tov_m,
                    stl_m,
                    pf_m,
                    fta_m,
                    usg_m,
                    near_dd,
                    fga_m,
                    fg2a_m,
                    oreb_m,
                    blk_m,
                    stl_fast,
                ) = rst
                wb = nb / (nb + 4.0)
                pts_bench_eb = wb * pts_b + (1.0 - wb) * (pts_m * 0.68)
                min_bench_eb = wb * min_b + (1.0 - wb) * (min_m * 0.68)
                wr = ng_r / (ng_r + 6.0)
                tov_m = wr * tov_m + (1.0 - wr) * 1.2
                stl_m = wr * stl_m + (1.0 - wr) * 0.7
                stl_fast = wr * stl_fast + (1.0 - wr) * 0.7
                pf_m = wr * pf_m + (1.0 - wr) * 1.9
                fta_m = wr * fta_m + (1.0 - wr) * 2.0
                usg_m = wr * usg_m + (1.0 - wr) * 10.0
                near_dd = wr * near_dd + (1.0 - wr) * 0.08
                fga_m = wr * fga_m + (1.0 - wr) * 7.5
                fg2a_m = wr * fg2a_m + (1.0 - wr) * 5.0
                oreb_m = wr * oreb_m + (1.0 - wr) * 1.0
                blk_m = wr * blk_m + (1.0 - wr) * 0.45

            is_hi = min_m >= 24.0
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

            was_st = 1.0 if pid in last_st else 0.0
            tot_usg_pool += usg_m
            tot_min_pool += min_m
            if ago >= 1 or pid in out_ids:
                miss_w = 1.0 - p_avail
                miss_usg_pool += usg_m * miss_w
                miss_min_pool += min_m * miss_w
                missing_tov += tov_m * miss_w
                missing_fta += fta_m * miss_w
                if was_st > 0.5 or st_fast >= 0.6:
                    missing_starters += miss_w

            if p_avail <= 0.0:
                continue

            # Blend medium-term EWMA pts with recent form
            pts_blend = 0.72 * pts_m + 0.28 * pts_fast
            starter_score = (
                0.55 * was_st + 0.30 * st_fast + 0.15 * min(1.0, min_fast / 34.0)
            ) * p_avail
            cands.append(
                {
                    "pid": float(pid),
                    "ago": float(ago),
                    "p_avail": p_avail,
                    "ng": ng_r,
                    "min_m": min_m,
                    "min_fast": min_fast,
                    "pts_m": pts_m,
                    "pts_blend": pts_blend,
                    "pts_sd": pts_sd,
                    "reb_m": reb_m,
                    "reb_sd": reb_sd,
                    "ast_m": ast_m,
                    "ast_sd": ast_sd,
                    "p3": p3,
                    "a3": a3,
                    "fg3m_m": fg3m_m,
                    "fg3m_v": fg3m_v,
                    "emp_dd": emp_dd,
                    "emp_30": emp_30,
                    "emp_25": emp_25,
                    "emp_5": emp_5,
                    "near_dd": near_dd,
                    "tov_m": tov_m,
                    "stl_m": stl_m,
                    "stl_fast": stl_fast,
                    "pf_m": pf_m,
                    "fta_m": fta_m,
                    "usg_m": usg_m,
                    "fga_m": fga_m,
                    "fg2a_m": fg2a_m,
                    "oreb_m": oreb_m,
                    "blk_m": blk_m,
                    "pts_bench_eb": pts_bench_eb,
                    "min_bench_eb": min_bench_eb,
                    "starter_score": starter_score,
                }
            )

        miss_usg_share = min(0.35, miss_usg_pool / max(1.0, tot_usg_pool))
        miss_min_frac = min(0.35, miss_min_pool / max(1.0, tot_min_pool))

        # Sort by starter_score to assign projected Starting 5 vs Bench (with promotion!)
        cands_by_st = sorted(cands, key=lambda d: d["starter_score"], reverse=True)
        starter_cands = cands_by_st[:5]
        bench_cands = cands_by_st[5:12]
        promo_bench_pts = sum(d["pts_bench_eb"] * d["p_avail"] for d in bench_cands)
        promo_bench_min = sum(d["min_bench_eb"] * d["p_avail"] for d in bench_cands)
        bench_pts_sorted = sorted(
            (d["pts_bench_eb"] * d["p_avail"] for d in bench_cands), reverse=True
        )
        bench_top1_pts = bench_pts_sorted[0] if bench_pts_sorted else 8.0
        bench_top2_pts = sum(bench_pts_sorted[:2]) if bench_pts_sorted else 15.0
        bench_depth_cnt = sum(
            d["p_avail"] * _sigmoid((d["pts_bench_eb"] - 6.0) / 2.0) for d in bench_cands
        )
        bench_usg = sum(d["usg_m"] * 0.72 * d["p_avail"] for d in bench_cands)
        starter_min = sum(d["min_fast"] * d["p_avail"] for d in starter_cands)
        implied_bench_min = max(25.0, min(140.0, 240.0 - starter_min))
        bench_ppm = promo_bench_pts / max(20.0, promo_bench_min)
        implied_bench_pts = bench_ppm * implied_bench_min
        starter_stl = sum(d["stl_m"] * d["p_avail"] for d in starter_cands)
        starter_tov = sum(d["tov_m"] * d["p_avail"] for d in starter_cands)
        starter_fta = sum(d["fta_m"] * d["p_avail"] for d in starter_cands)

        # Keep top-10 by expected minutes for counting props & minutes-normalized lineup stats
        cands.sort(key=lambda d: d["min_m"] * d["p_avail"], reverse=True)
        top10 = cands[:10]
        raw_min_sum = sum(d["min_m"] * d["p_avail"] for d in top10)
        min_norm = min(1.30, max(0.85, 240.0 / max(120.0, raw_min_sum)))
        rot_pts_sum = sum(d["pts_blend"] * d["p_avail"] for d in top10) * min_norm
        proj_tov = sum(d["tov_m"] * d["p_avail"] for d in top10) * min_norm
        proj_usg = sum(d["usg_m"] * d["p_avail"] for d in top10) * min_norm
        proj_fga = sum(d["fga_m"] * d["p_avail"] for d in top10) * min_norm
        proj_fta = sum(d["fta_m"] * d["p_avail"] for d in top10) * min_norm
        fta_sorted = sorted((d["fta_m"] * d["p_avail"] for d in top10), reverse=True)

        summary = {
            "missing_starters": float(missing_starters),
            "missing_usg_share": float(miss_usg_share),
            "missing_min_frac": float(miss_min_frac),
            "missing_tov": float(missing_tov),
            "missing_fta": float(missing_fta),
            "promo_bench_pts": float(promo_bench_pts),
            "promo_bench_min": float(promo_bench_min),
            "bench_top1_pts": float(bench_top1_pts),
            "bench_top2_pts": float(bench_top2_pts),
            "bench_depth_cnt": float(bench_depth_cnt),
            "bench_usg": float(bench_usg),
            "starter_min": float(starter_min),
            "implied_bench_min": float(implied_bench_min),
            "implied_bench_pts": float(implied_bench_pts),
            "proj_tov": float(proj_tov),
            "proj_stl": float(sum(d["stl_m"] * d["p_avail"] for d in top10) * min_norm),
            "proj_stl_fast": float(sum(d["stl_fast"] * d["p_avail"] for d in top10) * min_norm),
            "starter_stl": float(starter_stl),
            "starter_tov": float(starter_tov),
            "proj_tov_per_usg": float(proj_tov / max(40.0, proj_usg)),
            "proj_pf": float(sum(d["pf_m"] * d["p_avail"] for d in top10) * min_norm),
            "proj_fta": float(proj_fta),
            "starter_fta": float(starter_fta),
            "top2_fta": float(sum(fta_sorted[:2])),
            "proj_2pa": float(sum(d["fg2a_m"] * d["p_avail"] for d in top10) * min_norm),
            "proj_fta_rate": float(proj_fta / max(40.0, proj_fga)),
            "proj_oreb": float(sum(d["oreb_m"] * d["p_avail"] for d in top10) * min_norm),
            "proj_blk": float(sum(d["blk_m"] * d["p_avail"] for d in top10) * min_norm),
            "proj_reb": float(sum(d["reb_m"] * d["p_avail"] for d in top10) * min_norm),
            "proj_ast": float(sum(d["ast_m"] * d["p_avail"] for d in top10) * min_norm),
            "rot_pts_sum": float(max(85.0, rot_pts_sum)),
        }
        return top10, summary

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
        # V2 strictly causal player-prop features (verified via 17-fold chronological ablations)
        # 30+ pts
        "v2_eb_pb_any_30_pts": np.zeros(n_games, dtype=np.float64),
        "v2_top1_pts_share_max": np.zeros(n_games, dtype=np.float64),
        "v2_top1_pts_share_sum": np.zeros(n_games, dtype=np.float64),
        "v2_n_20ppg_avail": np.zeros(n_games, dtype=np.float64),
        "v2_opp_max_pts_allowed_sum": np.zeros(n_games, dtype=np.float64),
        # Losing team 25+ pts
        "v2_eb_pb_losing_25": np.zeros(n_games, dtype=np.float64),
        "v2_eb_pb_losing_25_logit": np.zeros(n_games, dtype=np.float64),
        "v2_exp_loser_has_25_in_loss": np.zeros(n_games, dtype=np.float64),
        "v2_exp_winner_opp_has_25_in_win": np.zeros(n_games, dtype=np.float64),
        "v2_exp_loser_has_25_combo": np.zeros(n_games, dtype=np.float64),
        # 2+ Double-Doubles
        "v2_eb_pb_2plus_dd": np.zeros(n_games, dtype=np.float64),
        "v2_eb_sum_p_dd": np.zeros(n_games, dtype=np.float64),
        "v2_top1_p_dd": np.zeros(n_games, dtype=np.float64),
        "v2_top2_p_dd": np.zeros(n_games, dtype=np.float64),
        "v2_top3_p_dd": np.zeros(n_games, dtype=np.float64),
        # 5+ 3PM
        "v2_eb_pb_any_5_3pm": np.zeros(n_games, dtype=np.float64),
        "v2_eb_pb_any_5_3pm_logit": np.zeros(n_games, dtype=np.float64),
        "v2_opp_3pm_allowed_sum": np.zeros(n_games, dtype=np.float64),
        "v2_opp_has_5_3pm_allowed_sum": np.zeros(n_games, dtype=np.float64),
        "v2_top1_3pa_max": np.zeros(n_games, dtype=np.float64),
        # Bench scoring (starter promotion + bench-role scoring)
        "v2_promo_home_bench_pts": np.zeros(n_games, dtype=np.float64),
        "v2_promo_away_bench_pts": np.zeros(n_games, dtype=np.float64),
        "v2_promo_bench_diff": np.zeros(n_games, dtype=np.float64),
        "v2_promo_bench_min_diff": np.zeros(n_games, dtype=np.float64),
        "v2_diff_bench_top1_pts": np.zeros(n_games, dtype=np.float64),
        "v2_bench_top2_pts_diff": np.zeros(n_games, dtype=np.float64),
        "v2_diff_bench_depth_cnt": np.zeros(n_games, dtype=np.float64),
        "v2_diff_opp_bench_allowed": np.zeros(n_games, dtype=np.float64),
        "v2_implied_bench_pts_diff": np.zeros(n_games, dtype=np.float64),
        # Lineup Turnovers & Steals
        "v2_proj_home_stl": np.zeros(n_games, dtype=np.float64),
        "v2_proj_away_stl": np.zeros(n_games, dtype=np.float64),
        "v2_proj_stl_diff": np.zeros(n_games, dtype=np.float64),
        "v2_proj_tov_diff": np.zeros(n_games, dtype=np.float64),
        "v2_proj_stl_fast_diff": np.zeros(n_games, dtype=np.float64),
        # Lineup Personal Fouls / Foul-Drawing (FTA, 2PA, FTA-rate, OREB)
        "v2_proj_home_fta": np.zeros(n_games, dtype=np.float64),
        "v2_proj_away_fta": np.zeros(n_games, dtype=np.float64),
        "v2_proj_fta_diff": np.zeros(n_games, dtype=np.float64),
        "v2_proj_home_2pa": np.zeros(n_games, dtype=np.float64),
        "v2_proj_away_2pa": np.zeros(n_games, dtype=np.float64),
        "v2_proj_2pa_diff": np.zeros(n_games, dtype=np.float64),
        "v2_proj_fta_rate_diff": np.zeros(n_games, dtype=np.float64),
        "v2_proj_oreb_diff": np.zeros(n_games, dtype=np.float64),
    }

    z_sp_arr = (
        norm.ppf(np.clip(home_win_probs, 0.02, 0.98))
        if home_win_probs is not None
        else np.full(n_games, float(norm.ppf(0.55)), dtype=np.float64)
    )
    has_season_col = "season" in ordered_games.columns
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

        # V2 strictly causal player-prop feature computation (using prior games ONLY)
        cur_season = int(row.season) if has_season_col else None
        vh_cands, vh_sum = _v2_team_candidates(hid, out_ids, cur_season)
        va_cands, va_sum = _v2_team_candidates(aid, out_ids, cur_season)
        h_ctx = _team_ctx_vals(hid)
        a_ctx = _team_ctx_vals(aid)
        # h_ctx: (pf, pa, opp_max_pts, opp_has_30, opp_has_25, opp_dd, opp_reb,
        #         opp_ast, opp_3pm, opp_has_5, opp_bench, has_25_in_loss, opp_has_25_in_win)

        # Market spread & inverse-Mills conditional losing-team score expectations
        p_h_clip = max(0.02, min(0.98, p_home))
        z_sp = float(z_sp_arr[idx])
        mu_m = 12.0 * z_sp
        phi_z = _INV_SQRT_2PI * exp(-0.5 * z_sp * z_sp)
        exp_m_if_h_loss = mu_m - 12.0 * phi_z / (1.0 - p_h_clip)
        exp_m_if_a_loss = mu_m + 12.0 * phi_z / p_h_clip
        base_tot = 0.5 * (h_ctx[0] + a_ctx[1]) + 0.5 * (a_ctx[0] + h_ctx[1])
        exp_h_pts_uncond = 0.5 * (base_tot + mu_m)
        exp_a_pts_uncond = 0.5 * (base_tot - mu_m)
        exp_h_pts_if_loss = 0.5 * (base_tot + exp_m_if_h_loss)
        exp_a_pts_if_loss = 0.5 * (base_tot - exp_m_if_a_loss)

        # Opponent & usage-redistribution multipliers (gently shrunk toward 1.0)
        h_opp_pts_mult = max(0.90, min(1.12, 1.0 + 0.45 * (a_ctx[1] / 113.0 - 1.0)))
        a_opp_pts_mult = max(0.90, min(1.12, 1.0 + 0.45 * (h_ctx[1] / 113.0 - 1.0)))
        h_opp_3pm_mult = max(0.88, min(1.15, 1.0 + 0.45 * (a_ctx[8] / 13.0 - 1.0)))
        a_opp_3pm_mult = max(0.88, min(1.15, 1.0 + 0.45 * (h_ctx[8] / 13.0 - 1.0)))
        h_opp_dd_mult = max(
            0.90, min(1.12, 1.0 + 0.35 * (0.5 * (a_ctx[6] / 44.0 + a_ctx[7] / 26.0) - 1.0))
        )
        a_opp_dd_mult = max(
            0.90, min(1.12, 1.0 + 0.35 * (0.5 * (h_ctx[6] / 44.0 + h_ctx[7] / 26.0) - 1.0))
        )
        h_usg_boost = 1.0 + 0.35 * vh_sum["missing_usg_share"]
        a_usg_boost = 1.0 + 0.35 * va_sum["missing_usg_share"]

        # Conditional losing-score ratio relative to team's normal scoring baseline
        h_loss_ratio = max(
            0.78, min(1.06, 1.0 + 0.70 * (exp_h_pts_if_loss / max(85.0, h_ctx[0]) - 1.0))
        )
        a_loss_ratio = max(
            0.78, min(1.06, 1.0 + 0.70 * (exp_a_pts_if_loss / max(85.0, a_ctx[0]) - 1.0))
        )
        # Blowout discount if expected losing margin is huge (stars sit Q4)
        h_blow_disc = max(0.90, 1.0 - 0.004 * max(0.0, abs(exp_m_if_h_loss) - 10.0))
        a_blow_disc = max(0.90, 1.0 - 0.004 * max(0.0, abs(exp_m_if_a_loss) - 10.0))
        h_loss_scale = h_loss_ratio * h_blow_disc
        a_loss_scale = a_loss_ratio * a_blow_disc

        # Compute per-player distributional probabilities for Home and Away
        def _team_v2_probs(
            cands: list[dict[str, float]],
            opp_pts_m: float,
            opp_3pm_m: float,
            opp_dd_m: float,
            usg_b: float,
            loss_scale: float,
            team_exp_pts: float,
        ) -> dict[str, object]:
            p30_eb: list[float] = []
            p30_adj: list[float] = []
            p30_unadj: list[float] = []
            p25_cond: list[float] = []
            p25_eb: list[float] = []
            pdd_eb: list[float] = []
            p5_nb: list[float] = []
            p5_eb: list[float] = []
            pts_list: list[float] = []
            lam3_list: list[float] = []
            fg3a_list: list[float] = []
            n20 = 0.0
            near_dd_sum = 0.0

            for d in cands:
                pa = d["p_avail"]
                ng_r = d["ng"]
                # Only active (ago == 0) players absorb missing-teammate usage
                ub = usg_b if d["ago"] < 0.5 else 1.0
                pts_adj = d["pts_blend"] * opp_pts_m * ub
                pts_sd = d["pts_sd"]
                w_emp = ng_r / (ng_r + 18.0)

                # 30+ pts: Normal + Parametric-Prior EB
                p30_raw = _norm_sf(29.5, d["pts_blend"] * opp_pts_m, pts_sd)
                p30_u = _norm_sf(29.5, pts_adj, pts_sd)
                # Shift empirical rate gently by ratio of adjusted/unadjusted Normal tail
                base_n30 = max(1e-4, _norm_sf(29.5, d["pts_m"], pts_sd))
                ratio_30 = max(0.5, min(1.8, p30_u / base_n30))
                p30_e = w_emp * min(0.95, d["emp_30"] * ratio_30) + (1.0 - w_emp) * p30_u
                p30_unadj.append(max(0.0, min(0.99, p30_raw * pa)))
                p30_adj.append(max(0.0, min(0.99, p30_u * pa)))
                p30_eb.append(max(0.0, min(0.99, p30_e * pa)))

                # 25+ pts conditional on team losing
                pts_if_loss = pts_adj * loss_scale
                p25_c = _norm_sf(24.5, pts_if_loss, pts_sd)
                base_n25 = max(1e-4, _norm_sf(24.5, d["pts_m"], pts_sd))
                ratio_25 = max(0.45, min(1.6, p25_c / base_n25))
                p25_e = w_emp * min(0.95, d["emp_25"] * ratio_25) + (1.0 - w_emp) * p25_c
                p25_cond.append(max(0.0, min(0.99, p25_c * pa)))
                p25_eb.append(max(0.0, min(0.99, p25_e * pa)))

                # Double-Double: Parametric-Prior EB correcting independent Normal downward bias
                pp10 = _norm_sf(9.5, pts_adj, pts_sd)
                pr10 = _norm_sf(9.5, d["reb_m"] * opp_dd_m * (1.0 + 0.25 * (ub - 1.0)), d["reb_sd"])
                pa10 = _norm_sf(9.5, d["ast_m"] * opp_dd_m * (1.0 + 0.25 * (ub - 1.0)), d["ast_sd"])
                pdd_ind = pp10 * pr10 + pp10 * pa10 + pr10 * pa10 - 2.0 * pp10 * pr10 * pa10
                # Empirical Bayes weighting player empirical DD rate (captures correlation)
                w_dd = ng_r / (ng_r + 12.0)
                pdd_e = w_dd * min(0.98, d["emp_dd"] * opp_dd_m * ub) + (1.0 - w_dd) * pdd_ind
                pdd_eb.append(max(0.0, min(0.99, pdd_e * pa)))
                near_dd_sum += d["near_dd"] * pa

                # 5+ 3PM: Negative Binomial (overdispersed Fano ~ 1.25) + Parametric-Prior EB
                lam3 = max(0.01, d["p3"] * d["a3"] * opp_3pm_m * (1.0 + 0.5 * (ub - 1.0)))
                w_v3 = ng_r / (ng_r + 15.0)
                fano_emp = d["fg3m_v"] / max(0.25, d["fg3m_m"])
                fano_eb = w_v3 * max(1.02, min(2.2, fano_emp)) + (1.0 - w_v3) * 1.25
                p5_n = _nb_p_ge5(lam3, lam3 * fano_eb)
                w_5 = ng_r / (ng_r + 22.0)
                p5_e = w_5 * min(0.90, d["emp_5"] * opp_3pm_m) + (1.0 - w_5) * p5_n
                p5_nb.append(max(0.0, min(0.99, p5_n * pa)))
                p5_eb.append(max(0.0, min(0.99, p5_e * pa)))

                pts_eff = pts_adj * pa
                pts_list.append(pts_eff)
                lam3_list.append(lam3 * pa)
                fg3a_list.append(d["a3"] * pa)
                n20 += pa * _sigmoid((pts_adj - 20.0) / 3.0)

            pts_sorted = sorted(pts_list, reverse=True)
            top1_p = pts_sorted[0] if pts_sorted else 18.0
            top2_p = pts_sorted[1] if len(pts_sorted) > 1 else 13.0
            top1_share = top1_p / max(80.0, team_exp_pts)
            return {
                "p30_eb": p30_eb,
                "p30_adj": p30_adj,
                "p30_unadj": p30_unadj,
                "p25_cond": p25_cond,
                "p25_eb": p25_eb,
                "pdd_eb": pdd_eb,
                "p5_nb": p5_nb,
                "p5_eb": p5_eb,
                "top1_pts": top1_p,
                "top2_pts": top2_p,
                "top1_share": top1_share,
                "pts_sorted": pts_sorted,
                "lam3_list": lam3_list,
                "fg3a_list": fg3a_list,
                "n20": n20,
                "near_dd_sum": near_dd_sum,
            }

        hv2 = _team_v2_probs(
            vh_cands,
            h_opp_pts_mult,
            h_opp_3pm_mult,
            h_opp_dd_mult,
            h_usg_boost,
            h_loss_scale,
            exp_h_pts_uncond,
        )
        av2 = _team_v2_probs(
            va_cands,
            a_opp_pts_mult,
            a_opp_3pm_mult,
            a_opp_dd_mult,
            a_usg_boost,
            a_loss_scale,
            exp_a_pts_uncond,
        )

        # 30+ pts V2 features
        v2_p30_eb_all = hv2["p30_eb"] + av2["p30_eb"]  # type: ignore[operator]
        out_cols["v2_eb_pb_any_30_pts"][idx] = _prob_any(v2_p30_eb_all)
        out_cols["v2_top1_pts_share_max"][idx] = max(
            float(hv2["top1_share"]), float(av2["top1_share"])
        )
        out_cols["v2_top1_pts_share_sum"][idx] = float(hv2["top1_share"]) + float(av2["top1_share"])
        out_cols["v2_n_20ppg_avail"][idx] = float(hv2["n20"]) + float(av2["n20"])
        out_cols["v2_opp_max_pts_allowed_sum"][idx] = h_ctx[2] + a_ctx[2]

        # Losing team 25+ pts V2 features
        eb_h25_loss = _prob_any(hv2["p25_eb"])  # type: ignore[arg-type]
        eb_a25_loss = _prob_any(av2["p25_eb"])  # type: ignore[arg-type]
        eb_l25 = p_home * eb_a25_loss + (1.0 - p_home) * eb_h25_loss
        exp_lose_25 = p_home * a_ctx[11] + (1.0 - p_home) * h_ctx[11]
        exp_win_opp_25 = p_home * h_ctx[12] + (1.0 - p_home) * a_ctx[12]

        out_cols["v2_eb_pb_losing_25"][idx] = eb_l25
        out_cols["v2_eb_pb_losing_25_logit"][idx] = _logit(eb_l25)
        out_cols["v2_exp_loser_has_25_in_loss"][idx] = exp_lose_25
        out_cols["v2_exp_winner_opp_has_25_in_win"][idx] = exp_win_opp_25
        out_cols["v2_exp_loser_has_25_combo"][idx] = 0.5 * (exp_lose_25 + exp_win_opp_25)

        # 2+ Double-Doubles V2 features
        v2_pdd_all = hv2["pdd_eb"] + av2["pdd_eb"]  # type: ignore[operator]
        pdd_sorted = sorted(v2_pdd_all, reverse=True)
        out_cols["v2_eb_pb_2plus_dd"][idx] = _poisson_binomial_at_least_two(v2_pdd_all)
        out_cols["v2_eb_sum_p_dd"][idx] = sum(v2_pdd_all)
        out_cols["v2_top1_p_dd"][idx] = pdd_sorted[0] if len(pdd_sorted) > 0 else 0.05
        out_cols["v2_top2_p_dd"][idx] = pdd_sorted[1] if len(pdd_sorted) > 1 else 0.05
        out_cols["v2_top3_p_dd"][idx] = pdd_sorted[2] if len(pdd_sorted) > 2 else 0.05

        # 5+ 3PM V2 features
        v2_p5_eb_all = hv2["p5_eb"] + av2["p5_eb"]  # type: ignore[operator]
        eb_any_5 = _prob_any(v2_p5_eb_all)
        all_3pa = sorted(hv2["fg3a_list"] + av2["fg3a_list"], reverse=True)  # type: ignore[operator]
        out_cols["v2_eb_pb_any_5_3pm"][idx] = eb_any_5
        out_cols["v2_eb_pb_any_5_3pm_logit"][idx] = _logit(eb_any_5)
        out_cols["v2_opp_3pm_allowed_sum"][idx] = h_ctx[8] + a_ctx[8]
        out_cols["v2_opp_has_5_3pm_allowed_sum"][idx] = h_ctx[9] + a_ctx[9]
        out_cols["v2_top1_3pa_max"][idx] = all_3pa[0] if all_3pa else 4.0

        # Bench scoring V2 features (starter promotion + bench-role scoring)
        out_cols["v2_promo_home_bench_pts"][idx] = vh_sum["promo_bench_pts"]
        out_cols["v2_promo_away_bench_pts"][idx] = va_sum["promo_bench_pts"]
        out_cols["v2_promo_bench_diff"][idx] = (
            vh_sum["promo_bench_pts"] - va_sum["promo_bench_pts"]
        )
        out_cols["v2_promo_bench_min_diff"][idx] = (
            vh_sum["promo_bench_min"] - va_sum["promo_bench_min"]
        )
        out_cols["v2_diff_bench_top1_pts"][idx] = (
            vh_sum["bench_top1_pts"] - va_sum["bench_top1_pts"]
        )
        out_cols["v2_bench_top2_pts_diff"][idx] = (
            vh_sum["bench_top2_pts"] - va_sum["bench_top2_pts"]
        )
        out_cols["v2_diff_bench_depth_cnt"][idx] = (
            vh_sum["bench_depth_cnt"] - va_sum["bench_depth_cnt"]
        )
        out_cols["v2_diff_opp_bench_allowed"][idx] = a_ctx[10] - h_ctx[10]
        out_cols["v2_implied_bench_pts_diff"][idx] = (
            vh_sum["implied_bench_pts"] - va_sum["implied_bench_pts"]
        )

        # Lineup Turnovers & Steals V2 features
        out_cols["v2_proj_home_stl"][idx] = vh_sum["proj_stl"]
        out_cols["v2_proj_away_stl"][idx] = va_sum["proj_stl"]
        out_cols["v2_proj_stl_diff"][idx] = vh_sum["proj_stl"] - va_sum["proj_stl"]
        out_cols["v2_proj_tov_diff"][idx] = vh_sum["proj_tov"] - va_sum["proj_tov"]
        out_cols["v2_proj_stl_fast_diff"][idx] = (
            vh_sum["proj_stl_fast"] - va_sum["proj_stl_fast"]
        )

        # Lineup Personal Fouls / Foul-Drawing V2 features
        out_cols["v2_proj_home_fta"][idx] = vh_sum["proj_fta"]
        out_cols["v2_proj_away_fta"][idx] = va_sum["proj_fta"]
        out_cols["v2_proj_fta_diff"][idx] = vh_sum["proj_fta"] - va_sum["proj_fta"]
        out_cols["v2_proj_home_2pa"][idx] = vh_sum["proj_2pa"]
        out_cols["v2_proj_away_2pa"][idx] = va_sum["proj_2pa"]
        out_cols["v2_proj_2pa_diff"][idx] = vh_sum["proj_2pa"] - va_sum["proj_2pa"]
        out_cols["v2_proj_fta_rate_diff"][idx] = (
            vh_sum["proj_fta_rate"] - va_sum["proj_fta_rate"]
        )
        out_cols["v2_proj_oreb_diff"][idx] = vh_sum["proj_oreb"] - va_sum["proj_oreb"]

        # Update player & team state ONLY AFTER recording pre-game features
        team_game_stats: dict[int, tuple[float, ...]] = {}
        for tid in (hid, aid):
            players = game_team_players.get((gid, tid))
            if not players:
                continue
            roster_ids: list[int] = []
            starter_ids: set[int] = set()
            t_pts = 0.0
            t_max_pts = 0.0
            t_has_30 = 0.0
            t_has_25 = 0.0
            t_dd_cnt = 0.0
            t_reb = 0.0
            t_ast = 0.0
            t_3pm = 0.0
            t_has_5 = 0.0
            t_bench_pts = 0.0

            for p_tuple in players:
                (
                    pid,
                    is_dd,
                    is_30,
                    is_25,
                    is_5,
                    pts,
                    fg3a,
                    mins,
                    reb,
                    ast,
                    fg3m,
                    st_flag,
                    tov,
                    stl,
                    pf,
                    fta,
                    usg_num,
                    near_dd,
                    fga,
                    fg2a,
                    oreb,
                    blk,
                ) = p_tuple
                roster_ids.append(pid)
                if st_flag >= 0.5:
                    starter_ids.add(pid)
                else:
                    t_bench_pts += pts
                t_pts += pts
                if pts > t_max_pts:
                    t_max_pts = pts
                if is_30 > 0.5:
                    t_has_30 = 1.0
                if is_25 > 0.5:
                    t_has_25 = 1.0
                t_dd_cnt += is_dd
                t_reb += reb
                t_ast += ast
                t_3pm += fg3m
                if is_5 > 0.5:
                    t_has_5 = 1.0

                dq = player_hist.get(pid)
                if dq is None:
                    dq = deque(maxlen=15)
                    player_hist[pid] = dq
                dq.append(p_tuple[1:8])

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

                # Update V2 rich_state strictly post-game
                rold = rich_state.get(pid)
                if rold is None:
                    rich_state[pid] = [
                        1.0,
                        pts,
                        mins,
                        st_flag,
                        1.0 if st_flag >= 0.5 else 0.0,
                        pts if st_flag >= 0.5 else 14.0,
                        0.0 if st_flag >= 0.5 else 1.0,
                        pts if st_flag < 0.5 else pts * 0.68,
                        mins if st_flag < 0.5 else mins * 0.68,
                        is_dd,
                        is_30,
                        is_25,
                        is_5,
                        fg3m,
                        max(0.5, fg3m * 1.25),
                        tov,
                        stl,
                        pf,
                        fta,
                        usg_num,
                        near_dd,
                        fga,
                        fg2a,
                        oreb,
                        blk,
                        stl,
                    ]
                else:
                    (
                        rng,
                        pf_f,
                        mf_f,
                        sf_f,
                        ns,
                        pst,
                        nb,
                        pb_m,
                        mb_m,
                        edd,
                        e30,
                        e25,
                        e5,
                        f3m,
                        f3v,
                        tm,
                        sm,
                        pfm,
                        ftm,
                        um,
                        ndm,
                        fgam,
                        fg2am,
                        orebm,
                        blkm,
                        sf_stl,
                    ) = rold
                    rng1 = rng + 1.0
                    af = max(0.22, 1.0 / rng1)
                    amf = max(0.28, 1.0 / rng1)
                    asf = max(0.35, 1.0 / rng1)
                    ae = max(0.06, 1.0 / rng1)
                    a8 = max(0.08, 1.0 / rng1)
                    if st_flag >= 0.5:
                        ns1 = ns + 1.0
                        ast_r = max(0.12, 1.0 / ns1)
                        pst1 = (1.0 - ast_r) * pst + ast_r * pts
                        nb1, pb1, mb1 = nb, pb_m, mb_m
                    else:
                        nb1 = nb + 1.0
                        ab_r = max(0.12, 1.0 / nb1)
                        pb1 = (1.0 - ab_r) * pb_m + ab_r * pts
                        mb1 = (1.0 - ab_r) * mb_m + ab_r * mins
                        ns1, pst1 = ns, pst
                    rich_state[pid] = [
                        rng1,
                        (1.0 - af) * pf_f + af * pts,
                        (1.0 - amf) * mf_f + amf * mins,
                        (1.0 - asf) * sf_f + asf * st_flag,
                        ns1,
                        pst1,
                        nb1,
                        pb1,
                        mb1,
                        (1.0 - ae) * edd + ae * is_dd,
                        (1.0 - ae) * e30 + ae * is_30,
                        (1.0 - ae) * e25 + ae * is_25,
                        (1.0 - ae) * e5 + ae * is_5,
                        (1.0 - a8) * f3m + a8 * fg3m,
                        (1.0 - a8) * f3v + a8 * (fg3m - f3m) ** 2,
                        (1.0 - a8) * tm + a8 * tov,
                        (1.0 - a8) * sm + a8 * stl,
                        (1.0 - a8) * pfm + a8 * pf,
                        (1.0 - a8) * ftm + a8 * fta,
                        (1.0 - a8) * um + a8 * usg_num,
                        (1.0 - a8) * ndm + a8 * near_dd,
                        (1.0 - a8) * fgam + a8 * fga,
                        (1.0 - a8) * fg2am + a8 * fg2a,
                        (1.0 - a8) * orebm + a8 * oreb,
                        (1.0 - a8) * blkm + a8 * blk,
                        (1.0 - af) * sf_stl + af * stl,
                    ]

            team_last_starters[tid] = starter_ids
            team_game_stats[tid] = (
                t_pts,
                t_max_pts,
                t_has_30,
                t_has_25,
                t_dd_cnt,
                t_reb,
                t_ast,
                t_3pm,
                t_has_5,
                t_bench_pts,
            )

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

            if cur_season is not None:
                if team_last_season.get(tid) != cur_season:
                    team_season_rosters_5[tid] = deque(maxlen=5)
                    team_season_games_5[tid] = deque(maxlen=5)
                    team_last_season[tid] = cur_season
                team_season_rosters_5[tid].append(roster_ids)
                team_season_games_5[tid].append(gid)

        # Update team_ctx strictly post-game when both teams have player_box stats
        if hid in team_game_stats and aid in team_game_stats:
            hs = team_game_stats[hid]
            as_ = team_game_stats[aid]
            for tid, own, opp in ((hid, hs, as_), (aid, as_, hs)):
                lost = own[0] < opp[0]
                won = own[0] > opp[0]
                told = team_ctx.get(tid)
                if told is None:
                    team_ctx[tid] = [
                        1.0,
                        own[0],
                        opp[0],
                        opp[1],
                        opp[2],
                        opp[3],
                        opp[4],
                        opp[5],
                        opp[6],
                        opp[7],
                        opp[8],
                        opp[9],
                        1.0 if lost else 0.0,
                        own[3] if lost else 0.62,
                        1.0 if won else 0.0,
                        opp[3] if won else 0.62,
                    ]
                else:
                    nt1 = told[0] + 1.0
                    at = max(0.075, 1.0 / nt1)
                    if lost:
                        nl1 = told[12] + 1.0
                        al = max(0.08, 1.0 / nl1)
                        h25l = (1.0 - al) * told[13] + al * own[3]
                    else:
                        nl1 = told[12]
                        h25l = told[13]
                    if won:
                        nw1 = told[14] + 1.0
                        aw = max(0.08, 1.0 / nw1)
                        oh25w = (1.0 - aw) * told[15] + aw * opp[3]
                    else:
                        nw1 = told[14]
                        oh25w = told[15]
                    team_ctx[tid] = [
                        nt1,
                        (1.0 - at) * told[1] + at * own[0],
                        (1.0 - at) * told[2] + at * opp[0],
                        (1.0 - at) * told[3] + at * opp[1],
                        (1.0 - at) * told[4] + at * opp[2],
                        (1.0 - at) * told[5] + at * opp[3],
                        (1.0 - at) * told[6] + at * opp[4],
                        (1.0 - at) * told[7] + at * opp[5],
                        (1.0 - at) * told[8] + at * opp[6],
                        (1.0 - at) * told[9] + at * opp[7],
                        (1.0 - at) * told[10] + at * opp[8],
                        (1.0 - at) * told[11] + at * opp[9],
                        nl1,
                        h25l,
                        nw1,
                        oh25w,
                    ]

    return pd.DataFrame({"game_id": ordered_games["game_id"].values, **out_cols})
