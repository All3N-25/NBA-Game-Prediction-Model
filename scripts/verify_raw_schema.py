"""Verify raw sportsdataverse Parquet schemas and Schedule A invariants."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

COMPLETED_SEASONS = (2022, 2023, 2024, 2025, 2026)
ACTIVE_SEASON = 2027
ALL_SEASONS = (*COMPLETED_SEASONS, ACTIVE_SEASON)


def verify_all(raw_dir: Path = Path("data/raw")) -> int:
    """Verify all downloaded seasons and fail with non-zero exit if any invariant breaks."""
    for season in ALL_SEASONS:
        sched = pd.read_parquet(raw_dir / "schedule" / f"{season}.parquet")
        tb = pd.read_parquet(raw_dir / "team_box" / f"{season}.parquet")
        pb = pd.read_parquet(raw_dir / "player_box" / f"{season}.parquet")
        pbp = pd.read_parquet(
            raw_dir / "pbp" / f"{season}.parquet",
            columns=[
                "game_id",
                "season_type",
                "period_number",
                "sequence_number",
                "home_score",
                "away_score",
                "home_team_spread",
                "game_spread_available",
            ],
        )

        reg_sched = sched[
            (sched["season_type"] == 2)
            & (sched["status_type_completed"] == True)  # noqa: E712
            & (sched["type_abbreviation"] == "STD")
        ].drop_duplicates(subset=["game_id"])
        n_games = len(reg_sched)
        if season in COMPLETED_SEASONS and n_games != 1230:
            print(f"FAIL {season}: expected 1230 STD games, got {n_games}")
            return 1
        if season == ACTIVE_SEASON and n_games < 1:
            print(f"FAIL {season}: expected >=1 STD games, got {n_games}")
            return 1

        valid_ids = set(reg_sched["game_id"])
        tb_std = tb[tb["game_id"].isin(valid_ids)].drop_duplicates(subset=["game_id", "team_id"])
        pb_std = pb[pb["game_id"].isin(valid_ids)]

        # 1. Turnovers invariant: total_turnovers == turnovers + team_turnovers (>=99.9%)
        # and total_turnovers.fillna(turnovers) has zero NaNs
        tov_filled = tb_std["total_turnovers"].fillna(tb_std["turnovers"])
        if tov_filled.isna().any():
            print(f"FAIL {season}: NaNs remain in total_turnovers.fillna(turnovers)")
            return 1
        tov_match_rate = float(
            (tb_std["total_turnovers"] == (tb_std["turnovers"] + tb_std["team_turnovers"])).mean()
        )
        if tov_match_rate < 0.999:
            print(f"FAIL {season}: total_turnovers match rate {tov_match_rate:.4f} < 0.999")
            return 1

        # 2. Personal fouls invariant: team_box.fouls matches sum(player_box.fouls) >= 99.5%
        p_fouls = pb_std.groupby(["game_id", "team_id"], as_index=False)["fouls"].sum().rename(
            columns={"fouls": "p_fouls"}
        )
        m_fouls = tb_std.merge(p_fouls, on=["game_id", "team_id"], how="inner")
        foul_match_rate = float((m_fouls["fouls"] == m_fouls["p_fouls"]).mean())
        if foul_match_rate < 0.995:
            print(f"FAIL {season}: team_box.fouls match rate {foul_match_rate:.4f} < 0.995")
            return 1
        tech_rows = m_fouls[m_fouls["technical_fouls"] > 0]
        if len(tech_rows) > 0:
            tech_match_rate = float((tech_rows["fouls"] == tech_rows["p_fouls"]).mean())
            if tech_match_rate < 0.99:
                print(
                    f"FAIL {season}: technical_fouls > 0 rows diverged "
                    f"(match rate {tech_match_rate:.4f})"
                )
                return 1

        # 3. Bench + Starter points invariant
        if pb_std["starter"].isna().any():
            print(f"FAIL {season}: NaNs found in player_box.starter")
            return 1
        pb_pts = (
            pb_std.assign(
                starter_pts=pb_std["points"].where(pb_std["starter"] == True, 0),  # noqa: E712
                bench_pts=pb_std["points"].where(pb_std["starter"] == False, 0),  # noqa: E712
            )
            .groupby(["game_id", "team_id"], as_index=False)[["starter_pts", "bench_pts", "points"]]
            .sum()
        )
        m_pts = tb_std.merge(pb_pts, on=["game_id", "team_id"], how="inner")
        pts_match_rate = float((m_pts["team_score"] == m_pts["points"]).mean())
        if pts_match_rate < 0.995:
            print(
                f"FAIL {season}: starter + bench != team_score "
                f"match rate {pts_match_rate:.4f} < 0.995"
            )
            return 1

        # 4. Pre-game spread coverage & sign check
        pbp_games = pbp[pbp["game_id"].isin(valid_ids)].groupby("game_id", as_index=False).first()
        spread_cov = float(pbp_games["home_team_spread"].notna().mean())
        if spread_cov < 0.99:
            print(f"FAIL {season}: home_team_spread coverage {spread_cov:.4f} < 0.99")
            return 1
        m_spread = reg_sched.assign(
            home_win=(reg_sched["home_score"] > reg_sched["away_score"]).astype(float)
        ).merge(pbp_games[["game_id", "home_team_spread"]], on="game_id", how="inner")
        corr = float(m_spread["home_team_spread"].corr(m_spread["home_win"]))
        if corr <= 0.30:
            print(f"FAIL {season}: home_team_spread vs home_win corr {corr:.4f} <= 0.30")
            return 1

        print(
            f"OK {season}: games={n_games}, tov_match={tov_match_rate:.4f}, "
            f"foul_match={foul_match_rate:.4f}, starter_bench={pts_match_rate:.4f}, "
            f"spread_cov={spread_cov:.4f}, spread_corr={corr:.3f}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(verify_all())
