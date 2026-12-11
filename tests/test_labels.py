"""Unit tests for Schedule A 10-prop label edge cases."""

from __future__ import annotations

import pandas as pd

from nba_forecast.contracts import PropId
from nba_forecast.labels import build_games_and_labels


def _make_base_tables(
    *,
    home_score: int = 110,
    away_score: int = 105,
    home_to: int = 12,
    away_to: int = 12,
    home_fouls: int = 18,
    away_fouls: int = 18,
    players: list[dict] | None = None,
    pbp_rows: list[dict] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sched = pd.DataFrame(
        [
            {
                "game_id": 1001,
                "season": 2026,
                "season_type": 2,
                "status_type_completed": True,
                "type_abbreviation": "STD",
                "game_date": "2026-01-15",
                "game_date_time": "2026-01-16T00:00:00Z",
                "home_id": 1,
                "away_id": 2,
                "home_abbreviation": "BOS",
                "away_abbreviation": "NYK",
                "home_score": home_score,
                "away_score": away_score,
                "neutral_site": False,
            }
        ]
    )
    team_box = pd.DataFrame(
        [
            {
                "game_id": 1001,
                "team_id": 1,
                "team_home_away": "home",
                "team_score": home_score,
                "total_turnovers": home_to,
                "fouls": home_fouls,
            },
            {
                "game_id": 1001,
                "team_id": 2,
                "team_home_away": "away",
                "team_score": away_score,
                "total_turnovers": away_to,
                "fouls": away_fouls,
            },
        ]
    )
    if players is None:
        players = [
            {
                "game_id": 1001,
                "team_id": 1,
                "starter": True,
                "points": 20,
                "rebounds": 5,
                "assists": 4,
                "steals": 1,
                "blocks": 0,
                "three_point_field_goals_made": 2,
            },
            {
                "game_id": 1001,
                "team_id": 1,
                "starter": False,
                "points": 15,
                "rebounds": 3,
                "assists": 2,
                "steals": 0,
                "blocks": 0,
                "three_point_field_goals_made": 1,
            },
            {
                "game_id": 1001,
                "team_id": 2,
                "starter": True,
                "points": 22,
                "rebounds": 4,
                "assists": 3,
                "steals": 1,
                "blocks": 0,
                "three_point_field_goals_made": 3,
            },
            {
                "game_id": 1001,
                "team_id": 2,
                "starter": False,
                "points": 15,
                "rebounds": 2,
                "assists": 1,
                "steals": 0,
                "blocks": 0,
                "three_point_field_goals_made": 1,
            },
        ]
    player_box = pd.DataFrame(players)
    if pbp_rows is None:
        pbp_rows = [
            {
                "game_id": 1001,
                "period_number": 1,
                "sequence_number": 1,
                "home_score": 25,
                "away_score": 24,
            },
            {
                "game_id": 1001,
                "period_number": 3,
                "sequence_number": 2,
                "home_score": 80,
                "away_score": 78,
            },
            {
                "game_id": 1001,
                "period_number": 4,
                "sequence_number": 3,
                "home_score": 82,
                "away_score": 78,
            },
        ]
    pbp = pd.DataFrame(pbp_rows)
    return sched, team_box, player_box, pbp


def test_ties_count_as_no_for_bench_turnovers_and_fouls() -> None:
    sched, tb, pb, pbp = _make_base_tables(home_to=12, away_to=12, home_fouls=18, away_fouls=18)
    df = build_games_and_labels(sched, tb, pb, pbp)
    row = df.iloc[0]
    assert row[PropId.HOME_BENCH_OUTSCORES_AWAY.value] == 0
    assert row[PropId.HOME_MORE_TURNOVERS.value] == 0
    assert row[PropId.HOME_MORE_PERSONAL_FOULS.value] == 0


def test_q4_opening_lead_plus_q4_lead_change_counts_yes_and_ot_excluded() -> None:
    # Opening Q4: home leads 80-78; during Q4 away takes 83-82 lead -> Yes
    pbp_yes = [
        {
            "game_id": 1001,
            "period_number": 1,
            "sequence_number": 1,
            "home_score": 25,
            "away_score": 25,
        },
        {
            "game_id": 1001,
            "period_number": 3,
            "sequence_number": 2,
            "home_score": 80,
            "away_score": 78,
        },
        {
            "game_id": 1001,
            "period_number": 4,
            "sequence_number": 3,
            "home_score": 82,
            "away_score": 83,
        },
    ]
    sched, tb, pb, pbp = _make_base_tables(pbp_rows=pbp_yes)
    row = build_games_and_labels(sched, tb, pb, pbp).iloc[0]
    assert row[PropId.BOTH_LEAD_Q4.value] == 1
    assert row[PropId.BOTH_SCORE_25_Q1.value] == 1

    # Home leads entering Q4, ties 85-85 in Q4, and only loses in OT (period 5) -> No
    pbp_ot_only = [
        {
            "game_id": 1001,
            "period_number": 1,
            "sequence_number": 1,
            "home_score": 25,
            "away_score": 24,
        },
        {
            "game_id": 1001,
            "period_number": 3,
            "sequence_number": 2,
            "home_score": 80,
            "away_score": 75,
        },
        {
            "game_id": 1001,
            "period_number": 4,
            "sequence_number": 3,
            "home_score": 85,
            "away_score": 85,
        },
        {
            "game_id": 1001,
            "period_number": 5,
            "sequence_number": 4,
            "home_score": 90,
            "away_score": 94,
        },
    ]
    sched2, tb2, pb2, pbp2 = _make_base_tables(pbp_rows=pbp_ot_only)
    row2 = build_games_and_labels(sched2, tb2, pb2, pbp2).iloc[0]
    assert row2[PropId.BOTH_LEAD_Q4.value] == 0
    assert row2[PropId.BOTH_SCORE_25_Q1.value] == 0


def test_double_doubles_including_steals_blocks_and_losing_team_25() -> None:
    players = [
        # Player 1 (home, winner): 10 pts + 10 steals -> double-double
        {
            "game_id": 1001,
            "team_id": 1,
            "starter": True,
            "points": 10,
            "rebounds": 2,
            "assists": 3,
            "steals": 10,
            "blocks": 0,
            "three_point_field_goals_made": 5,
        },
        # Player 2 (away, loser): 12 rebounds + 10 blocks + 25 pts -> double-double + losing 25+
        {
            "game_id": 1001,
            "team_id": 2,
            "starter": True,
            "points": 25,
            "rebounds": 12,
            "assists": 1,
            "steals": 0,
            "blocks": 10,
            "three_point_field_goals_made": 0,
        },
        # Player 3 (home, bench): 30 pts -> 30+ pts and home bench outscores away (0)
        {
            "game_id": 1001,
            "team_id": 1,
            "starter": False,
            "points": 30,
            "rebounds": 1,
            "assists": 1,
            "steals": 0,
            "blocks": 0,
            "three_point_field_goals_made": 2,
        },
    ]
    sched, tb, pb, pbp = _make_base_tables(home_score=115, away_score=100, players=players)
    row = build_games_and_labels(sched, tb, pb, pbp).iloc[0]
    assert row[PropId.TWO_PLUS_DOUBLE_DOUBLES.value] == 1
    assert row[PropId.ANY_PLAYER_30_PLUS_PTS.value] == 1
    assert row[PropId.ANY_PLAYER_5_PLUS_3PM.value] == 1
    assert row[PropId.LOSING_TEAM_PLAYER_25_PLUS_PTS.value] == 1
    assert row[PropId.HOME_BENCH_OUTSCORES_AWAY.value] == 1
