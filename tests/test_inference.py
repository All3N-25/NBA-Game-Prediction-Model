"""Tests for upcoming-game causal feature inference and alias resolution."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import numpy as np
import pandas as pd
import pytest

from nba_forecast.data.espn_live import EspnLiveContextProvider
from nba_forecast.inference import (
    UpcomingMatch,
    build_upcoming_features,
    filter_matches_within_hours,
)
from nba_forecast.labels import build_games_and_labels


def _make_hist_and_sched() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    sched_rows = []
    tb_rows = []
    pb_rows = []
    pbp_rows = []
    dates = ["2026-12-01", "2026-12-05"]
    for i, d in enumerate(dates):
        gid = 4000 + i
        sched_rows.append(
            {
                "game_id": gid,
                "season": 2027,
                "season_type": 2,
                "status_type_completed": True,
                "type_abbreviation": "STD",
                "game_date": d,
                "game_date_time": f"{d}T00:00:00Z",
                "home_id": 24,
                "away_id": 12,
                "home_display_name": "San Antonio Spurs",
                "away_display_name": "LA Clippers",
                "home_abbreviation": "SA",
                "away_abbreviation": "LAC",
                "home_score": 112,
                "away_score": 108,
                "neutral_site": False,
            }
        )
        for tid, ha, pts in [(24, "home", 112), (12, "away", 108)]:
            tb_rows.append(
                {
                    "game_id": gid,
                    "team_id": tid,
                    "team_home_away": ha,
                    "team_score": pts,
                    "total_turnovers": 12,
                    "fouls": 18,
                    "three_point_field_goals_made": 11,
                    "three_point_field_goals_attempted": 32,
                    "field_goals_attempted": 86,
                    "free_throws_attempted": 22,
                    "offensive_rebounds": 9,
                }
            )
            pb_rows.append(
                {
                    "game_id": gid,
                    "team_id": tid,
                    "athlete_id": tid * 100 + 1,
                    "starter": True,
                    "did_not_play": False,
                    "minutes": 36.0,
                    "points": 34,
                    "rebounds": 6,
                    "assists": 7,
                    "steals": 1,
                    "blocks": 1,
                    "three_point_field_goals_made": 4,
                    "three_point_field_goals_attempted": 8,
                }
            )
            pb_rows.append(
                {
                    "game_id": gid,
                    "team_id": tid,
                    "athlete_id": tid * 100 + 2,
                    "starter": False,
                    "did_not_play": False,
                    "minutes": 20.0,
                    "points": 12,
                    "rebounds": 4,
                    "assists": 2,
                    "steals": 0,
                    "blocks": 0,
                    "three_point_field_goals_made": 1,
                    "three_point_field_goals_attempted": 3,
                }
            )
        pbp_rows.extend(
            [
                {
                    "game_id": gid,
                    "period_number": 1,
                    "sequence_number": 1,
                    "home_score": 28,
                    "away_score": 26,
                },
                {
                    "game_id": gid,
                    "period_number": 3,
                    "sequence_number": 2,
                    "home_score": 84,
                    "away_score": 82,
                },
                {
                    "game_id": gid,
                    "period_number": 4,
                    "sequence_number": 3,
                    "home_score": 112,
                    "away_score": 108,
                },
            ]
        )

    # Upcoming uncompleted schedule row using ESPN's "LA Clippers" name
    sched_rows.append(
        {
            "game_id": 401910105,
            "season": 2027,
            "season_type": 2,
            "status_type_completed": False,
            "type_abbreviation": "STD",
            "game_date": "2026-12-14",
            "game_date_time": "2026-12-15T01:00:00Z",
            "home_id": 24,
            "away_id": 12,
            "home_display_name": "San Antonio Spurs",
            "away_display_name": "LA Clippers",
            "home_abbreviation": "SA",
            "away_abbreviation": "LAC",
            "home_score": 0,
            "away_score": 0,
            "neutral_site": False,
        }
    )
    sched_df = pd.DataFrame(sched_rows)
    tb_df = pd.DataFrame(tb_rows)
    pb_df = pd.DataFrame(pb_rows)
    pbp_df = pd.DataFrame(pbp_rows)
    hist_games = build_games_and_labels(sched_df, tb_df, pb_df, pbp_df)
    spread_df = pd.DataFrame(
        [{"game_id": 4000, "home_team_spread": 2.5}, {"game_id": 4001, "home_team_spread": 3.0}]
    )
    return hist_games, tb_df, pb_df, spread_df, sched_df


def test_upcoming_features_resolve_clippers_alias_and_apply_espn_injuries() -> None:
    hist_games, tb_df, pb_df, spread_df, sched_df = _make_hist_and_sched()
    upcoming = [
        UpcomingMatch(
            match_id="sp-match-1",
            name="San Antonio Spurs vs Los Angeles Clippers",
            home_team="San Antonio Spurs",
            away_team="Los Angeles Clippers",
            closing_time=datetime(2026, 12, 14, 19, 0, tzinfo=UTC),
        )
    ]

    no_inj = build_upcoming_features(upcoming, hist_games, tb_df, pb_df, spread_df, sched_df)
    assert len(no_inj) == 1
    assert int(no_inj.iloc[0]["game_id"]) == 401910105
    assert str(no_inj.iloc[0]["match_id"]) == "sp-match-1"

    # Mock ESPN summary marking Spurs' 34-ppg star (2401) as Out (spread=-4.5 -> +4.5 home fav)
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "pickcenter": [{"spread": -4.5, "overUnder": 225.5}],
                "gameInfo": {
                    "officials": [
                        {"displayName": "Scott Foster"},
                        {"displayName": "Tony Brothers"},
                    ]
                },
                "injuries": [{"injuries": [{"status": "Out", "athlete": {"id": "2401"}}]}],
            },
        )

    with EspnLiveContextProvider(transport=httpx.MockTransport(handler)) as espn:
        with_inj = build_upcoming_features(
            upcoming,
            hist_games,
            tb_df,
            pb_df,
            spread_df,
            sched_df,
            espn_provider=espn,
        )

    assert float(with_inj.iloc[0]["market_home_spread"]) == 4.5
    assert float(with_inj.iloc[0]["market_total"]) == 225.5
    assert float(with_inj.iloc[0]["market_total_available"]) == 1.0
    assert float(with_inj.iloc[0]["ref_crew_known"]) == 1.0
    assert not np.isclose(
        float(with_inj.iloc[0]["pb_prob_any_30_pts"]),
        float(no_inj.iloc[0]["pb_prob_any_30_pts"]),
    )


def test_filter_matches_within_hours() -> None:
    now = datetime(2026, 12, 13, 8, 0, tzinfo=UTC)
    m_soon = UpcomingMatch(
        match_id="m1",
        name="A vs B",
        home_team="A",
        away_team="B",
        closing_time=datetime(2026, 12, 14, 1, 0, tzinfo=UTC),
    )
    m_later = UpcomingMatch(
        match_id="m2",
        name="C vs D",
        home_team="C",
        away_team="D",
        closing_time=datetime(2026, 12, 14, 20, 0, tzinfo=UTC),
    )
    matches = [m_soon, m_later]

    assert filter_matches_within_hours(matches, None, now=now) == matches
    assert filter_matches_within_hours(matches, 24.0, now=now) == [m_soon]
    assert filter_matches_within_hours(matches, 48.0, now=now) == matches
    with pytest.raises(ValueError, match="within_hours"):
        filter_matches_within_hours(matches, 0.0, now=now)
