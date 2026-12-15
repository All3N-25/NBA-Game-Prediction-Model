"""Tests for upcoming-game causal feature inference and alias resolution."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import numpy as np
import pandas as pd
import pytest

from nba_forecast.cli import split_train_cal_by_date
from nba_forecast.data.espn_live import EspnLiveContextProvider
from nba_forecast.inference import (
    UpcomingMatch,
    build_upcoming_features,
    filter_matches_within_hours,
    resolve_upcoming_espn_game_id,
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


def test_resolve_upcoming_espn_game_id_orientation_and_rematch_no_collision() -> None:
    hist_games, tb_df, pb_df, spread_df, sched_df = _make_hist_and_sched()
    # Add a home/away-swapped rematch 1 day later (LAC home vs SA away on 2026-12-15)
    rematch_row = pd.DataFrame(
        [
            {
                "game_id": 401910106,
                "season": 2027,
                "season_type": 2,
                "status_type_completed": False,
                "type_abbreviation": "STD",
                "game_date": "2026-12-15",
                "game_date_time": "2026-12-16T03:00:00Z",
                "home_id": 12,
                "away_id": 24,
                "home_display_name": "LA Clippers",
                "away_display_name": "San Antonio Spurs",
                "home_abbreviation": "LAC",
                "away_abbreviation": "SA",
                "home_score": 0,
                "away_score": 0,
                "neutral_site": False,
            }
        ]
    )
    sched_ext = pd.concat([sched_df, rematch_row], ignore_index=True)

    # Exact orientation: (SA=24 home, LAC=12 away) must match 401910105, never 401910106
    gid_1 = resolve_upcoming_espn_game_id(
        24, 12, datetime(2026, 12, 15, 1, 0, tzinfo=UTC), sched_ext
    )
    gid_2 = resolve_upcoming_espn_game_id(
        12, 24, datetime(2026, 12, 16, 3, 0, tzinfo=UTC), sched_ext
    )
    assert gid_1 == 401910105
    assert gid_2 == 401910106

    # Swapped orientation on 2026-12-14 only must NOT match reversed home/away game
    gid_wrong_side = resolve_upcoming_espn_game_id(
        12, 24, datetime(2026, 12, 15, 1, 0, tzinfo=UTC), sched_df
    )
    assert gid_wrong_side is None

    # Both rematches in one call preserve distinct game_ids and match_ids without overwrite
    both = [
        UpcomingMatch(
            match_id="sp-g1",
            name="San Antonio Spurs vs Los Angeles Clippers",
            home_team="San Antonio Spurs",
            away_team="Los Angeles Clippers",
            closing_time=datetime(2026, 12, 15, 1, 0, tzinfo=UTC),
        ),
        UpcomingMatch(
            match_id="sp-g2",
            name="Los Angeles Clippers vs San Antonio Spurs",
            home_team="Los Angeles Clippers",
            away_team="San Antonio Spurs",
            closing_time=datetime(2026, 12, 16, 3, 0, tzinfo=UTC),
        ),
    ]
    feats = build_upcoming_features(both, hist_games, tb_df, pb_df, spread_df, sched_ext)
    assert list(feats["match_id"]) == ["sp-g1", "sp-g2"]
    assert list(feats["game_id"].astype(int)) == [401910105, 401910106]

    # Duplicate explicit espn_game_id collision must fall back to synthetic id without overwriting
    dup_explicit = [
        UpcomingMatch(
            match_id="sp-dup-1",
            name="San Antonio Spurs vs Los Angeles Clippers",
            home_team="San Antonio Spurs",
            away_team="Los Angeles Clippers",
            closing_time=datetime(2026, 12, 15, 1, 0, tzinfo=UTC),
            espn_game_id=401910105,
        ),
        UpcomingMatch(
            match_id="sp-dup-2",
            name="San Antonio Spurs vs Los Angeles Clippers",
            home_team="San Antonio Spurs",
            away_team="Los Angeles Clippers",
            closing_time=datetime(2026, 12, 16, 1, 0, tzinfo=UTC),
            espn_game_id=401910105,
        ),
    ]
    dup_feats = build_upcoming_features(
        dup_explicit, hist_games, tb_df, pb_df, spread_df, sched_ext
    )
    assert list(dup_feats["match_id"]) == ["sp-dup-1", "sp-dup-2"]
    assert len(set(dup_feats["game_id"].astype(int))) == 2
    assert int(dup_feats.iloc[0]["game_id"]) == 401910105
    assert int(dup_feats.iloc[1]["game_id"]) < 0


def test_multiday_upcoming_stubs_do_not_contaminate_each_other() -> None:
    hist_games, tb_df, pb_df, spread_df, sched_df = _make_hist_and_sched()
    day2_row = pd.DataFrame(
        [
            {
                "game_id": 401910199,
                "season": 2027,
                "season_type": 2,
                "status_type_completed": False,
                "type_abbreviation": "STD",
                "game_date": "2026-12-16",
                "game_date_time": "2026-12-17T01:00:00Z",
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
        ]
    )
    sched_ext = pd.concat([sched_df, day2_row], ignore_index=True)

    m_day1 = UpcomingMatch(
        match_id="sp-day1",
        name="San Antonio Spurs vs Los Angeles Clippers",
        home_team="San Antonio Spurs",
        away_team="Los Angeles Clippers",
        closing_time=datetime(2026, 12, 15, 1, 0, tzinfo=UTC),
    )
    m_day2 = UpcomingMatch(
        match_id="sp-day2",
        name="San Antonio Spurs vs Los Angeles Clippers",
        home_team="San Antonio Spurs",
        away_team="Los Angeles Clippers",
        closing_time=datetime(2026, 12, 17, 1, 0, tzinfo=UTC),
    )

    batched = build_upcoming_features(
        [m_day1, m_day2], hist_games, tb_df, pb_df, spread_df, sched_ext
    )
    solo_day2 = build_upcoming_features([m_day2], hist_games, tb_df, pb_df, spread_df, sched_ext)

    assert len(batched) == 2
    assert list(batched["match_id"]) == ["sp-day1", "sp-day2"]
    row_batched = batched.iloc[1]
    row_solo = solo_day2.iloc[0]

    # Every feature for Day 2 must match isolated computation bit-for-bit (zero stub leakage)
    for col in solo_day2.columns:
        v1 = row_batched[col]
        v2 = row_solo[col]
        if isinstance(v1, (float, np.floating)):
            if pd.isna(v1) and pd.isna(v2):
                continue
            assert np.isclose(v1, v2, rtol=0.0, atol=1e-12), f"Mismatch in {col}: {v1} vs {v2}"
        else:
            assert v1 == v2, f"Mismatch in {col}: {v1} vs {v2}"

    # Verify dummy-zero day1 stub did not pull rolling Q1/pts/bench down toward 0
    assert float(row_batched["home_pts_for_r15"]) == pytest.approx(112.0)
    assert float(row_batched["home_q1_for_r15"]) == pytest.approx(28.0)
    assert float(row_batched["home_bench_for_r15"]) == pytest.approx(12.0)
    assert float(row_batched["home_season_game_num"]) == pytest.approx(2.0)


def test_evening_utc_tipoff_uses_us_eastern_game_date_for_b2b_and_matching() -> None:
    hist_games, tb_df, pb_df, spread_df, sched_df = _make_hist_and_sched()
    # Shift last completed game to 2026-12-13 (tipoff 2026-12-14T00:00:00Z = 7pm ET Dec 13)
    hist_b2b = hist_games.copy()
    hist_b2b.loc[hist_b2b["game_id"] == 4001, "game_date"] = pd.Timestamp("2026-12-13")
    hist_b2b.loc[hist_b2b["game_id"] == 4001, "game_date_time"] = pd.Timestamp(
        "2026-12-14T00:00:00Z"
    )

    # Also add a competing Dec 15 game with same teams to verify Eastern date matching
    dec15_row = pd.DataFrame(
        [
            {
                "game_id": 401910200,
                "season": 2027,
                "season_type": 2,
                "status_type_completed": False,
                "type_abbreviation": "STD",
                "game_date": "2026-12-15",
                "game_date_time": "2026-12-16T01:00:00Z",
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
        ]
    )
    sched_ext = pd.concat([sched_df, dec15_row], ignore_index=True)

    # Tipoff 2026-12-15T01:00:00Z = 2026-12-14 20:00 EST -> B2B after 2026-12-13!
    m_evening = UpcomingMatch(
        match_id="sp-b2b",
        name="San Antonio Spurs vs Los Angeles Clippers",
        home_team="San Antonio Spurs",
        away_team="Los Angeles Clippers",
        closing_time=datetime(2026, 12, 15, 1, 0, tzinfo=UTC),
    )
    feats = build_upcoming_features([m_evening], hist_b2b, tb_df, pb_df, spread_df, sched_ext)
    assert int(feats.iloc[0]["game_id"]) == 401910105  # matched Dec 14 ET, not Dec 15 UTC!
    assert float(feats.iloc[0]["home_rest_days"]) == pytest.approx(1.0)
    assert float(feats.iloc[0]["away_rest_days"]) == pytest.approx(1.0)
    assert float(feats.iloc[0]["home_is_b2b"]) == pytest.approx(1.0)
    assert float(feats.iloc[0]["away_is_b2b"]) == pytest.approx(1.0)


def test_cli_split_train_cal_by_date_never_straddles_same_day() -> None:
    dates = pd.date_range("2026-10-20", periods=60, freq="D").repeat(10)
    prior_df = pd.DataFrame(
        {
            "game_id": np.arange(1, len(dates) + 1),
            "game_date": dates,
            "game_date_time": dates,
        }
    )
    train_df, cal_df = split_train_cal_by_date(prior_df, cal_window_games=105)
    assert len(train_df) + len(cal_df) == len(prior_df)
    assert pd.to_datetime(train_df["game_date"]).max() < pd.to_datetime(cal_df["game_date"]).min()
    # 105 falls mid-day -> full boundary day moves to cal_df (110 games in cal, 490 in train)
    assert len(cal_df) == 110
    assert len(train_df) == 490
