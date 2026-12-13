"""Tests for historical ESPN core odds (overUnder) and officials parsing."""

from __future__ import annotations

import pytest

from nba_forecast.data.espn_context import parse_core_odds_over_under, parse_core_officials


def test_parse_core_odds_rejects_live_and_betfair_and_prioritizes_us_books() -> None:
    payload = {
        "items": [
            {"provider": {"name": "Draft Kings - Live Odds"}, "overUnder": 248.5},
            {"provider": {"name": "BetfairSportsbook"}, "overUnder": 212.5},
            {"provider": {"name": "Caesars Sportsbook"}, "overUnder": 225.0},
            {"provider": {"name": "ESPN BET"}, "overUnder": 226.5},
            {"provider": {"name": "Draft Kings"}, "overUnder": 227.0},
        ]
    }
    ou, provider = parse_core_odds_over_under(payload)
    assert ou == pytest.approx(227.0)
    assert provider == "Draft Kings"

    # Without DraftKings, falls back to ESPN BET
    payload_no_dk = {"items": payload["items"][:-1]}
    ou2, provider2 = parse_core_odds_over_under(payload_no_dk)
    assert ou2 == pytest.approx(226.5)
    assert provider2 == "ESPN BET"


def test_parse_core_odds_filters_out_of_range_and_uses_median_for_other_books() -> None:
    payload = {
        "items": [
            {"provider": {"name": "OutOfRangeBook"}, "overUnder": 45.0},
            {"provider": {"name": "Unibet"}, "overUnder": 220.0},
            {"provider": {"name": "PointsBet"}, "overUnder": 222.0},
            {"provider": {"name": "SugarHouse"}, "overUnder": 224.0},
        ]
    }
    ou, provider = parse_core_odds_over_under(payload)
    assert ou == pytest.approx(222.0)
    assert provider == "median"

    single_payload = {"items": [{"provider": {"name": "Unibet"}, "overUnder": 221.5}]}
    ou_single, prov_single = parse_core_odds_over_under(single_payload)
    assert ou_single == pytest.approx(221.5)
    assert prov_single == "Unibet"

    assert parse_core_odds_over_under({}) == (None, None)


def test_parse_core_officials_normalizes_and_deduplicates() -> None:
    payload = {
        "items": [
            {"fullName": "  Scott   Foster "},
            {"displayName": "Tony Brothers"},
            {"fullName": "Scott Foster"},
            {},
        ]
    }
    assert parse_core_officials(payload) == ("Scott Foster", "Tony Brothers")
    assert parse_core_officials({}) == ()
