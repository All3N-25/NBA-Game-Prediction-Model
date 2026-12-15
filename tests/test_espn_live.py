"""Tests for ESPN live context parsing and spread sign normalization."""

from __future__ import annotations

import httpx
import pytest

from nba_forecast.data.espn_live import EspnLiveContextProvider, normalize_espn_summary


def test_espn_live_context_parses_spread_sign_moneyline_officials_and_injuries() -> None:
    sample_payload = {
        "pickcenter": [
            {
                "provider": {"name": "ESPN BET"},
                "spread": 9.5,  # home is +9.5 underdog -> home_fav_spread = -9.5
                "overUnder": 220.5,
                "homeTeamOdds": {"moneyLine": 319},
                "awayTeamOdds": {"moneyLine": -405},
            }
        ],
        "gameInfo": {
            "officials": [
                {"displayName": "Tre Maddox"},
                {"displayName": "CJ Washington"},
                {"displayName": "Brett Nansel"},
            ]
        },
        "injuries": [
            {
                "injuries": [
                    {"status": "Out", "athlete": {"id": "12345"}},
                    {"status": "Questionable", "athlete": {"id": "67890"}},
                ]
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["event"] == "401937117"
        return httpx.Response(200, json=sample_payload)

    with EspnLiveContextProvider(transport=httpx.MockTransport(handler)) as provider:
        ctx = provider.get_game_context("401937117")
        assert ctx is not None
        assert ctx.odds is not None
        assert ctx.odds.spread_home == pytest.approx(-9.5)
        assert ctx.odds.total_points == pytest.approx(220.5)
        assert ctx.odds.home_moneyline_prob is not None
        assert 0.20 < ctx.odds.home_moneyline_prob < 0.26
        assert ctx.officials == ("Tre Maddox", "CJ Washington", "Brett Nansel")
        assert ctx.injured_out_athlete_ids == frozenset({12345})

        odds = provider.get_game_odds("401937117")
        assert odds is not None and odds.spread_home == pytest.approx(-9.5)


def test_espn_live_excludes_live_and_betfair_without_fallback() -> None:
    only_excluded = {
        "pickcenter": [
            {"provider": {"name": "Betfair Exchange"}, "spread": -3.5, "overUnder": 228.5},
            {"provider": {"name": "ESPN BET Live"}, "spread": -4.0, "overUnder": 230.0},
        ]
    }
    ctx_none = normalize_espn_summary("401937117", only_excluded)
    assert ctx_none.odds is None

    mixed = {
        "pickcenter": [
            {"provider": {"name": "Betfair Exchange"}, "spread": -1.5, "overUnder": 210.5},
            {"provider": {"name": "DraftKings"}, "spread": -6.5, "overUnder": 226.5},
        ]
    }
    ctx_valid = normalize_espn_summary("401937117", mixed)
    assert ctx_valid.odds is not None
    assert ctx_valid.odds.source == "DraftKings"
    assert ctx_valid.odds.spread_home == pytest.approx(6.5)
    assert ctx_valid.odds.total_points == pytest.approx(226.5)
