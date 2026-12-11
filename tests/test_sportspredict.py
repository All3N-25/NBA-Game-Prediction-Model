"""Tests for SportsPredict v1 REST adapter using httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from nba_forecast.contracts import ALL_PROPS, PropId
from nba_forecast.sportspredict import (
    BatchPredictionInput,
    RateLimiter,
    SportsPredictClient,
    canonical_team_name,
    map_question_to_prop_id,
    parse_match_teams,
)
from nba_forecast.submission import SubmissionConfig


def test_map_question_to_prop_id_covers_all_10_schedule_a_questions() -> None:
    samples = {
        "Will the home team win?": PropId.HOME_WIN,
        "Will 2 or more players record a double-double?": PropId.TWO_PLUS_DOUBLE_DOUBLES,
        "Will the home bench outscore the away bench?": PropId.HOME_BENCH_OUTSCORES_AWAY,
        "Will the home team commit more turnovers?": PropId.HOME_MORE_TURNOVERS,
        "Will the home team commit more personal fouls?": PropId.HOME_MORE_PERSONAL_FOULS,
        "Will both teams lead at some point in the 4th quarter?": PropId.BOTH_LEAD_Q4,
        "Will both teams score 25+ points in the 1st quarter?": PropId.BOTH_SCORE_25_Q1,
        "Will any player score 30+ points?": PropId.ANY_PLAYER_30_PLUS_PTS,
        "Will any player make 5+ three-pointers?": PropId.ANY_PLAYER_5_PLUS_3PM,
        "Will any player on the losing team score 25+ points?": (
            PropId.LOSING_TEAM_PLAYER_25_PLUS_PTS
        ),
    }
    mapped = {map_question_to_prop_id(q) for q in samples}
    assert mapped == set(ALL_PROPS)
    for q, expected in samples.items():
        assert map_question_to_prop_id(q) == expected
    assert map_question_to_prop_id("Will the game go to overtime?") is None


def test_map_question_to_prop_id_live_team_named_questions_and_away_guard() -> None:
    live_samples = {
        "Will Boston Celtics win?": PropId.HOME_WIN,
        "Will 2 or more players record a double-double?": PropId.TWO_PLUS_DOUBLE_DOUBLES,
        "Will Boston Celtics' bench outscore San Antonio Spurs' bench?": (
            PropId.HOME_BENCH_OUTSCORES_AWAY
        ),
        "Will Boston Celtics commit more turnovers?": PropId.HOME_MORE_TURNOVERS,
        "Will Boston Celtics commit more team fouls? (excluding technicals)": (
            PropId.HOME_MORE_PERSONAL_FOULS
        ),
        "Will both teams lead at some point in the 4th quarter?": PropId.BOTH_LEAD_Q4,
        "Will both teams score 25+ points in the 1st quarter?": PropId.BOTH_SCORE_25_Q1,
        "Will any player score 30+ points?": PropId.ANY_PLAYER_30_PLUS_PTS,
        "Will any player make 5+ three-pointers?": PropId.ANY_PLAYER_5_PLUS_3PM,
        "Will any player on the losing team score 25+ points?": (
            PropId.LOSING_TEAM_PLAYER_25_PLUS_PTS
        ),
    }
    mapped = {
        map_question_to_prop_id(
            q, home_team="Boston Celtics", away_team="San Antonio Spurs"
        )
        for q in live_samples
    }
    assert mapped == set(ALL_PROPS)
    for q, expected in live_samples.items():
        assert (
            map_question_to_prop_id(
                q, home_team="Boston Celtics", away_team="San Antonio Spurs"
            )
            == expected
        )

    # Away team as subject must return None rather than inverting home probability
    assert (
        map_question_to_prop_id(
            "Will San Antonio Spurs win?",
            home_team="Boston Celtics",
            away_team="San Antonio Spurs",
        )
        is None
    )
    assert parse_match_teams("San Antonio Spurs vs Los Angeles Clippers") == (
        "San Antonio Spurs",
        "Los Angeles Clippers",
    )
    assert canonical_team_name("Los Angeles Clippers") == "la clippers"


def test_discovery_join_409_and_markets_require_match_id() -> None:
    seen_auth: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("Authorization", ""))
        path = request.url.path
        if path == "/api/v1/events":
            return httpx.Response(
                200,
                json={"events": [{"id": "ev-1", "name": "NBA 2026-27", "type": "probability"}]},
            )
        if path == "/api/v1/lobbies":
            assert request.url.params["event_id"] == "ev-1"
            return httpx.Response(200, json={"lobbies": [{"id": "lob-1", "joined": False}]})
        if path == "/api/v1/lobbies/lob-1/join":
            return httpx.Response(409, json={"error": "already joined"})
        if path == "/api/v1/matches":
            return httpx.Response(
                200,
                json={"matches": [{"id": "m-1", "name": "BOS vs NYK", "open_market_count": 10}]},
            )
        if path == "/api/v1/markets":
            assert request.url.params["lobby_id"] == "lob-1"
            assert request.url.params["match_id"] == "m-1"
            return httpx.Response(
                200,
                json={
                    "markets": [
                        {
                            "id": "mkt-1",
                            "question": "Will the home team win?",
                            "event_type": "probability",
                            "status": "open",
                            "lobby_id": "lob-1",
                        }
                    ]
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    cfg = SubmissionConfig(api_key="sp_live_test123", base_url="https://api.sportspredict.com/api/v1")
    with SportsPredictClient(
        cfg,
        transport=httpx.MockTransport(handler),
        rate_limiter=RateLimiter(sleep_fn=lambda _: None),
        sleep_fn=lambda _: None,
    ) as client:
        ev = client.find_active_probability_event()
        assert ev is not None and ev.id == "ev-1"
        lobbies = client.list_lobbies(ev.id)
        assert lobbies[0].id == "lob-1"
        client.join_lobby("lob-1")
        matches = client.list_matches(ev.id, "lob-1")
        assert matches[0].id == "m-1"
        markets = client.list_markets("lob-1", "m-1")
        assert len(markets) == 1
        with pytest.raises(ValueError, match="match_id is required"):
            client.list_markets("lob-1", "")

    assert all(a == "Bearer sp_live_test123" for a in seen_auth)


def test_batch_chunking_partial_failure_and_429_retry() -> None:
    batch_sizes: list[int] = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "rate limit"})
        body = json.loads(request.content.decode("utf-8"))
        preds = body["predictions"]
        batch_sizes.append(len(preds))
        results = []
        for idx, p in enumerate(preds):
            if idx == 1 and len(preds) == 50:
                results.append({"market_id": p["market_id"], "success": False, "error": "locked"})
            else:
                results.append(
                    {
                        "market_id": p["market_id"],
                        "success": True,
                        "trade": {"id": f"pred-{p['market_id']}"},
                    }
                )
        return httpx.Response(200, json={"total": len(preds), "results": results})

    items = [
        BatchPredictionInput(market_id=f"mkt-{i}", lobby_id="lob-1", probability=55)
        for i in range(65)
    ]
    cfg = SubmissionConfig(api_key="sp_live_test123")
    with SportsPredictClient(
        cfg,
        transport=httpx.MockTransport(handler),
        rate_limiter=RateLimiter(sleep_fn=lambda _: None),
        sleep_fn=lambda _: None,
    ) as client:
        res = client.create_predictions_batch(items)

    assert batch_sizes == [50, 15]
    assert len(res) == 65
    assert sum(1 for r in res if r.success) == 64
    assert sum(1 for r in res if not r.success) == 1


def test_reconcile_and_submit_idempotency_and_dry_run() -> None:
    state: dict[str, dict] = {}
    writes: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/api/v1/predictions":
            return httpx.Response(200, json={"predictions": list(state.values())})
        if request.method == "POST" and path == "/api/v1/predictions/batch":
            writes.append(("POST", path))
            preds = json.loads(request.content.decode("utf-8"))["predictions"]
            results = []
            for p in preds:
                pid = f"pred-{p['market_id']}"
                state[p["market_id"]] = {
                    "id": pid,
                    "market_id": p["market_id"],
                    "lobby_id": p["lobby_id"],
                    "probability": p["probability"],
                    "market_status": "open",
                }
                results.append({"market_id": p["market_id"], "success": True, "trade": {"id": pid}})
            return httpx.Response(200, json={"total": len(preds), "results": results})
        if request.method == "PATCH" and path.startswith("/api/v1/predictions/"):
            writes.append(("PATCH", path))
            pid = path.rsplit("/", 1)[-1]
            prob = json.loads(request.content.decode("utf-8"))["probability"]
            for rec in state.values():
                if rec["id"] == pid:
                    rec["probability"] = prob
            return httpx.Response(200, json={"id": pid, "probability": prob})
        raise AssertionError(f"Unexpected call {request.method} {path}")

    cfg = SubmissionConfig(api_key="sp_live_test123")
    with SportsPredictClient(
        cfg,
        transport=httpx.MockTransport(handler),
        rate_limiter=RateLimiter(sleep_fn=lambda _: None),
        sleep_fn=lambda _: None,
    ) as client:
        # Dry run makes 0 mutating calls even with 1 invalid prob isolated
        dry = client.reconcile_and_submit(
            "lob-1", {"m1": 60, "m2": 40, "m_bad": 0}, dry_run=True
        )
        assert dry.dry_run is True
        assert dry.created == 2
        assert dry.skipped_invalid == 1
        assert writes == []

        # Live create
        rep1 = client.reconcile_and_submit(
            "lob-1", {"m1": 60, "m2": 40, "m_bad": 100}, dry_run=False
        )
        assert rep1.created == 2
        assert rep1.skipped_invalid == 1
        assert len(writes) == 1

        # Idempotent rerun makes 0 writes
        rep2 = client.reconcile_and_submit("lob-1", {"m1": 60, "m2": 40}, dry_run=False)
        assert rep2.unchanged == 2
        assert rep2.created == 0
        assert rep2.updated == 0
        assert len(writes) == 1

        # Updating m1 makes exactly 1 PATCH
        rep3 = client.reconcile_and_submit("lob-1", {"m1": 65, "m2": 40}, dry_run=False)
        assert rep3.updated == 1
        assert rep3.unchanged == 1
        assert writes[-1] == ("PATCH", "/api/v1/predictions/pred-m1")


def test_reconcile_batch_http_error_does_not_abort_patch_updates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/api/v1/predictions":
            return httpx.Response(
                200,
                json={
                    "predictions": [
                        {
                            "id": "pred-m1",
                            "market_id": "m1",
                            "lobby_id": "lob-1",
                            "probability": 50,
                            "market_status": "open",
                        }
                    ]
                },
            )
        if request.method == "POST" and path == "/api/v1/predictions/batch":
            return httpx.Response(400, json={"error": "bad batch"})
        if request.method == "PATCH" and path == "/api/v1/predictions/pred-m1":
            return httpx.Response(200, json={"id": "pred-m1", "probability": 62})
        raise AssertionError(f"Unexpected call {request.method} {path}")

    cfg = SubmissionConfig(api_key="sp_live_test123")
    with SportsPredictClient(
        cfg,
        transport=httpx.MockTransport(handler),
        rate_limiter=RateLimiter(sleep_fn=lambda _: None),
        sleep_fn=lambda _: None,
    ) as client:
        rep = client.reconcile_and_submit("lob-1", {"m1": 62, "m_new": 55}, dry_run=False)

    assert rep.updated == 1
    assert rep.failed == 1
    assert rep.created == 0


def test_find_active_probability_event_matches_forecasters_challenge_schema() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {
                    "id": "6e54f461-33fd-4089-8c88-478880601c26",
                    "title": "The Forecasters Challenge",
                    "type": "b2c3d4e5-f6a7-8901-bcde-f12345678901",
                    "status": "active",
                }
            ],
        )

    cfg = SubmissionConfig(
        api_key="sp_live_test123",
        base_url="https://api.theforecasterschallenge.com/api/v1",
    )
    with SportsPredictClient(
        cfg,
        transport=httpx.MockTransport(handler),
        rate_limiter=RateLimiter(sleep_fn=lambda _: None),
        sleep_fn=lambda _: None,
    ) as client:
        ev = client.find_active_probability_event()
        assert ev is not None
        assert ev.id == "6e54f461-33fd-4089-8c88-478880601c26"
        assert ev.title == "The Forecasters Challenge"
