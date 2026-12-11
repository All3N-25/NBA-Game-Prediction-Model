"""Live REST API adapter for The Forecasters Challenge (SportsPredict v1)."""

from __future__ import annotations

import logging
import re
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

from nba_forecast.contracts import PropId
from nba_forecast.submission import SubmissionConfig, with_exponential_backoff

logger = logging.getLogger(__name__)

MAX_BATCH_PREDICTIONS = 50


class Event(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    name: str = ""
    title: str = ""
    type: str = ""
    status: str | None = None


class Lobby(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    event_id: str | None = None
    name: str = ""
    joined: bool = False


class Match(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    name: str = ""
    opening_time: str | None = None
    closing_time: str | None = None
    open_market_count: int = 0


class Market(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    question: str
    event_type: str = "probability"
    status: str = "open"
    lobby_id: str | None = None
    match: Match | None = None


class ExistingPrediction(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    market_id: str
    lobby_id: str
    question: str = ""
    probability: int
    brier_score: float | None = None
    market_status: str = "open"
    created_date: str | None = None


class SettledResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str | None = None
    market_id: str
    lobby_id: str | None = None
    question: str = ""
    probability_submitted: int
    brier_score: float


class BatchPredictionInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    market_id: str = Field(min_length=1)
    lobby_id: str = Field(min_length=1)
    probability: StrictInt = Field(ge=1, le=99)


@dataclass(frozen=True)
class BatchItemResult:
    market_id: str
    success: bool
    prediction_id: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class ReconciliationReport:
    lobby_id: str
    dry_run: bool
    unchanged: int
    updated: int
    created: int
    skipped_invalid: int
    failed: int
    item_results: tuple[BatchItemResult, ...]


_TEAM_ALIASES: dict[str, str] = {
    "los angeles clippers": "la clippers",
    "l a clippers": "la clippers",
    "los angeles lakers": "la lakers",
    "l a lakers": "la lakers",
}


def canonical_team_name(name: str) -> str:
    """Normalize NBA team display names across ESPN and SportsPredict."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", name.strip().lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return _TEAM_ALIASES.get(cleaned, cleaned)


def parse_match_teams(match_name: str) -> tuple[str, str] | None:
    """Split 'Home Team vs Away Team' into (home_team, away_team)."""
    parts = re.split(r"\s+vs\.?\s+", match_name.strip(), maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2:
        return None
    home, away = parts[0].strip(), parts[1].strip()
    if not home or not away:
        return None
    return home, away


_NEUTRAL_QUESTION_PATTERNS: tuple[tuple[re.Pattern[str], PropId], ...] = (
    (
        re.compile(r"\b2 or more players record a double[- ]double\b"),
        PropId.TWO_PLUS_DOUBLE_DOUBLES,
    ),
    (re.compile(r"\bdouble[- ]double\b"), PropId.TWO_PLUS_DOUBLE_DOUBLES),
    (re.compile(r"\bboth teams lead.*4th quarter\b"), PropId.BOTH_LEAD_Q4),
    (
        re.compile(r"\bboth teams score 25\+?\s*(points )?in the 1st quarter\b"),
        PropId.BOTH_SCORE_25_Q1,
    ),
    (re.compile(r"\bany player score 30\+?\s*points\b"), PropId.ANY_PLAYER_30_PLUS_PTS),
    (
        re.compile(r"\bany player make 5\+?\s*three[- ]pointers\b"),
        PropId.ANY_PLAYER_5_PLUS_3PM,
    ),
    (
        re.compile(r"\blosing team score 25\+?\s*points\b"),
        PropId.LOSING_TEAM_PLAYER_25_PLUS_PTS,
    ),
)

_TEAM_QUESTION_PATTERNS: tuple[tuple[re.Pattern[str], PropId], ...] = (
    (re.compile(r"^will\s+(.+?)\s+win\??$"), PropId.HOME_WIN),
    (re.compile(r"^will\s+(.+?)(?:'s?)?\s+bench\s+outscore\b"), PropId.HOME_BENCH_OUTSCORES_AWAY),
    (re.compile(r"^will\s+(.+?)\s+commit more turnovers\b"), PropId.HOME_MORE_TURNOVERS),
    (
        re.compile(r"^will\s+(.+?)\s+commit more (?:personal |team )?fouls?\b"),
        PropId.HOME_MORE_PERSONAL_FOULS,
    ),
)


def map_question_to_prop_id(
    question: str,
    *,
    home_team: str | None = None,
    away_team: str | None = None,
) -> PropId | None:
    """Map a SportsPredict Schedule A market question string to PropId, or None if unknown."""
    norm = re.sub(r"\s+", " ", question.strip().lower())
    for pattern, prop_id in _NEUTRAL_QUESTION_PATTERNS:
        if pattern.search(norm):
            return prop_id

    for pattern, prop_id in _TEAM_QUESTION_PATTERNS:
        match = pattern.search(norm)
        if not match:
            continue
        subject = canonical_team_name(match.group(1))
        if subject in {"home", "the home", "home team", "the home team"}:
            return prop_id
        if home_team is None:
            continue
        canon_home = canonical_team_name(home_team)
        if subject == canon_home:
            return prop_id
        if away_team is not None and subject == canonical_team_name(away_team):
            return None
    return None


class RateLimiter:
    """Sliding-window rate limiter capping requests per minute (default 60 rpm)."""

    def __init__(
        self,
        max_requests: int = 55,
        window_seconds: float = 60.0,
        *,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._timestamps: deque[float] = deque()

    def acquire(self) -> None:
        now = self._clock()
        cutoff = now - self.window_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()
        if len(self._timestamps) >= self.max_requests:
            wait_s = max(0.0, self._timestamps[0] + self.window_seconds - now)
            if wait_s > 0:
                self._sleep(wait_s)
            now = self._clock()
            cutoff = now - self.window_seconds
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()
        self._timestamps.append(now)


def _extract_list(payload: Any, *keys: str) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for k in keys:
            val = payload.get(k)
            if isinstance(val, list):
                return val
    return []


class SportsPredictClient:
    """Typed REST client for SportsPredict / The Forecasters Challenge v1 API."""

    def __init__(
        self,
        config: SubmissionConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        rate_limiter: RateLimiter | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._sleep = sleep_fn
        self._limiter = rate_limiter or RateLimiter(sleep_fn=sleep_fn)
        headers = {
            "Authorization": f"Bearer {config.api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        self._http = httpx.Client(
            base_url=config.base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(config.timeout_seconds),
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> SportsPredictClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        allowed_statuses: frozenset[int] = frozenset(),
    ) -> Any:
        def _call() -> Any:
            self._limiter.acquire()
            resp = self._http.request(method, path, params=params, json=json_body)
            if resp.status_code in allowed_statuses:
                return resp.json() if resp.content else {}
            resp.raise_for_status()
            return resp.json() if resp.content else {}

        return with_exponential_backoff(_call, sleep_fn=self._sleep)

    def list_events(self, *, limit: int = 25) -> list[Event]:
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100")
        data = self._request_json("GET", "/events", params={"limit": limit})
        return [Event.model_validate(item) for item in _extract_list(data, "events", "data")]

    def find_active_probability_event(self, *, limit: int = 25) -> Event | None:
        events = self.list_events(limit=limit)
        for ev in events:
            if ev.type == "probability":
                return ev
        for ev in events:
            label = f"{ev.title} {ev.name}".lower()
            if ev.status == "active" and ("forecasters" in label or "nba" in label):
                return ev
        for ev in events:
            if ev.status == "active":
                return ev
        return None

    def list_lobbies(self, event_id: str) -> list[Lobby]:
        data = self._request_json("GET", "/lobbies", params={"event_id": event_id})
        return [Lobby.model_validate(item) for item in _extract_list(data, "lobbies", "data")]

    def join_lobby(self, lobby_id: str) -> dict[str, Any]:
        """Join lobby idempotently (409 Conflict treated as already joined)."""
        return self._request_json(
            "POST",
            f"/lobbies/{lobby_id}/join",
            allowed_statuses=frozenset({409}),
        )

    def list_matches(self, event_id: str, lobby_id: str) -> list[Match]:
        data = self._request_json(
            "GET",
            "/matches",
            params={"event_id": event_id, "lobby_id": lobby_id},
        )
        return [Match.model_validate(item) for item in _extract_list(data, "matches", "data")]

    def list_markets(self, lobby_id: str, match_id: str) -> list[Market]:
        """Fetch markets filtered strictly by match_id to avoid unbounded lobby payloads."""
        if not match_id.strip():
            raise ValueError("match_id is required when listing markets")
        data = self._request_json(
            "GET",
            "/markets",
            params={"lobby_id": lobby_id, "match_id": match_id},
        )
        return [Market.model_validate(item) for item in _extract_list(data, "markets", "data")]

    def list_predictions(self, lobby_id: str) -> list[ExistingPrediction]:
        data = self._request_json("GET", "/predictions", params={"lobby_id": lobby_id})
        return [
            ExistingPrediction.model_validate(item)
            for item in _extract_list(data, "predictions", "data")
        ]

    def list_results(self, lobby_id: str) -> list[SettledResult]:
        data = self._request_json("GET", "/results", params={"lobby_id": lobby_id})
        return [
            SettledResult.model_validate(item) for item in _extract_list(data, "results", "data")
        ]

    def create_prediction(self, market_id: str, lobby_id: str, probability: int) -> dict[str, Any]:
        item = BatchPredictionInput(market_id=market_id, lobby_id=lobby_id, probability=probability)
        return self._request_json("POST", "/predictions", json_body=item.model_dump())

    def create_predictions_batch(
        self,
        items: list[BatchPredictionInput],
        *,
        batch_size: int = MAX_BATCH_PREDICTIONS,
    ) -> list[BatchItemResult]:
        if batch_size < 1 or batch_size > MAX_BATCH_PREDICTIONS:
            raise ValueError(f"batch_size must be in [1, {MAX_BATCH_PREDICTIONS}]")
        out: list[BatchItemResult] = []
        for i in range(0, len(items), batch_size):
            chunk = items[i : i + batch_size]
            body = {"predictions": [c.model_dump() for c in chunk]}
            resp = self._request_json("POST", "/predictions/batch", json_body=body)
            raw_results = resp.get("results", []) if isinstance(resp, dict) else []
            for r in raw_results:
                trade = r.get("trade") if isinstance(r.get("trade"), dict) else {}
                out.append(
                    BatchItemResult(
                        market_id=str(r.get("market_id", "")),
                        success=bool(r.get("success", False)),
                        prediction_id=str(trade["id"]) if "id" in trade else None,
                        error=str(r["error"]) if r.get("error") is not None else None,
                    )
                )
        return out

    def update_prediction(self, prediction_id: str, probability: int) -> dict[str, Any]:
        item = BatchPredictionInput(market_id="_", lobby_id="_", probability=probability)
        return self._request_json(
            "PATCH",
            f"/predictions/{prediction_id}",
            json_body={"probability": item.probability},
        )

    def delete_prediction(self, prediction_id: str) -> dict[str, Any]:
        return self._request_json("DELETE", f"/predictions/{prediction_id}")

    def reconcile_and_submit(
        self,
        lobby_id: str,
        desired_by_market: Mapping[str, object],
        *,
        dry_run: bool = True,
    ) -> ReconciliationReport:
        """Idempotently reconcile desired probabilities against existing predictions."""
        existing = self.list_predictions(lobby_id)
        existing_by_market = {p.market_id: p for p in existing}

        unchanged = 0
        skipped_invalid = 0
        to_create: list[BatchPredictionInput] = []
        to_update: list[tuple[str, str, int]] = []
        item_results: list[BatchItemResult] = []

        for market_id, raw_prob in desired_by_market.items():
            try:
                validated = BatchPredictionInput(
                    market_id=market_id,
                    lobby_id=lobby_id,
                    probability=raw_prob,  # type: ignore[arg-type]
                )
            except (ValidationError, ValueError, TypeError) as exc:
                skipped_invalid += 1
                item_results.append(
                    BatchItemResult(
                        market_id=market_id,
                        success=False,
                        error=f"isolated_invalid: {exc}",
                    )
                )
                continue

            cur = existing_by_market.get(market_id)
            if cur is None:
                to_create.append(validated)
            elif cur.probability == validated.probability:
                unchanged += 1
                item_results.append(
                    BatchItemResult(
                        market_id=market_id,
                        success=True,
                        prediction_id=cur.id,
                    )
                )
            elif cur.market_status == "open":
                to_update.append((cur.id, market_id, validated.probability))
            else:
                unchanged += 1
                item_results.append(
                    BatchItemResult(
                        market_id=market_id,
                        success=True,
                        prediction_id=cur.id,
                    )
                )

        if dry_run:
            for item in to_create:
                item_results.append(BatchItemResult(market_id=item.market_id, success=True))
            for pred_id, market_id, _ in to_update:
                item_results.append(
                    BatchItemResult(market_id=market_id, success=True, prediction_id=pred_id)
                )
            return ReconciliationReport(
                lobby_id=lobby_id,
                dry_run=True,
                unchanged=unchanged,
                updated=len(to_update),
                created=len(to_create),
                skipped_invalid=skipped_invalid,
                failed=0,
                item_results=tuple(item_results),
            )

        created = 0
        updated = 0
        failed = 0

        if to_create:
            try:
                batch_res = self.create_predictions_batch(to_create)
                item_results.extend(batch_res)
                for r in batch_res:
                    if r.success:
                        created += 1
                    else:
                        failed += 1
            except Exception as exc:
                logger.exception("Batch prediction request failed for lobby %s", lobby_id)
                for item in to_create:
                    failed += 1
                    item_results.append(
                        BatchItemResult(
                            market_id=item.market_id,
                            success=False,
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    )

        for pred_id, market_id, prob in to_update:
            try:
                self.update_prediction(pred_id, prob)
                updated += 1
                item_results.append(
                    BatchItemResult(market_id=market_id, success=True, prediction_id=pred_id)
                )
            except Exception as exc:
                failed += 1
                item_results.append(
                    BatchItemResult(
                        market_id=market_id,
                        success=False,
                        prediction_id=pred_id,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )

        return ReconciliationReport(
            lobby_id=lobby_id,
            dry_run=False,
            unchanged=unchanged,
            updated=updated,
            created=created,
            skipped_invalid=skipped_invalid,
            failed=failed,
            item_results=tuple(item_results),
        )
