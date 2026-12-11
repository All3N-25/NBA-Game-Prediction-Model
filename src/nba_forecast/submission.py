"""Submission boundary: credentials, retries with jitter, fault isolation, and dry-run."""

from __future__ import annotations

import json
import logging
import os
import random
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import httpx

from nba_forecast.contracts import (
    ALL_PROPS,
    ForecastItem,
    GameForecastPayload,
    PropId,
    SkippedItem,
)

logger = logging.getLogger(__name__)

TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_API_BASE_URL = "https://api.theforecasterschallenge.com/api/v1"


class MissingCredentialsError(RuntimeError):
    """Raised when required competition API credentials are missing from env vars."""


class TransientSubmissionError(RuntimeError):
    """Raised on retryable network/HTTP failures during submission."""


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Parse key=value pairs from a .env file if it exists."""
    if not path.is_file():
        return {}
    parsed: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        if key:
            parsed[key] = val
    return parsed


@dataclass(frozen=True)
class SubmissionConfig:
    """Competition API configuration loaded strictly from environment variables or .env."""

    api_key: str
    base_url: str = DEFAULT_API_BASE_URL
    timeout_seconds: float = 15.0

    @classmethod
    def from_env(cls, *, env_file: Path | None = Path(".env")) -> SubmissionConfig:
        dotenv = _parse_dotenv(env_file) if env_file is not None else {}

        def _get(name: str) -> str:
            return os.environ.get(name, dotenv.get(name, "")).strip()

        api_key = _get("FORECASTERS_API_KEY") or _get("SPORTSPREDICT_API_KEY")
        if not api_key:
            raise MissingCredentialsError(
                "FORECASTERS_API_KEY is required in environment variables or .env"
            )
        base_url = (
            _get("FORECASTERS_API_BASE_URL")
            or _get("SPORTSPREDICT_API_BASE_URL")
            or DEFAULT_API_BASE_URL
        )
        return cls(api_key=api_key, base_url=base_url.rstrip("/"))


@dataclass(frozen=True)
class QuestionSubmissionResult:
    """Outcome for a single prop/market inside a game submission."""

    prop_id: PropId | None
    market_id: str | None
    ok: bool
    action: str
    error: str | None = None


@dataclass(frozen=True)
class SubmissionResult:
    """Outcome of submitting one game's forecast payload."""

    game_id: str
    ok: bool
    status: str
    error: str | None = None
    question_results: tuple[QuestionSubmissionResult, ...] = ()
    answers_submitted: int = 0
    answers_failed: int = 0
    answers_skipped: int = 0


@dataclass(frozen=True)
class SlateSubmissionReport:
    """Aggregated outcome across a slate with per-game and per-question fault isolation."""

    total_games: int
    succeeded: int
    failed: int
    results: tuple[SubmissionResult, ...]


class SubmissionClient(Protocol):
    """Protocol for competition forecast submission clients."""

    def submit_game_forecast(self, payload: GameForecastPayload) -> SubmissionResult: ...


def build_isolated_game_payload(
    game_id: str,
    generated_at: datetime,
    raw_probabilities: Mapping[PropId, object],
    explicit_skips: Mapping[PropId, str] | None = None,
) -> GameForecastPayload:
    """Validate each prop independently, moving invalid props to skipped instead of failing."""
    skips = explicit_skips or {}
    answers: list[ForecastItem] = []
    skipped: list[SkippedItem] = []

    for prop in ALL_PROPS:
        if prop in skips:
            reason = str(skips[prop]).strip() or "explicitly_skipped"
            skipped.append(SkippedItem(prop_id=prop, reason=reason))
            continue
        if prop not in raw_probabilities:
            skipped.append(SkippedItem(prop_id=prop, reason="isolated_error: missing probability"))
            continue
        raw_val = raw_probabilities[prop]
        try:
            item = ForecastItem(prop_id=prop, probability=raw_val)  # type: ignore[arg-type]
            answers.append(item)
        except Exception as exc:
            logger.warning(
                "Isolating bad prop %s for game %s (%s: %s)",
                prop.value,
                game_id,
                type(exc).__name__,
                exc,
            )
            skipped.append(
                SkippedItem(
                    prop_id=prop,
                    reason=f"isolated_error: {type(exc).__name__}: {exc}",
                )
            )

    return GameForecastPayload(
        game_id=game_id,
        generated_at=generated_at,
        answers=answers,
        skipped=skipped,
    )


def is_transient_http_error(exc: Exception) -> bool:
    """Return True if an exception represents a retryable network or HTTP error."""
    if isinstance(exc, TransientSubmissionError | httpx.TimeoutException | httpx.NetworkError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in TRANSIENT_STATUS_CODES
    return False


def _parse_retry_after_seconds(exc: Exception) -> float | None:
    if not isinstance(exc, httpx.HTTPStatusError):
        return None
    if exc.response.status_code != 429:
        return None
    raw = exc.response.headers.get("Retry-After")
    if raw is None:
        return None
    try:
        val = float(raw.strip())
        return max(0.0, val)
    except ValueError:
        return None


def with_exponential_backoff[T](
    fn: Callable[[], T],
    *,
    max_attempts: int = 4,
    base_delay_s: float = 0.5,
    max_delay_s: float = 16.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> T:
    """Execute `fn` with exponential backoff and full jitter on transient errors."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    rand = rng or random.Random()
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if not is_transient_http_error(exc) or attempt == max_attempts:
                raise
            last_exc = exc
            cap = min(max_delay_s, base_delay_s * (2 ** (attempt - 1)))
            delay = rand.uniform(0.0, cap)
            retry_after = _parse_retry_after_seconds(exc)
            if retry_after is not None:
                delay = min(max_delay_s, max(delay, retry_after))
            logger.warning(
                "Transient submission error on attempt %d/%d (%s); retrying in %.2fs",
                attempt,
                max_attempts,
                exc,
                delay,
            )
            sleep_fn(delay)
    assert last_exc is not None
    raise last_exc


class DryRunSubmissionClient:
    """Local stand-in submission client writing validated JSON atomically and idempotently."""

    def __init__(self, output_path: Path) -> None:
        self.output_path = Path(output_path)

    def submit_game_forecast(self, payload: GameForecastPayload) -> SubmissionResult:
        validated = GameForecastPayload.model_validate(payload)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        existing: dict[str, dict] = {}
        if self.output_path.exists():
            raw_text = self.output_path.read_text(encoding="utf-8")
            if raw_text.strip():
                loaded = json.loads(raw_text)
                if isinstance(loaded, dict):
                    existing = loaded
        existing[validated.game_id] = validated.model_dump(mode="json")
        tmp_path = self.output_path.with_suffix(f"{self.output_path.suffix}.tmp")
        tmp_path.write_text(
            json.dumps(existing, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, self.output_path)
        q_results = tuple(
            QuestionSubmissionResult(
                prop_id=a.prop_id,
                market_id=None,
                ok=True,
                action="dry_run_written",
            )
            for a in validated.answers
        ) + tuple(
            QuestionSubmissionResult(
                prop_id=s.prop_id,
                market_id=None,
                ok=True,
                action="skipped",
                error=s.reason,
            )
            for s in validated.skipped
        )
        return SubmissionResult(
            game_id=validated.game_id,
            ok=True,
            status="dry_run_written",
            question_results=q_results,
            answers_submitted=len(validated.answers),
            answers_failed=0,
            answers_skipped=len(validated.skipped),
        )


def _coerce_payload(item: GameForecastPayload | Mapping[str, object]) -> GameForecastPayload:
    if isinstance(item, GameForecastPayload):
        return GameForecastPayload.model_validate(item)
    game_id = str(item["game_id"])
    raw_dt = item.get("generated_at")
    generated_at = raw_dt if isinstance(raw_dt, datetime) else datetime.now(UTC)
    raw_probs_obj = item.get("raw_probabilities")
    if not isinstance(raw_probs_obj, Mapping):
        raise TypeError("Raw slate payload dict must contain mapping 'raw_probabilities'")
    raw_probs: dict[PropId, object] = {
        (k if isinstance(k, PropId) else PropId(str(k))): v for k, v in raw_probs_obj.items()
    }
    skips_obj = item.get("explicit_skips")
    explicit_skips: dict[PropId, str] | None = None
    if isinstance(skips_obj, Mapping):
        explicit_skips = {
            (k if isinstance(k, PropId) else PropId(str(k))): str(v) for k, v in skips_obj.items()
        }
    return build_isolated_game_payload(
        game_id=game_id,
        generated_at=generated_at,
        raw_probabilities=raw_probs,
        explicit_skips=explicit_skips,
    )


def submit_slate(
    client: SubmissionClient,
    payloads: Iterable[GameForecastPayload | Mapping[str, object]],
    *,
    max_attempts: int = 3,
    base_delay_s: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> SlateSubmissionReport:
    """Submit a slate of game payloads with per-game and per-question fault isolation."""
    results: list[SubmissionResult] = []
    succeeded = 0
    failed = 0
    for payload in payloads:
        game_id = (
            payload.game_id
            if isinstance(payload, GameForecastPayload)
            else str(payload.get("game_id", "<unknown>"))
        )
        try:
            validated = _coerce_payload(payload)
            res = with_exponential_backoff(
                lambda p=validated: client.submit_game_forecast(p),
                max_attempts=max_attempts,
                base_delay_s=base_delay_s,
                sleep_fn=sleep_fn,
            )
            results.append(res)
            if res.ok:
                succeeded += 1
            else:
                failed += 1
        except Exception as exc:
            logger.exception("Failed submitting game %s", game_id)
            failed += 1
            results.append(
                SubmissionResult(
                    game_id=game_id,
                    ok=False,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
    return SlateSubmissionReport(
        total_games=len(results),
        succeeded=succeeded,
        failed=failed,
        results=tuple(results),
    )
