"""Tests for submission boundary: credentials, retries, fault isolation, and dry-run."""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from nba_forecast.contracts import ALL_PROPS, ForecastItem, GameForecastPayload, PropId
from nba_forecast.submission import (
    DEFAULT_API_BASE_URL,
    DryRunSubmissionClient,
    MissingCredentialsError,
    SubmissionConfig,
    SubmissionResult,
    build_isolated_game_payload,
    submit_slate,
    with_exponential_backoff,
)


def _make_payload(game_id: str, prob: int = 55) -> GameForecastPayload:
    return GameForecastPayload(
        game_id=game_id,
        generated_at=datetime(2026, 12, 11, 12, 0, tzinfo=UTC),
        answers=[ForecastItem(prop_id=p, probability=prob) for p in ALL_PROPS],
    )


def test_submission_config_reads_env_vars_and_rejects_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("FORECASTERS_API_KEY", raising=False)
    monkeypatch.delenv("SPORTSPREDICT_API_KEY", raising=False)
    monkeypatch.delenv("FORECASTERS_API_BASE_URL", raising=False)
    monkeypatch.delenv("SPORTSPREDICT_API_BASE_URL", raising=False)
    missing_env = tmp_path / "missing.env"
    with pytest.raises(MissingCredentialsError):
        SubmissionConfig.from_env(env_file=missing_env)

    monkeypatch.setenv("FORECASTERS_API_KEY", "secret-test-key")
    cfg_default = SubmissionConfig.from_env(env_file=missing_env)
    assert cfg_default.api_key == "secret-test-key"
    assert cfg_default.base_url == DEFAULT_API_BASE_URL

    monkeypatch.setenv("FORECASTERS_API_BASE_URL", "https://example.invalid/")
    cfg = SubmissionConfig.from_env(env_file=missing_env)
    assert cfg.base_url == "https://example.invalid"


def test_submission_config_reads_dotenv_and_prefers_os_environ(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("FORECASTERS_API_KEY", raising=False)
    monkeypatch.delenv("SPORTSPREDICT_API_KEY", raising=False)
    monkeypatch.delenv("FORECASTERS_API_BASE_URL", raising=False)
    monkeypatch.delenv("SPORTSPREDICT_API_BASE_URL", raising=False)

    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "# Competition credentials",
                "",
                "export FORECASTERS_API_KEY='sp_live_from_dotenv'",
                'FORECASTERS_API_BASE_URL="https://dotenv.example/api/v1/"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = SubmissionConfig.from_env(env_file=env_path)
    assert cfg.api_key == "sp_live_from_dotenv"
    assert cfg.base_url == "https://dotenv.example/api/v1"

    monkeypatch.setenv("FORECASTERS_API_KEY", "sp_live_from_os_env")
    cfg_override = SubmissionConfig.from_env(env_file=env_path)
    assert cfg_override.api_key == "sp_live_from_os_env"


def test_dry_run_client_is_idempotent_across_reruns(tmp_path: Path) -> None:
    out = tmp_path / "dry_run.json"
    client = DryRunSubmissionClient(out)

    p1 = _make_payload("g1", prob=52)
    p2 = _make_payload("g2", prob=61)
    client.submit_game_forecast(p1)
    client.submit_game_forecast(p2)
    first_snapshot = json.loads(out.read_text(encoding="utf-8"))

    # Re-running converges to exact same state
    client.submit_game_forecast(p1)
    client.submit_game_forecast(p2)
    second_snapshot = json.loads(out.read_text(encoding="utf-8"))

    assert first_snapshot == second_snapshot
    assert set(second_snapshot.keys()) == {"g1", "g2"}
    assert len(second_snapshot["g1"]["answers"]) == 10


def test_exponential_backoff_retries_transient_http_errors() -> None:
    attempts = 0
    sleeps: list[float] = []
    req = httpx.Request("POST", "https://example.invalid/submit")
    resp_503 = httpx.Response(503, request=req)

    def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise httpx.HTTPStatusError("unavailable", request=req, response=resp_503)
        return "ok"

    result = with_exponential_backoff(
        flaky,
        max_attempts=4,
        base_delay_s=0.5,
        sleep_fn=sleeps.append,
        rng=random.Random(0),
    )
    assert result == "ok"
    assert attempts == 3
    assert len(sleeps) == 2
    assert all(s >= 0.0 for s in sleeps)


def test_submit_slate_isolates_per_game_failures() -> None:
    class FailingMiddleClient:
        def submit_game_forecast(self, payload: GameForecastPayload) -> SubmissionResult:
            if payload.game_id == "g2":
                raise ValueError("simulated bad game")
            return SubmissionResult(game_id=payload.game_id, ok=True, status="submitted")

    report = submit_slate(
        FailingMiddleClient(),
        [_make_payload("g1"), _make_payload("g2"), _make_payload("g3")],
        sleep_fn=lambda _: None,
    )
    assert report.total_games == 3
    assert report.succeeded == 2
    assert report.failed == 1
    assert [r.ok for r in report.results] == [True, False, True]


def test_per_question_fault_isolation_moves_only_bad_prop_to_skipped(tmp_path: Path) -> None:
    raw_probs: dict[PropId, object] = {p: 55 for p in ALL_PROPS}
    raw_probs[PropId.BOTH_LEAD_Q4] = 0  # invalid [1, 99]

    payload = build_isolated_game_payload(
        game_id="g_iso",
        generated_at=datetime(2026, 12, 11, 12, 0, tzinfo=UTC),
        raw_probabilities=raw_probs,
    )
    assert len(payload.answers) == 9
    assert len(payload.skipped) == 1
    assert payload.skipped[0].prop_id == PropId.BOTH_LEAD_Q4

    out = tmp_path / "isolated.json"
    client = DryRunSubmissionClient(out)
    report = submit_slate(
        client,
        [
            {
                "game_id": "g_raw_bad_prop",
                "generated_at": datetime(2026, 12, 11, 12, 0, tzinfo=UTC),
                "raw_probabilities": raw_probs,
            }
        ],
    )
    assert report.total_games == 1
    assert report.succeeded == 1
    assert report.results[0].answers_submitted == 9
    assert report.results[0].answers_skipped == 1
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert len(saved["g_raw_bad_prop"]["answers"]) == 9
    assert saved["g_raw_bad_prop"]["skipped"][0]["prop_id"] == "both_lead_q4"
