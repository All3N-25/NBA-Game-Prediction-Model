"""Tests for Schedule A domain contracts and [1, 99] probability validation."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from nba_forecast.contracts import (
    ALL_PROPS,
    PROP_SPECS,
    ForecastItem,
    GameForecastPayload,
    PropId,
    SkippedItem,
    to_probability_int,
)


def test_all_ten_props_defined_with_specs() -> None:
    assert len(ALL_PROPS) == 10
    assert set(PROP_SPECS.keys()) == set(ALL_PROPS)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (0.0, 1),
        (0.004, 1),
        (0.01, 1),
        (0.5, 50),
        (0.504, 50),
        (0.506, 51),
        (0.99, 99),
        (0.996, 99),
        (1.0, 99),
    ],
)
def test_to_probability_int_clamps_and_rounds(raw: float, expected: int) -> None:
    assert to_probability_int(raw) == expected


@pytest.mark.parametrize(
    "bad",
    [
        True,
        False,
        None,
        math.nan,
        math.inf,
        -math.inf,
        -0.01,
        1.01,
    ],
)
def test_to_probability_int_rejects_invalid_inputs(bad: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        to_probability_int(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_prob", [0, 100, -1, 101, 50.5, True, False, None, "50"])
def test_forecast_item_rejects_non_strict_1_to_99_int(bad_prob: object) -> None:
    with pytest.raises(ValidationError):
        ForecastItem(prop_id=PropId.HOME_WIN, probability=bad_prob)  # type: ignore[arg-type]


def test_game_forecast_payload_requires_all_10_props_without_duplicates() -> None:
    now = datetime(2026, 12, 11, tzinfo=UTC)
    answers = [ForecastItem(prop_id=p, probability=50) for p in ALL_PROPS[:-1]]
    skipped = [SkippedItem(prop_id=ALL_PROPS[-1], reason="missing injury report")]
    payload = GameForecastPayload(
        game_id="401704999",
        generated_at=now,
        answers=answers,
        skipped=skipped,
    )
    assert len(payload.answers) == 9
    assert len(payload.skipped) == 1

    # Missing a prop fails
    with pytest.raises(ValidationError):
        GameForecastPayload(game_id="401704999", generated_at=now, answers=answers)

    # Duplicate across answers and skipped fails
    with pytest.raises(ValidationError):
        GameForecastPayload(
            game_id="401704999",
            generated_at=now,
            answers=answers,
            skipped=[
                SkippedItem(prop_id=ALL_PROPS[0], reason="dup"),
                SkippedItem(prop_id=ALL_PROPS[-1], reason="missing"),
            ],
        )
