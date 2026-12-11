"""Typed domain contracts for the NBA AI Forecasting Competition (Schedule A)."""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator


class PropId(StrEnum):
    """Exact 10 Schedule A Yes/No game props."""

    HOME_WIN = "home_win"
    TWO_PLUS_DOUBLE_DOUBLES = "two_plus_double_doubles"
    HOME_BENCH_OUTSCORES_AWAY = "home_bench_outscores_away"
    HOME_MORE_TURNOVERS = "home_more_turnovers"
    HOME_MORE_PERSONAL_FOULS = "home_more_personal_fouls"
    BOTH_LEAD_Q4 = "both_lead_q4"
    BOTH_SCORE_25_Q1 = "both_score_25_q1"
    ANY_PLAYER_30_PLUS_PTS = "any_player_30_plus_pts"
    ANY_PLAYER_5_PLUS_3PM = "any_player_5_plus_3pm"
    LOSING_TEAM_PLAYER_25_PLUS_PTS = "losing_team_player_25_plus_pts"


class PropSpec(NamedTuple):
    """Metadata describing how a Schedule A prop is resolved."""

    description: str
    tie_counts_as_no: bool


PROP_SPECS: dict[PropId, PropSpec] = {
    PropId.HOME_WIN: PropSpec("Home team wins final score including OT", True),
    PropId.TWO_PLUS_DOUBLE_DOUBLES: PropSpec(
        "At least 2 players across both teams record a double-double", False
    ),
    PropId.HOME_BENCH_OUTSCORES_AWAY: PropSpec(
        "Home non-starter points strictly exceed away non-starter points", True
    ),
    PropId.HOME_MORE_TURNOVERS: PropSpec(
        "Home team total turnovers strictly exceed away team total turnovers", True
    ),
    PropId.HOME_MORE_PERSONAL_FOULS: PropSpec(
        "Home team personal fouls (excluding technicals) strictly exceed away", True
    ),
    PropId.BOTH_LEAD_Q4: PropSpec(
        "Both teams lead at some point in regulation Q4 (ties and OT excluded)", False
    ),
    PropId.BOTH_SCORE_25_Q1: PropSpec(
        "Both teams score 25 or more points in Q1", False
    ),
    PropId.ANY_PLAYER_30_PLUS_PTS: PropSpec(
        "Any player on either team scores 30 or more points", False
    ),
    PropId.ANY_PLAYER_5_PLUS_3PM: PropSpec(
        "Any player on either team makes 5 or more three-pointers", False
    ),
    PropId.LOSING_TEAM_PLAYER_25_PLUS_PTS: PropSpec(
        "Any player on the losing team scores 25 or more points", False
    ),
}

ALL_PROPS: tuple[PropId, ...] = tuple(PropId)


def to_probability_int(raw: float) -> int:
    """Convert a float probability in [0.0, 1.0] to a valid integer in [1, 99]."""
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"Expected numeric probability in [0.0, 1.0], got {raw!r}")
    if not isinstance(raw, int | float):
        raise TypeError(f"Expected float probability, got {type(raw).__name__}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Probability must be finite, got {raw!r}")
    if val < 0.0 or val > 1.0:
        raise ValueError(f"Probability {val} outside [0.0, 1.0]")
    return max(1, min(99, round(val * 100.0)))


class ForecastItem(BaseModel):
    """Single validated prop forecast in [1, 99]."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prop_id: PropId
    probability: StrictInt = Field(ge=1, le=99)


class SkippedItem(BaseModel):
    """Explicitly skipped prop with a documented reason."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prop_id: PropId
    reason: str = Field(min_length=1)


class GameForecastPayload(BaseModel):
    """Complete per-game forecast payload accounting for all 10 Schedule A props."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    game_id: str = Field(min_length=1)
    generated_at: datetime
    answers: list[ForecastItem] = Field(default_factory=list)
    skipped: list[SkippedItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_all_props_accounted(self) -> GameForecastPayload:
        seen: set[PropId] = set()
        for item in self.answers:
            if item.prop_id in seen:
                raise ValueError(f"Duplicate prop_id in payload: {item.prop_id}")
            seen.add(item.prop_id)
        for item in self.skipped:
            if item.prop_id in seen:
                raise ValueError(f"Duplicate prop_id across answers/skipped: {item.prop_id}")
            seen.add(item.prop_id)
        missing = set(ALL_PROPS) - seen
        if missing:
            missing_names = sorted(p.value for p in missing)
            raise ValueError(f"Missing Schedule A props in payload: {missing_names}")
        return self
