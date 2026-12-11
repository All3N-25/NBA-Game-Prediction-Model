"""Pluggable odds provider protocol for optional betting-line integration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol


@dataclass(frozen=True)
class OddsSnapshot:
    """Pre-game market snapshot for a single NBA game."""

    game_id: str
    home_moneyline_prob: float | None
    spread_home: float | None
    total_points: float | None
    captured_at: datetime
    source: str


class OddsProvider(Protocol):
    """Protocol for fetching optional pre-game market odds."""

    def get_game_odds(self, game_id: str) -> OddsSnapshot | None: ...


class NullOddsProvider:
    """Default no-op odds provider when only public NBA box/PBP data is used."""

    def get_game_odds(self, game_id: str) -> OddsSnapshot | None:
        return None
