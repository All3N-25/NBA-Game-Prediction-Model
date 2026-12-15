"""Live ESPN summary context provider for pre-game odds, officials, and injuries."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx

from nba_forecast.data.espn_context import is_excluded_odds_provider, normalize_official_name
from nba_forecast.odds import OddsSnapshot
from nba_forecast.submission import with_exponential_backoff

logger = logging.getLogger(__name__)

ESPN_SUMMARY_URL = "https://site.web.api.espn.com/apis/site/v2/sports/basketball/nba/summary"


def american_moneyline_to_prob(ml: float | int | None) -> float | None:
    """Convert American moneyline odds to raw implied probability (before vig removal)."""
    if ml is None:
        return None
    val = float(ml)
    if val == 0.0:
        return None
    if val < 0.0:
        return (-val) / (-val + 100.0)
    return 100.0 / (val + 100.0)


def normalize_espn_summary(game_id: str, payload: dict[str, Any]) -> EspnGameContext:
    """Parse ESPN summary JSON into normalized pre-game odds, officials, and out players."""
    odds: OddsSnapshot | None = None
    pickcenter = payload.get("pickcenter")
    if isinstance(pickcenter, list) and pickcenter:
        first: dict[str, Any] = {}
        for entry in pickcenter:
            if not isinstance(entry, dict):
                continue
            prov_name = str((entry.get("provider") or {}).get("name") or "")
            if not is_excluded_odds_provider(prov_name):
                first = entry
                break
        if first:
            raw_spread = first.get("spread")
            # ESPN positive spread means home is underdog; normalize so positive = home favored
            spread_home_fav = -float(raw_spread) if raw_spread is not None else None
            raw_total = first.get("overUnder")
            total_pts = float(raw_total) if raw_total is not None else None
            if total_pts is not None and not (170.0 <= total_pts <= 290.0):
                total_pts = None

            home_odds = first.get("homeTeamOdds") or {}
            away_odds = first.get("awayTeamOdds") or {}
            p_h_raw = american_moneyline_to_prob(home_odds.get("moneyLine"))
            p_a_raw = american_moneyline_to_prob(away_odds.get("moneyLine"))
            home_ml_prob: float | None = None
            if p_h_raw is not None and p_a_raw is not None and (p_h_raw + p_a_raw) > 0.0:
                home_ml_prob = p_h_raw / (p_h_raw + p_a_raw)
            elif p_h_raw is not None:
                home_ml_prob = p_h_raw

            provider = (first.get("provider") or {}).get("name", "espn_pickcenter")
            if spread_home_fav is not None or total_pts is not None or home_ml_prob is not None:
                odds = OddsSnapshot(
                    game_id=str(game_id),
                    home_moneyline_prob=home_ml_prob,
                    spread_home=spread_home_fav,
                    total_points=total_pts,
                    captured_at=datetime.now(UTC),
                    source=str(provider),
                )

    game_info = payload.get("gameInfo") or {}
    raw_officials = game_info.get("officials") or []
    officials_list: list[str] = []
    for o in raw_officials:
        if isinstance(o, dict) and o.get("displayName"):
            clean = normalize_official_name(str(o["displayName"]))
            if clean:
                officials_list.append(clean)
    officials = tuple(officials_list)

    out_ids: set[int] = set()
    raw_injuries = payload.get("injuries") or []
    for team_entry in raw_injuries:
        if not isinstance(team_entry, dict):
            continue
        for inj in team_entry.get("injuries") or []:
            if not isinstance(inj, dict):
                continue
            status = str(inj.get("status", "")).strip().lower()
            if status in {"out", "doubtful"}:
                athlete = inj.get("athlete") or {}
                aid = athlete.get("id")
                if aid is not None:
                    try:
                        out_ids.add(int(aid))
                    except (TypeError, ValueError):
                        pass

    return EspnGameContext(
        game_id=str(game_id),
        odds=odds,
        officials=officials,
        injured_out_athlete_ids=frozenset(out_ids),
    )


@dataclass(frozen=True)
class EspnGameContext:
    """Pre-game live context extracted from ESPN summary endpoint."""

    game_id: str
    odds: OddsSnapshot | None
    officials: tuple[str, ...]
    injured_out_athlete_ids: frozenset[int]


class EspnLiveContextProvider:
    """Live ESPN summary fetcher implementing OddsProvider with graceful degradation."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._http = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds),
            headers={"User-Agent": "Mozilla/5.0"},
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> EspnLiveContextProvider:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def get_game_context(self, game_id: str) -> EspnGameContext | None:
        try:
            def _fetch() -> dict[str, Any]:
                resp = self._http.get(ESPN_SUMMARY_URL, params={"event": str(game_id)})
                resp.raise_for_status()
                data = resp.json()
                return data if isinstance(data, dict) else {}

            payload = with_exponential_backoff(_fetch, max_attempts=3, base_delay_s=0.5)
            return normalize_espn_summary(str(game_id), payload)
        except Exception as exc:
            logger.warning("Failed fetching ESPN context for %s: %s", game_id, exc)
            return None

    def get_game_odds(self, game_id: str) -> OddsSnapshot | None:
        ctx = self.get_game_context(game_id)
        return ctx.odds if ctx is not None else None
