"""Fetch and parse historical ESPN pre-game over/under totals and officiating crews."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import random
from pathlib import Path
from statistics import median
from typing import Any

import httpx
import pandas as pd

logger = logging.getLogger(__name__)

ESPN_CORE_EVENT_BASE = (
    "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events"
)
DEFAULT_SEASONS = (2022, 2023, 2024, 2025, 2026, 2027)
ACTIVE_SEASON = 2027

_MIN_VALID_TOTAL = 170.0
_MAX_VALID_TOTAL = 290.0
_PRIORITY_BOOKS: tuple[tuple[str, ...], ...] = (
    ("draft kings", "draftkings"),
    ("espn bet",),
    ("consensus",),
    ("caesars", "mgm"),
)


def is_excluded_odds_provider(provider_name: str) -> bool:
    """Reject live in-game feeds and stale Betfair exchange snapshots."""
    low = provider_name.strip().lower()
    return "live" in low or "betfair" in low


def normalize_official_name(name: str) -> str:
    """Collapse repeated whitespace in official display names."""
    return " ".join(name.split())


def parse_core_odds_over_under(payload: dict[str, Any]) -> tuple[float | None, str | None]:
    """Extract pre-game overUnder total from ESPN core odds payload."""
    items = payload.get("items")
    if not isinstance(items, list):
        return None, None

    candidates: list[tuple[str, float]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        prov_obj = item.get("provider")
        prov_name = ""
        if isinstance(prov_obj, dict):
            prov_name = str(prov_obj.get("name") or "").strip()
        if is_excluded_odds_provider(prov_name):
            continue

        raw_ou = item.get("overUnder")
        if raw_ou is None:
            continue
        try:
            ou = float(raw_ou)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(ou) or not (_MIN_VALID_TOTAL <= ou <= _MAX_VALID_TOTAL):
            continue
        candidates.append((prov_name, ou))

    if not candidates:
        return None, None

    for tokens in _PRIORITY_BOOKS:
        for prov_name, ou in candidates:
            low = prov_name.lower()
            if any(tok in low for tok in tokens):
                return ou, prov_name

    med_ou = float(median([ou for _, ou in candidates]))
    return med_ou, candidates[0][0] if len(candidates) == 1 else "median"


def parse_core_officials(payload: dict[str, Any]) -> tuple[str, ...]:
    """Extract normalized, deduplicated official names from ESPN core officials payload."""
    items = payload.get("items")
    if not isinstance(items, list):
        return ()

    seen: set[str] = set()
    names: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_name = item.get("fullName") or item.get("displayName")
        if not raw_name:
            continue
        clean = normalize_official_name(str(raw_name))
        if clean and clean not in seen:
            seen.add(clean)
            names.append(clean)
    return tuple(names)


async def _fetch_json_with_backoff(
    client: httpx.AsyncClient,
    url: str,
    *,
    max_attempts: int = 4,
    base_delay_s: float = 0.5,
) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            resp = await client.get(url)
            if resp.status_code == 404:
                return {}
            if resp.status_code in {429, 500, 502, 503, 504}:
                raise httpx.HTTPStatusError(
                    f"Transient HTTP {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else {}
        except (httpx.HTTPError, ValueError) as exc:
            last_exc = exc
            if attempt + 1 >= max_attempts:
                break
            delay = base_delay_s * (2**attempt) + random.uniform(0.0, 0.25 * base_delay_s)
            await asyncio.sleep(delay)
    logger.warning("Failed ESPN core request %s: %s", url, last_exc)
    return {}


async def _fetch_one_game(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    gid: int,
    season: int,
) -> dict[str, Any]:
    odds_url = f"{ESPN_CORE_EVENT_BASE}/{gid}/competitions/{gid}/odds"
    off_url = f"{ESPN_CORE_EVENT_BASE}/{gid}/competitions/{gid}/officials"
    async with sem:
        odds_payload, off_payload = await asyncio.gather(
            _fetch_json_with_backoff(client, odds_url),
            _fetch_json_with_backoff(client, off_url),
        )
    ou, provider = parse_core_odds_over_under(odds_payload)
    officials = parse_core_officials(off_payload)
    return {
        "game_id": gid,
        "season": season,
        "over_under": ou,
        "over_under_provider": provider,
        "officials": "|".join(officials) if officials else None,
    }


async def _fetch_season_async(
    game_ids: list[int],
    season: int,
    *,
    max_concurrency: int = 24,
) -> pd.DataFrame:
    sem = asyncio.Semaphore(max_concurrency)
    timeout = httpx.Timeout(20.0, connect=10.0)
    limits = httpx.Limits(max_connections=max_concurrency + 4)
    async with httpx.AsyncClient(
        timeout=timeout,
        limits=limits,
        headers={"User-Agent": "Mozilla/5.0"},
    ) as client:
        rows = await asyncio.gather(
            *(_fetch_one_game(client, sem, gid, season) for gid in game_ids)
        )
    return pd.DataFrame(rows)


def fetch_espn_context_seasons(
    seasons: tuple[int, ...] = DEFAULT_SEASONS,
    raw_dir: Path = Path("data/raw"),
    *,
    refresh_active: bool = True,
    refresh_all: bool = False,
    max_concurrency: int = 24,
) -> list[Path]:
    """Fetch and idempotently cache historical ESPN overUnder totals and officials."""
    out_dir = raw_dir / "espn_context"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    for season in seasons:
        sched_path = raw_dir / "schedule" / f"{season}.parquet"
        if not sched_path.exists():
            continue
        sched = pd.read_parquet(sched_path)
        std = sched[
            (sched["season_type"] == 2)
            & (sched["status_type_completed"] == True)  # noqa: E712
            & (sched["type_abbreviation"] == "STD")
        ]
        target_gids = [int(g) for g in std["game_id"].drop_duplicates().tolist()]
        target_path = out_dir / f"{season}.parquet"

        refresh = refresh_all or (refresh_active and season == ACTIVE_SEASON)
        existing_df: pd.DataFrame | None = None
        if not refresh and target_path.exists():
            existing_df = pd.read_parquet(target_path)
            have_gids = set(int(g) for g in existing_df["game_id"].tolist())
            missing_gids = [g for g in target_gids if g not in have_gids]
        else:
            missing_gids = target_gids

        if missing_gids:
            logger.info("Fetching ESPN context for season %d (%d games)", season, len(missing_gids))
            fetched_df = asyncio.run(
                _fetch_season_async(missing_gids, season, max_concurrency=max_concurrency)
            )
            if existing_df is not None and not existing_df.empty:
                combined = pd.concat([existing_df, fetched_df], ignore_index=True)
                combined = combined.drop_duplicates(subset=["game_id"], keep="last")
            else:
                combined = fetched_df
            combined = combined.sort_values("game_id").reset_index(drop=True)
            tmp_path = target_path.with_suffix(".parquet.tmp")
            combined.to_parquet(tmp_path, index=False)
            os.replace(tmp_path, target_path)
        elif existing_df is not None:
            logger.info("Cached %s (%d games)", target_path, len(existing_df))

        if target_path.exists():
            paths.append(target_path)
    return paths


def load_espn_context_frame(
    raw_dir: Path = Path("data/raw"),
    seasons: tuple[int, ...] = DEFAULT_SEASONS,
) -> pd.DataFrame | None:
    """Load cached per-season ESPN context Parquets, or return None if unavailable."""
    frames: list[pd.DataFrame] = []
    for season in seasons:
        path = raw_dir / "espn_context" / f"{season}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates(subset=["game_id"], keep="last").reset_index(drop=True)
