"""Fetch multi-season NBA schedule, box score, and PBP Parquet files from sportsdataverse."""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import httpx
import pyarrow.parquet as pq

from nba_forecast.data.espn_context import fetch_espn_context_seasons
from nba_forecast.submission import with_exponential_backoff

logger = logging.getLogger(__name__)

BASE_RELEASE_URL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
DEFAULT_SEASONS = (2022, 2023, 2024, 2025, 2026, 2027)
ACTIVE_SEASON = 2027


@dataclass(frozen=True)
class DatasetSpec:
    """Mapping from local dataset name to sportsdataverse release tag and filename prefix."""

    name: str
    tag: str
    prefix: str


DATASETS: dict[str, DatasetSpec] = {
    "schedule": DatasetSpec("schedule", "espn_nba_schedules", "nba_schedule"),
    "team_box": DatasetSpec("team_box", "espn_nba_team_boxscores", "team_box"),
    "player_box": DatasetSpec("player_box", "espn_nba_player_boxscores", "player_box"),
    "pbp": DatasetSpec("pbp", "espn_nba_pbp", "play_by_play"),
}


def build_asset_url(spec: DatasetSpec, season: int) -> str:
    return f"{BASE_RELEASE_URL}/{spec.tag}/{spec.prefix}_{season}.parquet"


def _is_valid_parquet(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        pq.read_schema(path)
        return True
    except Exception:
        return False


def download_season_parquet(
    client: httpx.Client,
    spec: DatasetSpec,
    season: int,
    raw_dir: Path,
    *,
    refresh: bool = False,
) -> Path:
    """Download one season Parquet atomically and idempotently."""
    target = raw_dir / spec.name / f"{season}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not refresh and _is_valid_parquet(target):
        logger.info("Cached %s", target)
        return target

    url = build_asset_url(spec, season)
    tmp_path = target.with_suffix(".parquet.tmp")

    def _do_fetch() -> None:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    fh.write(chunk)

    with_exponential_backoff(_do_fetch, max_attempts=4, base_delay_s=1.0)
    if not _is_valid_parquet(tmp_path):
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"Downloaded invalid Parquet from {url}")
    os.replace(tmp_path, target)
    logger.info("Fetched %s -> %s (%d bytes)", url, target, target.stat().st_size)
    return target


def fetch_all(
    seasons: tuple[int, ...] = DEFAULT_SEASONS,
    raw_dir: Path = Path("data/raw"),
    *,
    refresh_active: bool = True,
    refresh_all: bool = False,
    include_espn_context: bool = True,
) -> list[Path]:
    """Fetch all 4 NBA datasets (and optionally ESPN odds/officials) across requested seasons."""
    downloaded: list[Path] = []
    timeout = httpx.Timeout(60.0, connect=15.0)
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        for season in seasons:
            refresh = refresh_all or (refresh_active and season == ACTIVE_SEASON)
            for spec in DATASETS.values():
                path = download_season_parquet(
                    client, spec, season, raw_dir, refresh=refresh
                )
                downloaded.append(path)
    if include_espn_context:
        downloaded.extend(
            fetch_espn_context_seasons(
                seasons=seasons,
                raw_dir=raw_dir,
                refresh_active=refresh_active,
                refresh_all=refresh_all,
            )
        )
    return downloaded


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Fetch sportsdataverse NBA Parquet datasets.")
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEASONS),
        help="Seasons to fetch (e.g. 2022 2023 2024 2025 2026 2027)",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--refresh-all", action="store_true")
    args = parser.parse_args(argv)
    paths = fetch_all(
        seasons=tuple(args.seasons),
        raw_dir=args.raw_dir,
        refresh_all=args.refresh_all,
    )
    print(f"Ready: {len(paths)} parquet files in {args.raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
