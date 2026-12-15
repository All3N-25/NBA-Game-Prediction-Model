"""Strictly causal pre-game feature generation for upcoming live SportsPredict matches."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from nba_forecast.contracts import PropId
from nba_forecast.data.espn_live import EspnLiveContextProvider
from nba_forecast.features import build_pregame_features
from nba_forecast.sportspredict import canonical_team_name

logger = logging.getLogger(__name__)
NBA_EASTERN_TZ = ZoneInfo("America/New_York")


def _to_utc_timestamp(dt: datetime) -> pd.Timestamp:
    ts = pd.Timestamp(dt)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _to_nba_game_date(dt: datetime | pd.Timestamp) -> pd.Timestamp:
    """Convert tip-off timestamp to naive US Eastern NBA game date matching historical labels."""
    ts_utc = _to_utc_timestamp(dt) if not isinstance(dt, pd.Timestamp) else (
        dt.tz_localize("UTC") if dt.tzinfo is None else dt.tz_convert("UTC")
    )
    et_dt = ts_utc.tz_convert(NBA_EASTERN_TZ)
    return pd.Timestamp(et_dt.date())


@dataclass(frozen=True)
class UpcomingMatch:
    """Open SportsPredict match parsed into home/away teams and tip-off window."""

    match_id: str
    name: str
    home_team: str
    away_team: str
    closing_time: datetime
    espn_game_id: int | None = None


def filter_matches_within_hours(
    upcoming_matches: list[UpcomingMatch],
    within_hours: float | None,
    *,
    now: datetime | None = None,
) -> list[UpcomingMatch]:
    """Filter upcoming matches to those closing within the next N hours."""
    if within_hours is None:
        return list(upcoming_matches)
    if within_hours <= 0.0:
        raise ValueError("within_hours must be > 0")
    ref_now = now if now is not None else datetime.now(UTC)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=UTC)
    else:
        ref_now = ref_now.astimezone(UTC)
    cutoff = ref_now + timedelta(hours=within_hours)

    filtered: list[UpcomingMatch] = []
    for m in upcoming_matches:
        close_dt = m.closing_time
        if close_dt.tzinfo is None:
            close_dt = close_dt.replace(tzinfo=UTC)
        else:
            close_dt = close_dt.astimezone(UTC)
        if close_dt <= cutoff:
            filtered.append(m)
    return filtered


def build_team_name_lookup(schedule_df: pd.DataFrame) -> dict[str, tuple[int, str]]:
    """Map canonical team display names to (team_id, abbreviation) from standard NBA games."""
    std = schedule_df[
        (schedule_df["season_type"] == 2) & (schedule_df["type_abbreviation"] == "STD")
    ]
    lookup: dict[str, tuple[int, str]] = {}
    for row in std.itertuples(index=False):
        h_name = canonical_team_name(str(row.home_display_name))
        a_name = canonical_team_name(str(row.away_display_name))
        lookup[h_name] = (int(row.home_id), str(row.home_abbreviation))
        lookup[a_name] = (int(row.away_id), str(row.away_abbreviation))
    return lookup


def resolve_upcoming_espn_game_id(
    home_id: int,
    away_id: int,
    closing_time: datetime,
    schedule_df: pd.DataFrame,
    *,
    exclude_game_ids: set[int] | None = None,
) -> int | None:
    """Find the closest uncompleted regular-season ESPN game_id for exact (home_id, away_id)."""
    unplayed = schedule_df[
        (schedule_df["season_type"] == 2)
        & (schedule_df["status_type_completed"] == False)  # noqa: E712
    ]
    if exclude_game_ids:
        unplayed = unplayed[~unplayed["game_id"].isin(exclude_game_ids)]
    if unplayed.empty:
        return None
    target_date = _to_nba_game_date(closing_time)
    target_utc = _to_utc_timestamp(closing_time)
    cand = unplayed[
        (unplayed["home_id"] == home_id) & (unplayed["away_id"] == away_id)
    ].copy()
    if cand.empty:
        return None
    cand["date_diff"] = (
        pd.to_datetime(cand["game_date"]).dt.tz_localize(None) - target_date
    ).abs().dt.days
    cand = cand[cand["date_diff"] <= 2]
    if cand.empty:
        return None
    if "game_date_time" in cand.columns:
        cand_dt = pd.to_datetime(cand["game_date_time"], utc=True, errors="coerce")
        cand["time_diff_s"] = (cand_dt - target_utc).abs().dt.total_seconds().fillna(1e12)
        cand = cand.sort_values(["date_diff", "time_diff_s", "game_id"])
    else:
        cand = cand.sort_values(["date_diff", "game_id"])
    return int(cand.iloc[0]["game_id"])


def _partition_team_disjoint_batches(stub_rows: list[dict]) -> list[list[dict]]:
    """Pack upcoming stubs into batches where no team appears more than once per batch.

    Running build_pregame_features separately per team-disjoint batch against completed
    historical games prevents multi-day dummy-zero stubs from contaminating Elo, rest_days,
    is_b2b, games_last_7d, or shifted rolling stats of a team's later upcoming game.
    """
    batches: list[list[dict]] = []
    batch_teams: list[set[int]] = []
    for row in stub_rows:
        hid = int(row["home_id"])
        aid = int(row["away_id"])
        placed = False
        for batch, teams in zip(batches, batch_teams, strict=True):
            if hid not in teams and aid not in teams:
                batch.append(row)
                teams.add(hid)
                teams.add(aid)
                placed = True
                break
        if not placed:
            batches.append([row])
            batch_teams.append({hid, aid})
    return batches


def build_upcoming_features(
    upcoming_matches: list[UpcomingMatch],
    historical_games_df: pd.DataFrame,
    team_box_df: pd.DataFrame,
    player_box_df: pd.DataFrame,
    pbp_spread_df: pd.DataFrame,
    schedule_2027_df: pd.DataFrame,
    *,
    espn_provider: EspnLiveContextProvider | None = None,
    espn_context_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build causal pre-game features for upcoming matches appended after historical games."""
    if not upcoming_matches:
        return pd.DataFrame()

    team_lookup = build_team_name_lookup(schedule_2027_df)
    hist_max_dt = pd.to_datetime(historical_games_df["game_date_time"], utc=True).max()
    hist_season = int(historical_games_df["season"].max())

    stub_rows: list[dict] = []
    match_id_by_game_id: dict[int, str] = {}
    ordered_gids: list[int] = []
    used_game_ids: set[int] = set(int(g) for g in historical_games_df["game_id"].unique())
    live_spreads: list[dict] = []
    live_contexts: list[dict] = []
    injured_out_by_game: dict[int, frozenset[int]] = {}
    synth_id = -1

    for m in upcoming_matches:
        h_info = team_lookup.get(canonical_team_name(m.home_team))
        a_info = team_lookup.get(canonical_team_name(m.away_team))
        if h_info is None or a_info is None:
            logger.warning(
                "Could not resolve team IDs for match %s (home=%r, away=%r)",
                m.name,
                m.home_team,
                m.away_team,
            )
            continue
        home_id, home_abbr = h_info
        away_id, away_abbr = a_info

        espn_gid = m.espn_game_id or resolve_upcoming_espn_game_id(
            home_id,
            away_id,
            m.closing_time,
            schedule_2027_df,
            exclude_game_ids=used_game_ids,
        )
        if espn_gid is None or espn_gid in used_game_ids:
            if espn_gid is not None:
                logger.warning(
                    "ESPN game_id collision (%s) for match %s; assigning synthetic id",
                    espn_gid,
                    m.match_id,
                )
            while synth_id in used_game_ids:
                synth_id -= 1
            gid = synth_id
            synth_id -= 1
        else:
            gid = espn_gid
        used_game_ids.add(gid)

        # Guarantee upcoming stub sorts strictly after all completed historical games
        dt_utc = _to_utc_timestamp(m.closing_time)
        if pd.notna(hist_max_dt) and dt_utc <= hist_max_dt:
            dt_utc = hist_max_dt + pd.Timedelta(hours=1)
        game_date_et = _to_nba_game_date(dt_utc)

        if espn_provider is not None and espn_gid is not None and espn_gid == gid:
            ctx = espn_provider.get_game_context(str(espn_gid))
            if ctx is not None:
                if ctx.odds is not None and ctx.odds.spread_home is not None:
                    live_spreads.append(
                        {"game_id": gid, "home_team_spread": float(ctx.odds.spread_home)}
                    )
                live_ou = ctx.odds.total_points if ctx.odds is not None else None
                live_offs = "|".join(ctx.officials) if ctx.officials else None
                if live_ou is not None or live_offs is not None:
                    live_contexts.append(
                        {
                            "game_id": gid,
                            "over_under": live_ou,
                            "officials": live_offs,
                        }
                    )
                if ctx.injured_out_athlete_ids:
                    injured_out_by_game[gid] = ctx.injured_out_athlete_ids

        match_id_by_game_id[gid] = m.match_id
        ordered_gids.append(gid)
        stub_rows.append(
            {
                "game_id": gid,
                "season": hist_season,
                "game_date": game_date_et,
                "game_date_time": dt_utc,
                "home_id": home_id,
                "away_id": away_id,
                "home_abbreviation": home_abbr,
                "away_abbreviation": away_abbr,
                "home_score": 0,
                "away_score": 0,
                "neutral_site": False,
                PropId.HOME_WIN.value: 0,
                "home_q1_pts": 0.0,
                "away_q1_pts": 0.0,
                "home_bench_pts": 0.0,
                "away_bench_pts": 0.0,
                PropId.BOTH_LEAD_Q4.value: 0,
                "q3_abs_margin": 0.0,
            }
        )

    if not stub_rows:
        return pd.DataFrame()

    spread_df = pbp_spread_df.copy()
    if live_spreads:
        live_sp_df = pd.DataFrame(live_spreads)
        spread_df = spread_df[~spread_df["game_id"].isin(set(live_sp_df["game_id"]))]
        spread_df = pd.concat([spread_df, live_sp_df], ignore_index=True)

    ctx_df = espn_context_df.copy() if espn_context_df is not None else None
    if live_contexts:
        live_ctx_df = pd.DataFrame(live_contexts)
        if ctx_df is not None and not ctx_df.empty:
            ctx_df = ctx_df[~ctx_df["game_id"].isin(set(live_ctx_df["game_id"]))]
            ctx_df = pd.concat([ctx_df, live_ctx_df], ignore_index=True)
        else:
            ctx_df = live_ctx_df

    batches = _partition_team_disjoint_batches(stub_rows)
    batch_frames: list[pd.DataFrame] = []
    for batch in batches:
        batch_stub_df = pd.DataFrame(batch)
        batch_gids = set(int(r["game_id"]) for r in batch)
        combined_games = pd.concat(
            [historical_games_df[batch_stub_df.columns], batch_stub_df],
            ignore_index=True,
        )
        batch_inj = {g: injured_out_by_game[g] for g in batch_gids if g in injured_out_by_game}
        all_feats, _ = build_pregame_features(
            combined_games,
            team_box_df,
            player_box_df,
            pbp_spread_df=spread_df,
            injured_out_by_game=batch_inj,
            espn_context_df=ctx_df,
        )
        batch_frames.append(all_feats[all_feats["game_id"].isin(batch_gids)].copy())

    up_feats = pd.concat(batch_frames, ignore_index=True)
    order_map = {gid: idx for idx, gid in enumerate(ordered_gids)}
    up_feats = (
        up_feats.assign(_order=up_feats["game_id"].map(order_map))
        .sort_values("_order")
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )
    up_feats["match_id"] = up_feats["game_id"].map(match_id_by_game_id)
    return up_feats
