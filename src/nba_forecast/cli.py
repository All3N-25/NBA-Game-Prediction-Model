"""CLI entrypoint for fetch, build-dataset, backtest, dry-run-submit, and live submit."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_forecast.contracts import ALL_PROPS, ForecastItem, GameForecastPayload, PropId
from nba_forecast.data.espn_context import load_espn_context_frame
from nba_forecast.data.espn_live import EspnLiveContextProvider
from nba_forecast.data.fetch import DEFAULT_SEASONS, fetch_all
from nba_forecast.eval import AUX_GAME_COLUMNS, run_walk_forward_backtest
from nba_forecast.features import build_pregame_features
from nba_forecast.inference import (
    UpcomingMatch,
    build_upcoming_features,
    filter_matches_within_hours,
)
from nba_forecast.labels import load_raw_and_build_labels
from nba_forecast.models.m3_models import M3PropModel
from nba_forecast.models.m4_models import M4PropModel
from nba_forecast.models.m5_models import M5PropModel
from nba_forecast.models.prop_models import PropSpecificEnsembleModel
from nba_forecast.sportspredict import (
    SportsPredictClient,
    map_question_to_prop_id,
    parse_match_teams,
)
from nba_forecast.submission import (
    DryRunSubmissionClient,
    SubmissionConfig,
    submit_slate,
)

logger = logging.getLogger(__name__)

PROCESSED_LABELS_PATH = Path("data/processed/games_and_labels.parquet")
PROCESSED_FEATURES_PATH = Path("data/processed/pregame_features.parquet")
BACKTEST_REPORT_PATH = Path("artifacts/milestone5_backtest.json")
M4_BACKTEST_REPORT_PATH = Path("artifacts/milestone4_backtest.json")
M3_BACKTEST_REPORT_PATH = Path("artifacts/milestone3_backtest.json")
M2_BACKTEST_REPORT_PATH = Path("artifacts/milestone2_backtest.json")
M1_BACKTEST_REPORT_PATH = Path("artifacts/milestone1_backtest.json")
DRY_RUN_OUTPUT_PATH = Path("artifacts/dry_run_submissions.json")


def _load_pbp_spread_frame(raw_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for season in DEFAULT_SEASONS:
        pbp = pd.read_parquet(
            raw_dir / "pbp" / f"{season}.parquet",
            columns=["game_id", "season_type", "home_team_spread"],
        )
        pbp = pbp[pbp["season_type"] == 2].groupby("game_id", as_index=False).first()
        frames.append(pbp[["game_id", "home_team_spread"]])
    return pd.concat(frames, ignore_index=True)


def cmd_build_dataset(
    raw_dir: Path = Path("data/raw"),
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Build Schedule A labels and strictly causal pre-game features."""
    games_df = load_raw_and_build_labels(seasons=DEFAULT_SEASONS, raw_dir=raw_dir)
    tb_frames = [pd.read_parquet(raw_dir / "team_box" / f"{s}.parquet") for s in DEFAULT_SEASONS]
    pb_frames = [pd.read_parquet(raw_dir / "player_box" / f"{s}.parquet") for s in DEFAULT_SEASONS]
    team_box_df = pd.concat(tb_frames, ignore_index=True)
    player_box_df = pd.concat(pb_frames, ignore_index=True)
    pbp_spread_df = _load_pbp_spread_frame(raw_dir)
    espn_context_df = load_espn_context_frame(raw_dir)

    features_df, feature_names = build_pregame_features(
        games_df,
        team_box_df,
        player_box_df,
        pbp_spread_df=pbp_spread_df,
        espn_context_df=espn_context_df,
    )
    PROCESSED_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = PROCESSED_FEATURES_PATH.with_suffix(".parquet.tmp")
    features_df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, PROCESSED_FEATURES_PATH)
    print(f"Built {len(games_df)} games and {len(feature_names)} causal features.")
    return games_df, features_df, feature_names


def _load_processed() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    if not PROCESSED_LABELS_PATH.exists() or not PROCESSED_FEATURES_PATH.exists():
        return cmd_build_dataset()
    games_df = pd.read_parquet(PROCESSED_LABELS_PATH)
    features_df = pd.read_parquet(PROCESSED_FEATURES_PATH)
    feature_names = [c for c in features_df.columns if c != "game_id"]
    return games_df, features_df, feature_names


def cmd_backtest() -> dict:
    """Run monthly chronological walk-forward backtest and compare against Milestone 1."""
    games_df, features_df, feature_names = _load_processed()
    report = run_walk_forward_backtest(games_df, features_df, feature_names)
    BACKTEST_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = BACKTEST_REPORT_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, BACKTEST_REPORT_PATH)

    m1_data: dict | None = None
    if M1_BACKTEST_REPORT_PATH.exists():
        m1_data = json.loads(M1_BACKTEST_REPORT_PATH.read_text(encoding="utf-8"))

    print(f"Folds ({len(report['fold_months'])}): {', '.join(report['fold_months'])}")
    for model_name, data in report["models"].items():
        ov = data["overall"]
        print(
            f"\n=== {model_name} | mean_brier_int={ov['mean_brier_int']:.6f} "
            f"| mean_ece={ov['mean_ece_10']:.5f} "
            f"| mean_skill_pts={ov['mean_skill_pts_vs_clim']:+.4f} "
            f"| total_skill_pts={ov['total_skill_pts_vs_clim']:+.2f} ==="
        )
        for prop, metrics in data["per_prop"].items():
            m1_delta = ""
            if m1_data and model_name == "m2_prop_ensemble":
                m1_lgbm = m1_data["models"]["calibrated_lgbm"]["per_prop"][prop]["brier_int"]
                delta_pts = (m1_lgbm - metrics["brier_int"]) * 100.0
                m1_delta = f" vs_M1_lgbm={delta_pts:+.3f}pts"
            print(
                f"  {prop:32s} brier={metrics['brier_int']:.5f} "
                f"ece={metrics['ece_10']:.4f} skill_pts={metrics['skill_pts_vs_clim']:+.3f}"
                f"{m1_delta}"
            )
    return report


def split_train_cal_by_date(
    prior_df: pd.DataFrame,
    *,
    cal_window_games: int = 400,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split prior games into (train_df, cal_df) on a strict calendar-date boundary."""
    if len(prior_df) <= 1:
        return prior_df, prior_df
    if "game_date" not in prior_df.columns:
        cal_split = max(1, len(prior_df) - cal_window_games)
        return prior_df.iloc[:cal_split], prior_df.iloc[cal_split:]

    sort_cols = [c for c in ("game_date_time", "game_date", "game_id") if c in prior_df.columns]
    ordered = (
        prior_df.sort_values(sort_cols).reset_index(drop=True)
        if sort_cols
        else prior_df.reset_index(drop=True)
    )
    dates = pd.to_datetime(ordered["game_date"]).dt.tz_localize(None)
    if len(ordered) > cal_window_games:
        cal_boundary_date = dates.iloc[-cal_window_games]
        train_df = ordered[dates < cal_boundary_date]
        cal_df = ordered[dates >= cal_boundary_date]
        if not train_df.empty and not cal_df.empty:
            assert dates.loc[train_df.index].max() < dates.loc[cal_df.index].min()
            return train_df, cal_df

    unique_dates = sorted(dates.unique())
    if len(unique_dates) >= 2:
        split_date = unique_dates[max(1, len(unique_dates) // 2)]
        train_df = ordered[dates < split_date]
        cal_df = ordered[dates >= split_date]
        if not train_df.empty and not cal_df.empty:
            return train_df, cal_df

    cal_split = max(1, len(ordered) - cal_window_games)
    return ordered.iloc[:cal_split], ordered.iloc[cal_split:]


def _train_prop_predictions(
    slate_df: pd.DataFrame,
    prior_df: pd.DataFrame,
    feature_names: list[str],
    *,
    model_choice: str = "m5",
) -> dict[str, list[int]]:
    train_df, cal_df = split_train_cal_by_date(prior_df, cal_window_games=400)
    aux_cols = [c for c in AUX_GAME_COLUMNS if c in prior_df.columns]
    preds_by_prop: dict[str, list[int]] = {}
    for prop in ALL_PROPS:
        col = prop.value
        if model_choice == "m2":
            model = PropSpecificEnsembleModel(prop)
            model.fit(
                train_df[feature_names],
                train_df[col].to_numpy(dtype=int),
                cal_df[feature_names],
                cal_df[col].to_numpy(dtype=int),
            )
        else:
            if model_choice == "m3":
                model = M3PropModel(prop)
            elif model_choice == "m4":
                model = M4PropModel(prop)
            else:
                model = M5PropModel(prop)
            if aux_cols:
                model.fit_with_aux(
                    train_df[feature_names],
                    train_df[col].to_numpy(dtype=int),
                    cal_df[feature_names],
                    cal_df[col].to_numpy(dtype=int),
                    aux_train=train_df[aux_cols],
                    aux_cal=cal_df[aux_cols],
                )
            else:
                model.fit(
                    train_df[feature_names],
                    train_df[col].to_numpy(dtype=int),
                    cal_df[feature_names],
                    cal_df[col].to_numpy(dtype=int),
                )
        preds_by_prop[col] = model.predict_ints(slate_df[feature_names]).tolist()
    return preds_by_prop


def cmd_dry_run_submit(model_choice: str = "m5") -> int:
    """Train on prior games, forecast latest slate, and run DryRunSubmissionClient twice."""
    games_df, features_df, feature_names = _load_processed()
    merged = (
        games_df.merge(features_df, on="game_id", how="inner")
        .sort_values(["game_date_time", "game_id"])
        .reset_index(drop=True)
    )
    latest_date = merged["game_date"].max()
    slate = merged[merged["game_date"] == latest_date].copy()
    prior = merged[merged["game_date"] < latest_date].copy()
    preds_by_prop = _train_prop_predictions(slate, prior, feature_names, model_choice=model_choice)

    now = datetime.now(UTC)
    payloads: list[GameForecastPayload] = []
    for idx, row in enumerate(slate.itertuples(index=False)):
        answers = [
            ForecastItem(prop_id=prop, probability=preds_by_prop[prop.value][idx])
            for prop in ALL_PROPS
        ]
        payloads.append(
            GameForecastPayload(game_id=str(row.game_id), generated_at=now, answers=answers)
        )

    client = DryRunSubmissionClient(DRY_RUN_OUTPUT_PATH)
    rep1 = submit_slate(client, payloads)
    snap1 = DRY_RUN_OUTPUT_PATH.read_text(encoding="utf-8")
    rep2 = submit_slate(client, payloads)
    snap2 = DRY_RUN_OUTPUT_PATH.read_text(encoding="utf-8")
    if snap1 != snap2:
        raise RuntimeError("DryRunSubmissionClient output was not idempotent across re-runs!")
    print(
        f"Dry-run submitted {rep1.succeeded}/{rep1.total_games} games for {latest_date.date()} "
        f"(idempotent re-run verified: {rep2.succeeded}/{rep2.total_games})."
    )
    return 0 if rep1.failed == 0 and rep2.failed == 0 else 1


def cmd_submit(
    mode: str,
    raw_dir: Path = Path("data/raw"),
    *,
    model_choice: str = "m5",
    within_hours: float | None = None,
) -> int:
    """Discover open SportsPredict matches, build upcoming features, and reconcile."""
    dry_run = mode != "live"
    cfg = SubmissionConfig.from_env()
    games_df, features_df, feature_names = _load_processed()
    merged = (
        games_df.merge(features_df, on="game_id", how="inner")
        .sort_values(["game_date_time", "game_id"])
        .reset_index(drop=True)
    )

    with SportsPredictClient(cfg) as client:
        event = client.find_active_probability_event()
        if event is None:
            print("No active probability event found.")
            return 1
        lobbies = client.list_lobbies(event.id)
        if not lobbies:
            print(f"No lobbies found for event {event.id}.")
            return 1
        lobby = lobbies[0]
        if not lobby.joined and not dry_run:
            client.join_lobby(lobby.id)
        matches = client.list_matches(event.id, lobby.id)

        upcoming_matches: list[UpcomingMatch] = []
        match_by_id: dict[str, UpcomingMatch] = {}
        for m in matches:
            if m.open_market_count == 0:
                continue
            teams = parse_match_teams(m.name)
            if teams is None:
                logger.warning("Could not parse Home vs Away from match %r", m.name)
                continue
            home_team, away_team = teams
            close_dt = (
                datetime.fromisoformat(m.closing_time.replace("Z", "+00:00"))
                if m.closing_time
                else datetime.now(UTC)
            )
            um = UpcomingMatch(
                match_id=m.id,
                name=m.name,
                home_team=home_team,
                away_team=away_team,
                closing_time=close_dt,
            )
            upcoming_matches.append(um)
            match_by_id[m.id] = um

        if within_hours is not None:
            upcoming_matches = filter_matches_within_hours(upcoming_matches, within_hours)
            match_by_id = {um.match_id: um for um in upcoming_matches}

        if not upcoming_matches:
            if within_hours is not None:
                print(
                    f"No open matches found in SportsPredict lobby closing within "
                    f"{within_hours:g}h."
                )
            else:
                print("No open matches found in SportsPredict lobby.")
            return 0

        tb_frames = [
            pd.read_parquet(raw_dir / "team_box" / f"{s}.parquet") for s in DEFAULT_SEASONS
        ]
        pb_frames = [
            pd.read_parquet(raw_dir / "player_box" / f"{s}.parquet") for s in DEFAULT_SEASONS
        ]
        team_box_df = pd.concat(tb_frames, ignore_index=True)
        player_box_df = pd.concat(pb_frames, ignore_index=True)
        pbp_spread_df = _load_pbp_spread_frame(raw_dir)
        espn_context_df = load_espn_context_frame(raw_dir)
        sched_2027_df = pd.read_parquet(raw_dir / "schedule" / "2027.parquet")

        with EspnLiveContextProvider(timeout_seconds=6.0) as espn_provider:
            up_feats_df = build_upcoming_features(
                upcoming_matches,
                games_df,
                team_box_df,
                player_box_df,
                pbp_spread_df,
                sched_2027_df,
                espn_provider=espn_provider,
                espn_context_df=espn_context_df,
            )

        if up_feats_df.empty:
            print("No upcoming matches resolved to NBA team features.")
            return 1

        preds_by_prop = _train_prop_predictions(
            up_feats_df, merged, feature_names, model_choice=model_choice
        )
        preds_by_match: dict[str, dict[PropId, int]] = {}
        for idx, row in enumerate(up_feats_df.itertuples(index=False)):
            preds_by_match[str(row.match_id)] = {
                prop: preds_by_prop[prop.value][idx] for prop in ALL_PROPS
            }

        desired_by_market: dict[str, int] = {}
        unrecognized = 0
        for match_id, prop_map in preds_by_match.items():
            um = match_by_id[match_id]
            for mkt in client.list_markets(lobby.id, match_id):
                if mkt.status != "open":
                    continue
                prop_id = map_question_to_prop_id(
                    mkt.question,
                    home_team=um.home_team,
                    away_team=um.away_team,
                )
                if prop_id is None:
                    unrecognized += 1
                    logger.warning(
                        "Skipping unrecognized market question for %s: %s",
                        um.name,
                        mkt.question,
                    )
                    continue
                desired_by_market[mkt.id] = prop_map[prop_id]

        logger.info(
            "Prepared %d markets across %d/%d open matches (%d unrecognized)",
            len(desired_by_market),
            len(preds_by_match),
            len(upcoming_matches),
            unrecognized,
        )
        report = client.reconcile_and_submit(lobby.id, desired_by_market, dry_run=dry_run)
        print(
            f"SportsPredict reconcile (dry_run={report.dry_run}, lobby={report.lobby_id}, "
            f"matches={len(preds_by_match)}/{len(upcoming_matches)}): "
            f"created={report.created}, updated={report.updated}, "
            f"unchanged={report.unchanged}, skipped_invalid={report.skipped_invalid}, "
            f"failed={report.failed}"
        )
        return 0 if report.failed == 0 else 1


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="nba-forecast")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch")
    sub.add_parser("build-dataset")
    sub.add_parser("backtest")
    dry_p = sub.add_parser("dry-run-submit")
    dry_p.add_argument("--model", choices=["m5", "m4", "m3", "m2"], default="m5")
    submit_p = sub.add_parser("submit")
    submit_p.add_argument("--mode", choices=["dry-run", "live"], default="dry-run")
    submit_p.add_argument("--model", choices=["m5", "m4", "m3", "m2"], default="m5")
    submit_p.add_argument(
        "--within-hours",
        type=float,
        default=None,
        help="Only include open matches closing within the next N hours.",
    )

    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch_all()
        return 0
    if args.command == "build-dataset":
        cmd_build_dataset()
        return 0
    if args.command == "backtest":
        cmd_backtest()
        return 0
    if args.command == "dry-run-submit":
        return cmd_dry_run_submit(model_choice=args.model)
    if args.command == "submit":
        if args.within_hours is not None and args.within_hours <= 0.0:
            parser.error("--within-hours must be > 0")
        return cmd_submit(args.mode, model_choice=args.model, within_hours=args.within_hours)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
