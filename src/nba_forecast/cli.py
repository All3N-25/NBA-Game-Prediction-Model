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
from nba_forecast.data.fetch import DEFAULT_SEASONS, fetch_all
from nba_forecast.eval import run_walk_forward_backtest
from nba_forecast.features import build_pregame_features
from nba_forecast.labels import load_raw_and_build_labels
from nba_forecast.models.prop_models import PropSpecificEnsembleModel
from nba_forecast.sportspredict import SportsPredictClient, map_question_to_prop_id
from nba_forecast.submission import (
    DryRunSubmissionClient,
    SubmissionConfig,
    submit_slate,
)

logger = logging.getLogger(__name__)

PROCESSED_LABELS_PATH = Path("data/processed/games_and_labels.parquet")
PROCESSED_FEATURES_PATH = Path("data/processed/pregame_features.parquet")
BACKTEST_REPORT_PATH = Path("artifacts/milestone2_backtest.json")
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

    features_df, feature_names = build_pregame_features(
        games_df,
        team_box_df,
        player_box_df,
        pbp_spread_df=pbp_spread_df,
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


def _train_prop_predictions(
    slate_df: pd.DataFrame,
    prior_df: pd.DataFrame,
    feature_names: list[str],
) -> dict[str, list[int]]:
    cal_split = max(1, len(prior_df) - 400)
    train_df = prior_df.iloc[:cal_split]
    cal_df = prior_df.iloc[cal_split:]
    preds_by_prop: dict[str, list[int]] = {}
    for prop in ALL_PROPS:
        col = prop.value
        model = PropSpecificEnsembleModel(prop)
        model.fit(
            train_df[feature_names],
            train_df[col].to_numpy(dtype=int),
            cal_df[feature_names],
            cal_df[col].to_numpy(dtype=int),
        )
        preds_by_prop[col] = model.predict_ints(slate_df[feature_names]).tolist()
    return preds_by_prop


def cmd_dry_run_submit() -> int:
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
    preds_by_prop = _train_prop_predictions(slate, prior, feature_names)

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


def cmd_submit(mode: str) -> int:
    """Discover open SportsPredict markets and reconcile predictions (dry-run or live)."""
    dry_run = mode != "live"
    cfg = SubmissionConfig.from_env()
    games_df, features_df, feature_names = _load_processed()
    merged = (
        games_df.merge(features_df, on="game_id", how="inner")
        .sort_values(["game_date_time", "game_id"])
        .reset_index(drop=True)
    )
    latest_date = merged["game_date"].max()
    slate = merged[merged["game_date"] == latest_date].copy()
    prior = merged[merged["game_date"] < latest_date].copy()
    preds_by_prop = _train_prop_predictions(slate, prior, feature_names)

    # Map team abbreviations to predicted prop dict for matching SportsPredict match names
    slate_preds_by_teams: list[tuple[str, str, dict[PropId, int]]] = []
    for idx, row in enumerate(slate.itertuples(index=False)):
        prop_map = {prop: preds_by_prop[prop.value][idx] for prop in ALL_PROPS}
        slate_preds_by_teams.append(
            (str(row.home_abbreviation).upper(), str(row.away_abbreviation).upper(), prop_map)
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
        desired_by_market: dict[str, int] = {}
        for m in matches:
            if m.open_market_count == 0:
                continue
            m_name = m.name.upper()
            matched_props: dict[PropId, int] | None = None
            for home_abbr, away_abbr, prop_map in slate_preds_by_teams:
                if home_abbr in m_name and away_abbr in m_name:
                    matched_props = prop_map
                    break
            if matched_props is None:
                logger.info("No local slate forecast matched SportsPredict match %s", m.name)
                continue
            for mkt in client.list_markets(lobby.id, m.id):
                if mkt.status != "open":
                    continue
                prop_id = map_question_to_prop_id(mkt.question)
                if prop_id is None:
                    logger.warning("Skipping unrecognized market question: %s", mkt.question)
                    continue
                desired_by_market[mkt.id] = matched_props[prop_id]

        report = client.reconcile_and_submit(lobby.id, desired_by_market, dry_run=dry_run)
        print(
            f"SportsPredict reconcile (dry_run={report.dry_run}, lobby={report.lobby_id}): "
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
    sub.add_parser("dry-run-submit")
    submit_p = sub.add_parser("submit")
    submit_p.add_argument("--mode", choices=["dry-run", "live"], default="dry-run")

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
        return cmd_dry_run_submit()
    if args.command == "submit":
        return cmd_submit(args.mode)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
