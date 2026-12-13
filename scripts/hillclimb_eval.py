"""Frozen 17-fold chronological Brier hillclimb harness."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from nba_forecast.contracts import ALL_PROPS
from nba_forecast.eval import RecentClimatologyModel, run_walk_forward_backtest
from nba_forecast.models.baselines import ClimatologyModel
from nba_forecast.models.m3_models import M3PropModel
from nba_forecast.models.prop_models import PropSpecificEnsembleModel

LABELS_PATH = Path("data/processed/games_and_labels.parquet")
FEATURES_PATH = Path("data/processed/pregame_features.parquet")


def main() -> int:
    t0 = time.perf_counter()
    games_df = pd.read_parquet(LABELS_PATH)
    features_df = pd.read_parquet(FEATURES_PATH)
    feature_names = [c for c in features_df.columns if c != "game_id"]

    report = run_walk_forward_backtest(
        games_df,
        features_df,
        feature_names,
        model_factories={
            "climatology": ClimatologyModel,
            "recent_400_clim": RecentClimatologyModel,
            "m2_prop_ensemble": PropSpecificEnsembleModel,
            "m3_prop_model": M3PropModel,
        },
    )
    elapsed = time.perf_counter() - t0

    m2 = report["models"]["m2_prop_ensemble"]
    m3 = report["models"]["m3_prop_model"]
    r400 = report["models"]["recent_400_clim"]
    m2_ov = m2["overall"]
    m3_ov = m3["overall"]

    print(
        f"folds={m3_ov['n_folds']} games_per_prop={m3_ov['n_games_per_prop']} "
        f"total_preds={m3_ov['n_games_per_prop'] * len(ALL_PROPS)} "
        f"errors={m3_ov['n_errors']} elapsed={elapsed:.2f}s"
    )
    print(
        f"M2: mean_brier={m2_ov['mean_brier_int']:.6f} mean_ece={m2_ov['mean_ece_10']:.6f} "
        f"skill_vs_clim={m2_ov['mean_skill_pts_vs_clim']:+.4f}"
    )
    print(
        f"M3: mean_brier={m3_ov['mean_brier_int']:.6f} mean_ece={m3_ov['mean_ece_10']:.6f} "
        f"skill_vs_clim={m3_ov['mean_skill_pts_vs_clim']:+.4f} "
        f"delta_vs_m2={(m2_ov['mean_brier_int'] - m3_ov['mean_brier_int']) * 100.0:+.4f}pts"
    )
    print("-" * 104)
    print(
        f"{'PROP':32s} {'REC400':>8s} {'M2':>8s} {'M3':>8s} {'ECE':>7s} "
        f"{'VS_REC400':>10s} {'VS_M2':>9s}"
    )
    all_beat_r400 = True
    for prop in ALL_PROPS:
        col = prop.value
        b_r4 = r400["per_prop"][col]["brier_int"]
        b_m2 = m2["per_prop"][col]["brier_int"]
        b_m3 = m3["per_prop"][col]["brier_int"]
        ece = m3["per_prop"][col]["ece_10"]
        vs_r4 = (b_r4 - b_m3) * 100.0
        vs_m2 = (b_m2 - b_m3) * 100.0
        if b_m3 >= b_r4:
            all_beat_r400 = False
        print(
            f"{col:32s} {b_r4:8.5f} {b_m2:8.5f} {b_m3:8.5f} {ece:7.5f} "
            f"{vs_r4:+10.4f} {vs_m2:+9.4f}"
        )

    hw_brier = m3["per_prop"]["home_win"]["brier_int"]
    gates = {
        "m2_preserved": m2_ov["mean_brier_int"] == 0.229041,
        "mean_brier<=0.2275": m3_ov["mean_brier_int"] <= 0.2275,
        "mean_ece<=0.0170": m3_ov["mean_ece_10"] <= 0.0170,
        "home_win<=0.1985": hw_brier <= 0.1985,
        "all_10_beat_rec400": all_beat_r400,
    }
    print("-" * 104)
    print("GATES:", " ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in gates.items()))
    return 0 if m3_ov["n_errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
