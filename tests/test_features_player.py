"""Strict causality, season-reset, starter-promotion, and live-parity tests for player features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_forecast.features import build_pregame_features
from nba_forecast.features_player import build_player_pregame_features
from nba_forecast.labels import build_games_and_labels
from nba_forecast.models.m4_models import M4_FEATURE_SUBSETS


def _make_rich_player_dataset(
    *,
    mutate_last_game: bool = False,
    mutate_game0_stats: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build a 6-game, 2-season dataset with 7 players per team (5 starters + 2 bench)."""
    sched_rows = []
    tb_rows = []
    pb_rows = []
    pbp_rows = []
    # 3 games in season 2025, 3 games in season 2026
    specs = [
        (3000, 2025, "2025-04-01"),
        (3001, 2025, "2025-04-03"),
        (3002, 2025, "2025-04-05"),
        (3003, 2026, "2025-10-22"),
        (3004, 2026, "2025-10-24"),
        (3005, 2026, "2025-10-26"),
    ]
    for idx, (gid, season, dt) in enumerate(specs):
        is_last = idx == len(specs) - 1
        h_win_pts = 128 if (is_last and mutate_last_game) else (112 if idx % 2 == 0 else 104)
        a_win_pts = 95 if (is_last and mutate_last_game) else 108
        sched_rows.append(
            {
                "game_id": gid,
                "season": season,
                "season_type": 2,
                "status_type_completed": True,
                "type_abbreviation": "STD",
                "game_date": dt,
                "game_date_time": f"{dt}T23:00:00Z",
                "home_id": 10,
                "away_id": 20,
                "home_abbreviation": "BOS",
                "away_abbreviation": "MIA",
                "home_score": h_win_pts,
                "away_score": a_win_pts,
                "neutral_site": False,
            }
        )
        for tid, ha, t_pts in [(10, "home", h_win_pts), (20, "away", a_win_pts)]:
            tb_rows.append(
                {
                    "game_id": gid,
                    "team_id": tid,
                    "team_home_away": ha,
                    "team_score": t_pts,
                    "total_turnovers": 14,
                    "fouls": 19,
                    "three_point_field_goals_made": 12,
                    "three_point_field_goals_attempted": 34,
                    "field_goals_attempted": 86,
                    "free_throws_attempted": 22,
                    "offensive_rebounds": 10,
                }
            )
            # 5 starters + 2 bench players; player slot 0 on home team changes in season 2026
            for slot in range(7):
                is_starter = slot < 5
                # Simulate offseason roster change on home team slot 0
                if tid == 10 and slot == 0 and season == 2026:
                    pid = 9901
                else:
                    pid = tid * 100 + slot + 1
                base_pts = 28 if slot == 0 else (18 if slot == 1 else (12 if is_starter else 9))
                if idx == 0 and mutate_game0_stats and tid == 10 and slot == 0:
                    base_pts = 44
                if is_last and mutate_last_game and tid == 10 and slot == 0:
                    base_pts = 55
                reb = 11 if slot == 1 else 4
                ast = 10 if slot == 0 else 2
                stl = 3 if (tid == 10 and slot == 0) else 1
                if idx == 0 and mutate_game0_stats and tid == 10 and slot == 0:
                    stl = 9
                if is_last and mutate_last_game and tid == 10 and slot == 0:
                    stl = 11
                fta = 8 if slot == 0 else 2
                if is_last and mutate_last_game and tid == 10 and slot == 0:
                    fta = 20
                fg3m = 5 if slot == 0 else 1
                fg3a = (18 if tid == 10 else 6) if slot == 0 else 3
                fga = 20 if slot == 0 else (11 if is_starter else 7)
                pb_rows.append(
                    {
                        "game_id": gid,
                        "team_id": tid,
                        "athlete_id": pid,
                        "starter": is_starter,
                        "did_not_play": False,
                        "minutes": 34.0 if is_starter else 18.0,
                        "points": float(base_pts),
                        "rebounds": float(reb),
                        "assists": float(ast),
                        "steals": float(stl),
                        "blocks": 1.0,
                        "turnovers": 3.0 if slot == 0 else 1.0,
                        "fouls": 2.0,
                        "field_goals_attempted": float(fga),
                        "free_throws_attempted": float(fta),
                        "offensive_rebounds": 2.0 if slot == 1 else 0.5,
                        "three_point_field_goals_made": float(fg3m),
                        "three_point_field_goals_attempted": float(fg3a),
                    }
                )
        pbp_rows.extend(
            [
                {
                    "game_id": gid,
                    "period_number": 1,
                    "sequence_number": 1,
                    "home_score": 28,
                    "away_score": 26,
                },
                {
                    "game_id": gid,
                    "period_number": 3,
                    "sequence_number": 2,
                    "home_score": 84,
                    "away_score": 82,
                },
                {
                    "game_id": gid,
                    "period_number": 4,
                    "sequence_number": 3,
                    "home_score": h_win_pts,
                    "away_score": a_win_pts,
                },
            ]
        )
    return (
        pd.DataFrame(sched_rows),
        pd.DataFrame(tb_rows),
        pd.DataFrame(pb_rows),
        pd.DataFrame(pbp_rows),
    )


def test_v2_player_features_strictly_causal_under_future_and_self_mutation() -> None:
    s1, tb1, pb1, pbp1 = _make_rich_player_dataset(mutate_last_game=False)
    g1 = build_games_and_labels(s1, tb1, pb1, pbp1)
    f1, feat_names = build_pregame_features(g1, tb1, pb1)

    s2, tb2, pb2, pbp2 = _make_rich_player_dataset(mutate_last_game=True)
    g2 = build_games_and_labels(s2, tb2, pb2, pbp2)
    f2, _ = build_pregame_features(g2, tb2, pb2)

    # Zero leakage: mutating the final game must cause bit-for-bit ZERO change
    # in all earlier games AND in the final game's own pre-game features.
    pd.testing.assert_frame_equal(f1[feat_names], f2[feat_names])

    # Non-triviality: mutating game 0 MUST propagate to game 1+ V2 player features
    s3, tb3, pb3, pbp3 = _make_rich_player_dataset(mutate_game0_stats=True)
    g3 = build_games_and_labels(s3, tb3, pb3, pbp3)
    f3, _ = build_pregame_features(g3, tb3, pb3)
    for col in (
        "v2_proj_home_stl",
        "v2_proj_stl_fast_diff",
        "v2_opp_max_pts_allowed_sum",
        "v2_top1_pts_share_max",
    ):
        assert not np.isclose(
            float(f1.loc[f1["game_id"] == 3001, col].iloc[0]),
            float(f3.loc[f3["game_id"] == 3001, col].iloc[0]),
        ), f"Expected prior-game mutation to affect {col}"


def test_season_reset_drops_offseason_departed_player_after_game1() -> None:
    s1, tb1, pb1, pbp1 = _make_rich_player_dataset()
    g1 = build_games_and_labels(s1, tb1, pb1, pbp1)
    # Give departed player 1001 (only played in season 2025) huge steals in season 2025
    pb_mod = pb1.copy()
    pb_mod.loc[pb_mod["athlete_id"] == 1001, "steals"] = 12.0

    p_base = build_player_pregame_features(g1, pb1)
    p_mod = build_player_pregame_features(g1, pb_mod)

    # Game 3003 (Game 1 of season 2026) falls back to prior-season roster -> sees 1001
    assert not np.isclose(
        float(p_base.loc[p_base["game_id"] == 3003, "v2_proj_home_stl"].iloc[0]),
        float(p_mod.loc[p_mod["game_id"] == 3003, "v2_proj_home_stl"].iloc[0]),
    )
    # Game 3004 (Game 2 of season 2026) uses strictly season-2026 roster -> 1001 excluded!
    assert np.isclose(
        float(p_base.loc[p_base["game_id"] == 3004, "v2_proj_home_stl"].iloc[0]),
        float(p_mod.loc[p_mod["game_id"] == 3004, "v2_proj_home_stl"].iloc[0]),
    )


def test_injured_out_triggers_starter_promotion_and_updates_lineup_features() -> None:
    s1, tb1, pb1, pbp1 = _make_rich_player_dataset()
    g1 = build_games_and_labels(s1, tb1, pb1, pbp1)

    base = build_player_pregame_features(g1, pb1)
    # Mark home star starter 9901 as Out for the final game (3005)
    with_out = build_player_pregame_features(
        g1, pb1, injured_out_by_game={3005: frozenset({9901})}
    )

    # All earlier games remain bit-for-bit identical
    pd.testing.assert_frame_equal(base.iloc[:-1], with_out.iloc[:-1])

    # On game 3005, promoting the 6th man into the starting 5 shrinks projected bench points
    assert float(with_out.loc[with_out["game_id"] == 3005, "v2_promo_home_bench_pts"].iloc[0]) < (
        float(base.loc[base["game_id"] == 3005, "v2_promo_home_bench_pts"].iloc[0])
    )
    # And lineup steals/FTA/3PA/30+pts/5+3PM respond to losing star 9901
    for col in (
        "v2_proj_home_stl",
        "v2_proj_home_fta",
        "v2_top1_3pa_max",
        "v2_eb_pb_any_30_pts",
        "v2_eb_pb_any_5_3pm",
    ):
        assert not np.isclose(
            float(base.loc[base["game_id"] == 3005, col].iloc[0]),
            float(with_out.loc[with_out["game_id"] == 3005, col].iloc[0]),
        ), f"Expected injured_out_by_game to affect {col}"


def test_v2_features_finite_and_m4_subsets_complete_without_optional_columns() -> None:
    s1, tb1, pb1, pbp1 = _make_rich_player_dataset()
    g1 = build_games_and_labels(s1, tb1, pb1, pbp1)
    minimal_pb = pb1.drop(
        columns=[
            "turnovers",
            "fouls",
            "field_goals_attempted",
            "free_throws_attempted",
            "offensive_rebounds",
        ]
    )
    feats, feat_names = build_pregame_features(g1, tb1, minimal_pb)
    v2_cols = [c for c in feat_names if c.startswith("v2_")]
    assert len(v2_cols) >= 29
    for col in v2_cols:
        assert np.all(np.isfinite(feats[col].to_numpy())), f"Non-finite values in {col}"
    avail = set(feat_names)
    for prop, cols in M4_FEATURE_SUBSETS.items():
        missing = [c for c in cols if c not in avail]
        assert not missing, f"M4 {prop.value} missing {missing}"
