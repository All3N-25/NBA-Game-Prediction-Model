"""Causal leakage tests for pre-game feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_forecast.features import build_pregame_features
from nba_forecast.labels import build_games_and_labels
from nba_forecast.models.m4_models import M4_FEATURE_SUBSETS
from nba_forecast.models.prop_models import PROP_FEATURE_SUBSETS


def _make_multi_game_tables(
    mutate_last_game_pts: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sched_rows = []
    tb_rows = []
    pb_rows = []
    pbp_rows = []
    dates = ["2026-01-01", "2026-01-03", "2026-01-05", "2026-01-07"]
    for i, d in enumerate(dates):
        gid = 2000 + i
        h_pts = mutate_last_game_pts if i == len(dates) - 1 else 105 + i
        a_pts = 100
        sched_rows.append(
            {
                "game_id": gid,
                "season": 2026,
                "season_type": 2,
                "status_type_completed": True,
                "type_abbreviation": "STD",
                "game_date": d,
                "game_date_time": f"{d}T00:00:00Z",
                "home_id": 1,
                "away_id": 2,
                "home_abbreviation": "BOS",
                "away_abbreviation": "NYK",
                "home_score": h_pts,
                "away_score": a_pts,
                "neutral_site": False,
            }
        )
        for tid, ha, pts, _opp_pts in [(1, "home", h_pts, a_pts), (2, "away", a_pts, h_pts)]:
            tb_rows.append(
                {
                    "game_id": gid,
                    "team_id": tid,
                    "team_home_away": ha,
                    "team_score": pts,
                    "total_turnovers": 12 + i,
                    "fouls": 18,
                    "three_point_field_goals_made": 10,
                    "three_point_field_goals_attempted": 30,
                    "field_goals_attempted": 85,
                    "free_throws_attempted": 20,
                    "offensive_rebounds": 10,
                }
            )
            pb_rows.append(
                {
                    "game_id": gid,
                    "team_id": tid,
                    "athlete_id": tid * 100 + 1,
                    "starter": True,
                    "did_not_play": False,
                    "minutes": 34.0,
                    "points": pts // 2,
                    "rebounds": 5,
                    "assists": 5,
                    "steals": 1,
                    "blocks": 1,
                    "three_point_field_goals_made": 3,
                    "three_point_field_goals_attempted": 7,
                }
            )
            pb_rows.append(
                {
                    "game_id": gid,
                    "team_id": tid,
                    "athlete_id": tid * 100 + 2,
                    "starter": False,
                    "did_not_play": False,
                    "minutes": 20.0,
                    "points": pts - (pts // 2),
                    "rebounds": 3,
                    "assists": 2,
                    "steals": 0,
                    "blocks": 0,
                    "three_point_field_goals_made": 1,
                    "three_point_field_goals_attempted": 4,
                }
            )
        pbp_rows.extend(
            [
                {
                    "game_id": gid,
                    "period_number": 1,
                    "sequence_number": 1,
                    "home_score": 26,
                    "away_score": 25,
                },
                {
                    "game_id": gid,
                    "period_number": 3,
                    "sequence_number": 2,
                    "home_score": 80,
                    "away_score": 78,
                },
                {
                    "game_id": gid,
                    "period_number": 4,
                    "sequence_number": 3,
                    "home_score": h_pts,
                    "away_score": a_pts,
                },
            ]
        )
    return (
        pd.DataFrame(sched_rows),
        pd.DataFrame(tb_rows),
        pd.DataFrame(pb_rows),
        pd.DataFrame(pbp_rows),
    )


def test_mutating_future_game_causes_zero_change_in_earlier_features() -> None:
    s1, tb1, pb1, pbp1 = _make_multi_game_tables(mutate_last_game_pts=100)
    g1 = build_games_and_labels(s1, tb1, pb1, pbp1)
    f1, feat_names = build_pregame_features(g1, tb1, pb1)

    s2, tb2, pb2, pbp2 = _make_multi_game_tables(mutate_last_game_pts=199)
    g2 = build_games_and_labels(s2, tb2, pb2, pbp2)
    f2, _ = build_pregame_features(g2, tb2, pb2)

    # All games strictly before the last game must have bit-for-bit identical features
    pd.testing.assert_frame_equal(f1.iloc[:-1][feat_names], f2.iloc[:-1][feat_names])

    # Even on the last game itself, pre-game features cannot depend on that game's own score
    pd.testing.assert_frame_equal(f1[feat_names], f2[feat_names])

    # Verify non-triviality: earlier games' scores DO affect later games' features
    s3, tb3, pb3, pbp3 = _make_multi_game_tables(mutate_last_game_pts=100)
    tb3.loc[tb3["game_id"] == 2000, "total_turnovers"] = 45
    pb3.loc[pb3["game_id"] == 2000, "points"] = 10
    g3 = build_games_and_labels(s3, tb3, pb3, pbp3)
    f3, _ = build_pregame_features(g3, tb3, pb3)
    assert not np.allclose(
        f1.loc[f1["game_id"] == 2001, "home_tov_r15"].to_numpy(),
        f3.loc[f3["game_id"] == 2001, "home_tov_r15"].to_numpy(),
    )
    assert not np.allclose(
        f1.loc[f1["game_id"] == 2001, "pb_prob_any_30_pts"].to_numpy(),
        f3.loc[f3["game_id"] == 2001, "pb_prob_any_30_pts"].to_numpy(),
    )
    assert not np.allclose(
        f1.loc[f1["game_id"] == 2001, "home_tov_ewm25"].to_numpy(),
        f3.loc[f3["game_id"] == 2001, "home_tov_ewm25"].to_numpy(),
    )
    assert not np.allclose(
        f1.loc[f1["game_id"] == 2001, "cont_pb_any_30_pts"].to_numpy(),
        f3.loc[f3["game_id"] == 2001, "cont_pb_any_30_pts"].to_numpy(),
    )


def test_planted_leaky_feature_fails_invariance_check() -> None:
    s1, tb1, pb1, pbp1 = _make_multi_game_tables(mutate_last_game_pts=100)
    g1 = build_games_and_labels(s1, tb1, pb1, pbp1)
    f1, _ = build_pregame_features(g1, tb1, pb1)
    f1["leaky_col"] = g1["home_score"]

    s2, tb2, pb2, pbp2 = _make_multi_game_tables(mutate_last_game_pts=199)
    g2 = build_games_and_labels(s2, tb2, pb2, pbp2)
    f2, _ = build_pregame_features(g2, tb2, pb2)
    f2["leaky_col"] = g2["home_score"]

    assert not f1[["leaky_col"]].equals(f2[["leaky_col"]])


def test_prop_feature_subsets_all_exist_in_feature_builder() -> None:
    s1, tb1, pb1, pbp1 = _make_multi_game_tables(mutate_last_game_pts=100)
    g1 = build_games_and_labels(s1, tb1, pb1, pbp1)
    _, feat_names = build_pregame_features(g1, tb1, pb1)
    avail = set(feat_names)
    for prop, cols in PROP_FEATURE_SUBSETS.items():
        missing = [c for c in cols if c not in avail]
        assert not missing, f"{prop.value} references missing features: {missing}"
    for prop, cols in M4_FEATURE_SUBSETS.items():
        missing = [c for c in cols if c not in avail]
        assert not missing, f"M4 {prop.value} references missing features: {missing}"


def test_m4_over_under_referee_and_dnp_features_are_strictly_causal() -> None:
    s1, tb1, pb1, pbp1 = _make_multi_game_tables(mutate_last_game_pts=100)
    g1 = build_games_and_labels(s1, tb1, pb1, pbp1)
    ctx_df = pd.DataFrame(
        [
            {
                "game_id": 2000 + i,
                "over_under": 225.0 + i,
                "officials": "Scott Foster|Tony Brothers",
            }
            for i in range(4)
        ]
    )

    f_no_ctx, feat_names = build_pregame_features(g1, tb1, pb1)
    assert np.all(f_no_ctx["market_total_available"].to_numpy() == 0.0)
    assert np.all(np.isfinite(f_no_ctx["market_total"].to_numpy()))

    f1, _ = build_pregame_features(g1, tb1, pb1, espn_context_df=ctx_df)
    assert np.all(f1["market_total_available"].to_numpy() == 1.0)
    assert np.all(f1["ref_crew_known"].to_numpy() == 1.0)

    # Mutate game 2000 fouls and game 2000 star DNP status; game 2000 must stay identical,
    # while game 2001+ must reflect the prior-game changes.
    tb_mut = tb1.copy()
    tb_mut.loc[(tb_mut["game_id"] == 2000) & (tb_mut["team_id"] == 1), "fouls"] = 32
    pb_mut = pb1.copy()
    pb_mut.loc[(pb_mut["game_id"] == 2001) & (pb_mut["athlete_id"] == 101), "did_not_play"] = True
    pb_mut.loc[(pb_mut["game_id"] == 2001) & (pb_mut["athlete_id"] == 101), "minutes"] = 0.0
    pb_mut.loc[(pb_mut["game_id"] == 2001) & (pb_mut["athlete_id"] == 101), "reason"] = "ANKLE"

    f_mut, _ = build_pregame_features(g1, tb_mut, pb_mut, espn_context_df=ctx_df)
    # Game 2000 (index 0) is unaffected by game 2000/2001 mutations
    pd.testing.assert_frame_equal(f1.iloc[:1][feat_names], f_mut.iloc[:1][feat_names])
    # Game 2001 (index 1) sees mutated game 2000 fouls in referee features, NOT game 2001 DNP
    assert not np.isclose(
        float(f1.loc[f1["game_id"] == 2001, "ref_crew_foul_diff_eb"].iloc[0]),
        float(f_mut.loc[f_mut["game_id"] == 2001, "ref_crew_foul_diff_eb"].iloc[0]),
    )
    assert np.isclose(
        float(f1.loc[f1["game_id"] == 2001, "home_prior_dnp_inj_pts"].iloc[0]),
        float(f_mut.loc[f_mut["game_id"] == 2001, "home_prior_dnp_inj_pts"].iloc[0]),
    )
    # Game 2002 (index 2) sees game 2001's injury DNP
    assert (
        float(f_mut.loc[f_mut["game_id"] == 2002, "home_prior_dnp_inj_pts"].iloc[0])
        > float(f1.loc[f1["game_id"] == 2002, "home_prior_dnp_inj_pts"].iloc[0])
    )


def _add_full_box_columns(
    tb: pd.DataFrame, pb: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tb_full = tb.copy()
    tb_full["steals"] = 7
    tb_full["fast_break_points"] = 14
    tb_full["blocks"] = 5
    tb_full["field_goals_made"] = 40
    pb_full = pb.copy()
    pb_full["field_goals_attempted"] = np.where(pb_full["starter"], 15.0, 9.0)
    pb_full["free_throws_attempted"] = np.where(pb_full["starter"], 5.0, 2.0)
    pb_full["turnovers"] = np.where(pb_full["starter"], 2.0, 1.0)
    pb_full["fouls"] = np.where(pb_full["starter"], 3.0, 2.0)
    return tb_full, pb_full


def test_team_gameflow_rotation_and_adj_features_strictly_causal() -> None:
    s1, tb1, pb1, pbp1 = _make_multi_game_tables(mutate_last_game_pts=100)
    tb1, pb1 = _add_full_box_columns(tb1, pb1)
    g1 = build_games_and_labels(s1, tb1, pb1, pbp1)
    f1, feat_names = build_pregame_features(g1, tb1, pb1)

    # Mutate ALL box-score, player-rotation, bench, 3PM, and Q3 margin fields on the last game
    s2, tb2, pb2, pbp2 = _make_multi_game_tables(mutate_last_game_pts=145)
    tb2, pb2 = _add_full_box_columns(tb2, pb2)
    last_gid = 2003
    tb2.loc[(tb2["game_id"] == last_gid) & (tb2["team_id"] == 1), "fast_break_points"] = 38
    tb2.loc[(tb2["game_id"] == last_gid) & (tb2["team_id"] == 1), "blocks"] = 18
    tb2.loc[(tb2["game_id"] == last_gid) & (tb2["team_id"] == 1), "field_goals_made"] = 58
    tb2.loc[(tb2["game_id"] == last_gid) & (tb2["team_id"] == 1), "steals"] = 20
    tb2.loc[
        (tb2["game_id"] == last_gid) & (tb2["team_id"] == 1), "three_point_field_goals_made"
    ] = 26
    pb2.loc[(pb2["game_id"] == last_gid) & (pb2["team_id"] == 1) & (~pb2["starter"]), "points"] = 85
    pb2.loc[
        (pb2["game_id"] == last_gid) & (pb2["team_id"] == 1) & (~pb2["starter"]),
        "field_goals_attempted",
    ] = 35.0
    pb2.loc[(pb2["game_id"] == last_gid) & (pb2["team_id"] == 1) & (pb2["starter"]), "fouls"] = 6.0
    pbp2.loc[(pbp2["game_id"] == last_gid) & (pbp2["period_number"] == 3), "home_score"] = 120
    g2 = build_games_and_labels(s2, tb2, pb2, pbp2)
    f2, _ = build_pregame_features(g2, tb2, pb2)

    # Zero leakage into earlier games OR into the last game's own pre-game features
    pd.testing.assert_frame_equal(f1[feat_names], f2[feat_names])

    # Non-triviality: mutating game 2000 DOES propagate to strictly later game 2001
    tb3, pb3 = tb1.copy(), pb1.copy()
    pbp3 = pbp1.copy()
    tb3.loc[(tb3["game_id"] == 2000) & (tb3["team_id"] == 1), "fast_break_points"] = 35
    tb3.loc[(tb3["game_id"] == 2000) & (tb3["team_id"] == 1), "blocks"] = 16
    tb3.loc[(tb3["game_id"] == 2000) & (tb3["team_id"] == 1), "field_goals_made"] = 55
    tb3.loc[(tb3["game_id"] == 2000) & (tb3["team_id"] == 1), "three_point_field_goals_made"] = 24
    pb3.loc[(pb3["game_id"] == 2000) & (pb3["team_id"] == 1) & (~pb3["starter"]), "points"] = 75
    pb3.loc[
        (pb3["game_id"] == 2000) & (pb3["team_id"] == 1) & (~pb3["starter"]),
        "field_goals_attempted",
    ] = 30.0
    pbp3.loc[(pbp3["game_id"] == 2000) & (pbp3["period_number"] == 3), "home_score"] = 105
    g3 = build_games_and_labels(s1, tb3, pb3, pbp3)
    f3, _ = build_pregame_features(g3, tb3, pb3)

    # Game 2000 itself remains bit-for-bit identical
    pd.testing.assert_frame_equal(f1.iloc[:1][feat_names], f3.iloc[:1][feat_names])
    # Game 2001 reflects every prior-game mutation
    for col in (
        "diff_fast_break_matchup_ewm25",
        "diff_blocks_ewm25",
        "sum_efg_pct_ewm60",
        "adj_bench_exp_diff",
        "adj_fg3m_exp_sum",
        "diff_bench_fga_share_ewm25",
        "diff_bench_usage_share_ewm25",
        "sum_q3_close_5_ewm60",
    ):
        assert not np.isclose(
            float(f1.loc[f1["game_id"] == 2001, col].iloc[0]),
            float(f3.loc[f3["game_id"] == 2001, col].iloc[0]),
        ), f"Expected game 2000 mutation to propagate to game 2001 for {col}"


def test_online_opponent_adjusted_ratings_are_game_date_batched() -> None:
    """Two games on the same game_date must not leak into each other's adj ratings."""
    s1, tb1, pb1, pbp1 = _make_multi_game_tables(mutate_last_game_pts=100)
    # Add a second concurrent game on 2026-01-01 (teams 3 vs 4) and a next-day game on 2026-01-03
    extra_sched = pd.DataFrame(
        [
            {
                "game_id": 2100,
                "season": 2026,
                "season_type": 2,
                "status_type_completed": True,
                "type_abbreviation": "STD",
                "game_date": "2026-01-01",
                "game_date_time": "2026-01-01T03:00:00Z",
                "home_id": 3,
                "away_id": 4,
                "home_abbreviation": "LAL",
                "away_abbreviation": "GS",
                "home_score": 110,
                "away_score": 108,
                "neutral_site": False,
            }
        ]
    )
    extra_tb = pd.DataFrame(
        [
            {
                "game_id": 2100,
                "team_id": tid,
                "team_home_away": ha,
                "team_score": pts,
                "total_turnovers": 12,
                "fouls": 18,
                "three_point_field_goals_made": 12,
                "three_point_field_goals_attempted": 32,
                "field_goals_attempted": 85,
                "free_throws_attempted": 20,
                "offensive_rebounds": 10,
            }
            for tid, ha, pts in [(3, "home", 110), (4, "away", 108)]
        ]
    )
    extra_pb = pd.DataFrame(
        [
            {
                "game_id": 2100,
                "team_id": tid,
                "athlete_id": tid * 100 + idx,
                "starter": is_st,
                "did_not_play": False,
                "minutes": 30.0 if is_st else 20.0,
                "points": 60 if is_st else (50 if tid == 3 else 48),
                "rebounds": 5,
                "assists": 4,
                "steals": 1,
                "blocks": 1,
                "three_point_field_goals_made": 2,
                "three_point_field_goals_attempted": 5,
            }
            for tid in (3, 4)
            for idx, is_st in [(1, True), (2, False)]
        ]
    )
    extra_pbp = pd.DataFrame(
        [
            {
                "game_id": 2100,
                "period_number": 1,
                "sequence_number": 1,
                "home_score": 28,
                "away_score": 27,
            },
            {
                "game_id": 2100,
                "period_number": 3,
                "sequence_number": 2,
                "home_score": 82,
                "away_score": 80,
            },
            {
                "game_id": 2100,
                "period_number": 4,
                "sequence_number": 3,
                "home_score": 110,
                "away_score": 108,
            },
        ]
    )
    s = pd.concat([s1, extra_sched], ignore_index=True)
    tb = pd.concat([tb1, extra_tb], ignore_index=True)
    pb = pd.concat([pb1, extra_pb], ignore_index=True)
    pbp = pd.concat([pbp1, extra_pbp], ignore_index=True)

    g_a = build_games_and_labels(s, tb, pb, pbp)
    f_a, _ = build_pregame_features(g_a, tb, pb)

    # Mutate earlier same-day game 2000 (00:00Z) heavily; later same-day game 2100 (03:00Z)
    # must have IDENTICAL adj_bench_exp_diff and adj_fg3m_exp_* because updates batch by game_date!
    tb_m = tb.copy()
    pb_m = pb.copy()
    tb_m.loc[
        (tb_m["game_id"] == 2000) & (tb_m["team_id"] == 1), "three_point_field_goals_made"
    ] = 30
    pb_m.loc[(pb_m["game_id"] == 2000) & (pb_m["team_id"] == 1) & (~pb_m["starter"]), "points"] = 90
    g_b = build_games_and_labels(s, tb_m, pb_m, pbp)
    f_b, _ = build_pregame_features(g_b, tb_m, pb_m)

    adj_cols = ["adj_bench_exp_diff", "adj_fg3m_exp_h", "adj_fg3m_exp_a", "adj_fg3m_exp_sum"]
    pd.testing.assert_frame_equal(
        f_a.loc[f_a["game_id"] == 2100, adj_cols].reset_index(drop=True),
        f_b.loc[f_b["game_id"] == 2100, adj_cols].reset_index(drop=True),
    )
    # Whereas next-day game 2001 (2026-01-03) MUST reflect game 2000's update
    assert not np.isclose(
        float(f_a.loc[f_a["game_id"] == 2001, "adj_fg3m_exp_sum"].iloc[0]),
        float(f_b.loc[f_b["game_id"] == 2001, "adj_fg3m_exp_sum"].iloc[0]),
    )
    assert not np.isclose(
        float(f_a.loc[f_a["game_id"] == 2001, "adj_bench_exp_diff"].iloc[0]),
        float(f_b.loc[f_b["game_id"] == 2001, "adj_bench_exp_diff"].iloc[0]),
    )


def test_live_inference_stub_compat_with_new_team_features() -> None:
    """Upcoming 0-0 live stubs must build cleanly with finite values for all M4 features."""
    from datetime import UTC, datetime

    from nba_forecast.inference import UpcomingMatch, build_upcoming_features

    s1, tb1, pb1, pbp1 = _make_multi_game_tables(mutate_last_game_pts=100)
    tb1, pb1 = _add_full_box_columns(tb1, pb1)
    g1 = build_games_and_labels(s1, tb1, pb1, pbp1)
    sched_live = s1.copy()
    sched_live["home_display_name"] = "Boston Celtics"
    sched_live["away_display_name"] = "New York Knicks"
    pbp_spread = pd.DataFrame({"game_id": g1["game_id"], "home_team_spread": -3.5})

    up = [
        UpcomingMatch(
            match_id="m-live-1",
            name="Boston Celtics vs New York Knicks",
            home_team="Boston Celtics",
            away_team="New York Knicks",
            closing_time=datetime(2026, 1, 9, 0, 0, tzinfo=UTC),
        )
    ]
    up_feats = build_upcoming_features(up, g1, tb1, pb1, pbp_spread, sched_live)
    assert len(up_feats) == 1
    for prop, cols in M4_FEATURE_SUBSETS.items():
        missing = [c for c in cols if c not in up_feats.columns]
        assert not missing, f"Live upcoming features missing {prop.value}: {missing}"
    for col in (
        "bb_q4_both_lead_prob_tot",
        "gp_blend_q1_both_25",
        "market_exp_bench_diff",
        "diff_fast_break_matchup_ewm25",
        "diff_unforced_tov_ewm25",
        "diff_blocks_ewm25",
        "adj_bench_exp_diff",
        "adj_fg3m_exp_sum",
        "sum_efg_pct_ewm60",
    ):
        assert np.isfinite(float(up_feats[col].iloc[0])), f"Non-finite live feature {col}"


