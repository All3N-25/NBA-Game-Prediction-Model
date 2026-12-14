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
