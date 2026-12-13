"""Milestone 4 prop-specific models preserving M3 and M2 intact as fallbacks."""

from __future__ import annotations

from nba_forecast.contracts import PropId
from nba_forecast.models.m3_models import M3_FEATURE_SUBSETS, M3PropModel

M4_FEATURE_SUBSETS: dict[PropId, tuple[str, ...]] = dict(M3_FEATURE_SUBSETS)
M4_FEATURE_SUBSETS[PropId.BOTH_SCORE_25_Q1] = M3_FEATURE_SUBSETS[PropId.BOTH_SCORE_25_Q1] + (
    "market_total",
    "market_total_available",
    "market_total_vs_team_exp",
    "market_implied_home_pts",
    "market_implied_away_pts",
    "market_implied_min_team_pts",
    "market_exp_home_q1",
    "market_exp_away_q1",
    "market_min_exp_q1",
    "market_q1_analytical_both_25",
)
M4_FEATURE_SUBSETS[PropId.HOME_MORE_PERSONAL_FOULS] = M3_FEATURE_SUBSETS[
    PropId.HOME_MORE_PERSONAL_FOULS
] + (
    "ref_crew_foul_diff_eb",
    "ref_crew_home_more_fouls_eb",
    "ref_crew_foul_diff_delta",
    "ref_crew_vol_x_diff_foul_ewm25",
)
M4_FEATURE_SUBSETS[PropId.TWO_PLUS_DOUBLE_DOUBLES] = M3_FEATURE_SUBSETS[
    PropId.TWO_PLUS_DOUBLE_DOUBLES
] + (
    "sum_missing_star_pts",
    "sum_avail_pts_ratio",
    "market_total",
    "market_implied_home_pts",
    "market_implied_away_pts",
)
M4_FEATURE_SUBSETS[PropId.ANY_PLAYER_30_PLUS_PTS] = M3_FEATURE_SUBSETS[
    PropId.ANY_PLAYER_30_PLUS_PTS
] + (
    "dnp_pb_any_30_pts",
    "dnp_team_max_p30_home",
    "dnp_team_max_p30_away",
    "market_total",
    "market_implied_home_pts",
    "market_implied_away_pts",
)
M4_FEATURE_SUBSETS[PropId.ANY_PLAYER_5_PLUS_3PM] = (
    "dnp_pb_any_5_3pm",
    "dnp_team_max_p5_3pm_home",
    "dnp_team_max_p5_3pm_away",
    "dnp_top2_3pm_lambda_sum",
    "sum_missing_star_pts",
    "sum_avail_pts_ratio",
    "market_total",
    "market_implied_home_pts",
    "market_implied_away_pts",
) + tuple(
    c for c in M3_FEATURE_SUBSETS[PropId.ANY_PLAYER_5_PLUS_3PM] if not c.startswith("cont_")
)
M4_FEATURE_SUBSETS[PropId.LOSING_TEAM_PLAYER_25_PLUS_PTS] = (
    "dnp_pb_expected_losing_25",
    "dnp_pb_home_25",
    "dnp_pb_away_25",
    "dnp_top1_pts_sum",
    "dnp_top1_pts_max",
    "sum_missing_star_pts",
    "min_top1_avail_prob",
    "sum_avail_pts_ratio",
    "market_total",
    "market_implied_home_pts",
    "market_implied_away_pts",
) + tuple(
    c
    for c in M3_FEATURE_SUBSETS[PropId.LOSING_TEAM_PLAYER_25_PLUS_PTS]
    if not c.startswith("cont_")
)


class M4PropModel(M3PropModel):
    """Milestone 4 per-prop probability model."""

    name = "m4_prop_model"

    def __init__(
        self,
        prop_id: PropId,
        random_state: int = 42,
        *,
        use_fouls_platt: bool = False,
        q1_ridge_alpha: float = 500.0,
    ) -> None:
        super().__init__(prop_id=prop_id, random_state=random_state)
        self._feature_subsets = M4_FEATURE_SUBSETS
        self._use_fouls_platt = use_fouls_platt
        self._q1_ridge_alpha = q1_ridge_alpha
