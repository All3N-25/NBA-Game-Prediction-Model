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
    "gp_blend_home_q1",
    "gp_blend_away_q1",
    "gp_blend_q1_both_25",
    "exp_home_pts_ewm25",
    "exp_away_pts_ewm25",
    "home_off_rtg_ewm25",
    "away_off_rtg_ewm25",
    "home_def_rtg_ewm25",
    "away_def_rtg_ewm25",
    "home_pace_proxy_ewm25",
    "away_pace_proxy_ewm25",
    "sum_pace_ewm25",
)
M4_FEATURE_SUBSETS[PropId.BOTH_LEAD_Q4] = M3_FEATURE_SUBSETS[PropId.BOTH_LEAD_Q4] + (
    "market_spread_gauss_pdf",
    "bb_q4_both_lead_prob_tot",
    "sum_q3_close_5_ewm60",
    "sum_q3_close_8_ewm60",
)
M4_FEATURE_SUBSETS[PropId.HOME_BENCH_OUTSCORES_AWAY] = M3_FEATURE_SUBSETS[
    PropId.HOME_BENCH_OUTSCORES_AWAY
] + (
    "home_bench_pts_share_ewm25",
    "away_bench_pts_share_ewm25",
    "diff_bench_pts_share_ewm25",
    "market_exp_home_bench",
    "market_exp_away_bench",
    "market_exp_bench_diff",
    "spread_x_bench_share_diff",
    "spread_x_bench_usage_diff",
    "diff_bench_usage_share_ewm25",
    "diff_bench_fga_share_ewm25",
    "diff_bench_usage_share_ewm10",
    "market_exp_bench_usage_diff",
    "adj_bench_exp_diff",
)
M4_FEATURE_SUBSETS[PropId.HOME_MORE_TURNOVERS] = M3_FEATURE_SUBSETS[
    PropId.HOME_MORE_TURNOVERS
] + (
    "diff_fast_break_matchup_ewm25",
    "diff_unforced_tov_ewm25",
    "diff_unforced_tov_ewm60",
)
M4_FEATURE_SUBSETS[PropId.HOME_MORE_PERSONAL_FOULS] = M3_FEATURE_SUBSETS[
    PropId.HOME_MORE_PERSONAL_FOULS
] + (
    "ref_crew_foul_diff_eb",
    "ref_crew_home_more_fouls_eb",
    "ref_crew_foul_diff_delta",
    "ref_crew_vol_x_diff_foul_ewm25",
    "diff_blocks_ewm25",
    "home_starter_foul_share_ewm25",
    "away_starter_foul_share_ewm25",
    "exp_foul_diff_ewm25",
    "exp_foul_diff_ewm60",
)
M4_FEATURE_SUBSETS[PropId.TWO_PLUS_DOUBLE_DOUBLES] = M3_FEATURE_SUBSETS[
    PropId.TWO_PLUS_DOUBLE_DOUBLES
] + (
    "sum_missing_star_pts",
    "sum_avail_pts_ratio",
    "market_total",
    "market_implied_home_pts",
    "market_implied_away_pts",
    "sum_is_b2b",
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
    "sum_efg_pct_ewm60",
    "sum_opp_efg_pct_ewm60",
    "exp_home_starter_pts_ewm25",
    "exp_away_starter_pts_ewm25",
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
    "sum_pace_x_fg3a_rate_ewm25",
    "sum_opp_fg3_pct_ewm60",
    "adj_fg3m_exp_h",
    "adj_fg3m_exp_a",
    "adj_fg3m_exp_sum",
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
    "exp_home_starter_pts_ewm25",
    "exp_away_starter_pts_ewm25",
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
