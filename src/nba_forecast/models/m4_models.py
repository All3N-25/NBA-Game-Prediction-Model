"""Milestone 4 prop-specific models preserving M3 and M2 intact as fallbacks."""

from __future__ import annotations

from nba_forecast.contracts import PropId
from nba_forecast.models.m3_models import M3_FEATURE_SUBSETS, M3PropModel

M4_FEATURE_SUBSETS: dict[PropId, tuple[str, ...]] = dict(M3_FEATURE_SUBSETS)


class M4PropModel(M3PropModel):
    """Milestone 4 per-prop probability model."""

    name = "m4_prop_model"

    def __init__(
        self,
        prop_id: PropId,
        random_state: int = 42,
        *,
        use_fouls_platt: bool = True,
        q1_ridge_alpha: float = 500.0,
    ) -> None:
        super().__init__(prop_id=prop_id, random_state=random_state)
        self._feature_subsets = M4_FEATURE_SUBSETS
        self._use_fouls_platt = use_fouls_platt
        self._q1_ridge_alpha = q1_ridge_alpha
