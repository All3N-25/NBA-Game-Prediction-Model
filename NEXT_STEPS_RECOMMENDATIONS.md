# Next Steps & Production Recommendations

Actionable, prioritized roadmap grounded directly in the verified audit, 2025-26 chronological simulation, and Phase 2 M5 results documented in `MODEL_FINDINGS_AND_PROOFS.md`.

---

## Already Shipped & Verified in M5 (`bf6a3ff`)

The following high-impact upgrades are **already implemented, tested (`85 passed`, `ruff` clean), and verified (`#33`)** on `swarm-final`:
- **Combined `M5PropModel` as CLI default (`--model m5`)**: 17-fold Mean Brier `0.224299` (`+0.1480 pts [+0.1108, +0.1853]` vs M4, 17/17 folds, 10/10 props), Mean ECE `0.013084`, and `+0.1546 pts` on the full 2025-26 weekly simulation (`7/7` months) + `+0.1340 pts` on 2026-27 YTD (`3/3` months). `m4`, `m3`, and `m2` remain preserved bit-for-bit as rollback fallbacks.
- **All 5 Live-Inference & Pipeline Bug Fixes (`405ab53` / `bf6a3ff`)**: Exact `(home_id, away_id)` orientation & collision guard, team-disjoint multi-day stub batching (zero dummy-zero leakage), US Eastern (`America/New_York`) NBA game dates (fixing 77.2% evening B2B/date bug), excluded `live`/`betfair` odds filtering, and date-boundary train/cal splitting.
- **`home_win` Cubic Spread Upgrade**: 2-parameter `(spread, (spread/10)^3)` logistic model shipped in M5 (`home_win` ECE cut from `0.01991 -> 0.01373`, `+0.0255 pts`, 14/17 folds).

---

## Priority Roadmap (Remaining Work)

| Priority | Initiative | Quantified Impact / Rationale (linked to `MODEL_FINDINGS_AND_PROOFS.md`) | Effort | Target Timing |
|---|---|---|---|---|
| **P0** | Rebuild `pregame_features.parquet` (536 cols) & switch live cron to `--model m5` (`--within-hours 2`) | Immediately activates verified `+0.148 pts` M5 lift & 5 live-inference fixes; T-45m refresh captures officials (`+0.125 pts` on fouls), late scratches, & closing lines (§3, §5, §10) | Low | Immediately |
| **P1** | Implement **feed-outage skip guardrails** (missing spread / missing total) in `cli.py:cmd_submit` | Prevents `-1.230 pts` (`home_win`), `-0.279 pts` (`q4`), `-0.689 pts` (`q1`), & `-0.773 pts` (`30+pts`) losses during ESPN outages (§9) | Low | Week 1 of live ops |
| **P1** | Build **live-vs-crowd results tracker** (`scripts/track_live_results.py` via read-only `GET /results`) | Unlocks empirical `(Crowd_Brier - Your_Brier)` calibration by prop & edge decile to safely tune skip thresholds (§2.1, §9) | Low–Med | Week 1–2 of live ops |
| **P1** | Ingest **official NBA Injury Report & confirmed starting lineups** (30–60 min pre-tip) | Highest-ROI feature upgrade; closes train/serve gap between prior-game DNP proxy and live scratches, targeting `30+pts` & `losing_25+` (§4.2, §7) | Medium | Before Nov 2026 round |
| **P2** | Add **multi-book consensus odds & sportsbook player-prop O/U lines** (pts/reb/ast/3pm) | Direct market signal for the 4 highest-variance player props (`30+pts`, `5+3pm`, `2+DD`, `losing_25+`) where resolution headroom remains largest (§4.1, §10.2) | Med–High | Pre-season / Round 2 |
| **P2** | Implement **strict nested inner-CV tuning** & **early-season (`GP <= 5`) market-only Q1 fallback** | Eliminates `#21` 17-fold selection optimism (§8.3) and addresses `both_score_25_q1` `GP <= 5` collapse (`-0.04` to `-0.93 pts`) after `#28` ruled out team-box carryover (§6.3, §9) | Medium | Pre-season |
| **P3** | Automated **monthly drift alerts & weekly simulation regression checks** | Guards monthly leaderboard standing against NBA scoring/whistle regime shifts with zero-friction rollback (`m5 -> m4 -> m3 -> m2`) (§3, §4.2) | Low | Ongoing Nov 2026 – Apr 2027 |

---

## 1. Immediate Production Launch Steps (P0)

1. **Refresh Raw Data & Rebuild the 536-Feature Matrix**:
   ```bash
   .venv/bin/python -m nba_forecast.cli fetch
   .venv/bin/python -m nba_forecast.cli build-dataset
   .venv/bin/pytest -q && .venv/bin/ruff check src tests scripts
   ```
2. **Verify Live Dry-Run with Default M5 Before Enabling Live Writes**:
   ```bash
   .venv/bin/python -m nba_forecast.cli submit --mode dry-run --model m5 --within-hours 4
   ```
   Confirm `0` unrecognized markets, non-missing ESPN spreads/totals, and all probabilities `int` in `[1, 99]`.
3. **Recommended Daily Game-Day Cron Schedule**:
   - **Morning (~09:00 UTC / 04:00 ET)**: Run `fetch` and `build-dataset` once West Coast finals settle. Because `cli.py:cmd_submit` retrains fresh on all prior completed games, this gives daily expanding retraining (which our 2025-26 simulation showed outperforms monthly retraining by `+0.019 pts`, §3).
   - **T-3h Safety Pass**: `submit --mode live --model m5 --within-hours 4` (ensures every open game has a valid forecast well before tip-off).
   - **T-45m Closing Pass** (every 30 min on game evenings): `submit --mode live --model m5 --within-hours 2`. Because `SportsPredictClient.reconcile_and_submit` is idempotent (`PATCH` only changed open markets), this safely picks up game-day referee crews (posted ~90 min pre-tip), late `Out`/`Doubtful` injury scratches, and closing spreads/totals.

---

## 2. Data-Backed Skipping Policy & Feed-Outage Guardrails (P1)

Skipping a question nets **`0.0` points**, whereas submitting a feed-starved forecast risks large negative crowd-benchmarked points.

1. **Hard Outage Guardrails (Implement in `cli.py:cmd_submit` / `inference.py` Immediately)**:
   - Track two boolean flags per upcoming match in `build_upcoming_features`: `live_spread_available` and `live_total_available` (strictly from non-excluded live ESPN providers).
   - **If `not live_spread_available`**: Skip `home_win` (`-1.230 pts` under Elo fallback, §9) and `both_lead_q4` (`-0.279 pts`, leaving only `+0.103 pts` over `rec400`).
   - **If `not live_total_available`**: Skip `both_score_25_q1` (`-0.689 pts`, leaving only `+0.056 pts` over `rec400`) and optionally `any_player_30_plus_pts` (`-0.773 pts`).
   - **If `ref_crew_known == 0`**: **Do NOT skip** `home_more_personal_fouls` (outage costs only `-0.125 pts`; M5 still retains `> +2.0 pts` vs `rec400`).
   - Emit structured warnings whenever a skip triggers so outages are immediately visible in logs.
2. **Crowd-Brier-Gated Edge Skipping (Deploy ONLY After Logging 2–4 Weeks of Live Results)**:
   - Low-edge forecasts (`|p - p_rec400| < 0.02`, 13.3% of slate) generated only `0.2%` of total skill points vs `rec400` (`+0.028 pts` avg, §9).
   - **Hypothesis to test empirically**: Once `GET /results` logs real `(Crowd_Brier - Your_Brier)` over 200+ settled games, evaluate whether skipping `|p_m5 - p_rec400| < tau` (`tau in {0.01, 0.015, 0.02}`) or skipping `both_score_25_q1` on `GP <= 5` (`#28`) improves net leaderboard points against the *actual* crowd.

---

## 3. Highest-ROI Next Modeling & Data Investments (P1–P2)

1. **Official NBA Pre-Game Injury Report & Confirmed Starting Lineups (P1)**:
   - *Rationale*: `features_player.py` currently bridges historical prior-game DNP status and live ESPN `Out`/`Doubtful` flags. Archiving official hourly NBA Injury Reports (`Out`/`Doubtful`/`Questionable`/`Probable` with learned status play probabilities) plus confirmed Starting-5 lineups (~30 min pre-tip) aligns training and serving distributions and directly attacks `any_player_30_plus_pts` (`0.22923`) and `losing_team_player_25_plus_pts` (`0.23514`).
2. **Multi-Book Closing Odds & Sportsbook Player-Prop O/U Lines (P2)**:
   - *Rationale*: After M5, the largest remaining raw Brier and resolution gaps sit on `both_score_25_q1` (`0.24244`), `losing_team_player_25_plus_pts` (`0.23514`), `any_player_30_plus_pts` (`0.22923`), `two_plus_double_doubles` (`0.22784`), and `any_player_5_plus_3pm` (`0.22762`).
   - *Hypothesis*: Adding multi-book consensus spread/total (reducing single-book ESPN outages/noise) and pre-game player O/U lines (Points, 3PM, Rebounds, Assists) provides market-calibrated player ceilings that box-score EWMAs cannot infer after trades, minutes restrictions, or matchup changes.
3. **Early-Season (`GP <= 5`) Market-Only Q1 Fallback & Preseason Player Projections (P2)**:
   - *Rationale*: `#28` proved that team-box season-boundary carryover (`seb_*`) does not survive full-season variance/ECE trade-offs because offseason roster turnover invalidates prior-year team averages.
   - *Hypothesis*: Route `both_score_25_q1` on `min(home_gp, away_gp) <= 5` to a pure market-implied Q1 model (`market_total` + `market_home_spread`, ignoring noisy early-season team Q1 rolling averages), and seed player `rich_state` priors with external preseason projections / summer roster rosters rather than team-level carryover.
4. **Strict Nested Inner-CV Hyperparameter & Feature Selection Pipeline (P2)**:
   - *Rationale*: Explicitly resolves the `#21` selection-optimism caveat (§8.3).
   - *Implementation*: Freeze a nested chronological workflow where all model/calibrator/pruning choices are selected strictly on inner folds (`2024-25 + 2025-26`) and evaluated once on untouched outer holdout seasons (`2026-27` and each subsequent completed competition month).

---

## 4. Ongoing Season Monitoring & Drift Governance (P3 — Nov 2026 – Apr 2027)

1. **Build `scripts/track_live_results.py` (Read-Only API Ledger)**:
   - Poll `SportsPredictClient.list_predictions(lobby_id)` and `list_results(lobby_id)` daily (read-only `GET`, env-only credentials) and append settled outcomes to a local ledger tracking per-prop `Your_Brier`, crowd benchmark delta, monthly cumulative points, and calibration bias (`mean_pred - actual_rate`).
2. **Monthly Calibration & Drift Alarms**:
   - **Bias / ECE Alarm**: Flag any prop whose rolling 150-game bias exceeds `±0.04` or pooled ECE exceeds `0.035` (early warning for NBA rule/whistle shifts on `fouls` or pace/3PT surges on `5+3pm`).
   - **Feed & Schema Alarm**: Alert immediately if live spread/total coverage drops `< 95%` or `unrecognized > 0` market questions appear in `cmd_submit`.
   - **Monthly Out-of-Sample Re-Simulation**: After each competition month closes, re-run `scripts/simulate_season.py --cadence weekly` on `season == 2027` to verify M5 sustains positive paired bootstrap CIs over M4/M3/M2 on genuinely unseen games; keep `--model m4` / `m3` / `m2` ready as one-flag rollbacks.
