# Next Steps & Production Recommendations

Actionable, prioritized roadmap derived directly from the verified audit, 2025-26 chronological simulation, live-inference bug fixes, and Phase 1–2 modeling results documented in `MODEL_FINDINGS_AND_PROOFS.md`.

---

## Priority Overview

| Priority | Initiative | Expected Impact | Effort | Target Timing |
|---|---|---|---|---|
| **P0** | Deploy verified Phase 2 **M5** + 5 live-inference fixes & rebuild `pregame_features.parquet` | Immediate Brier + ECE lift + fixes 77.2% evening B2B/date bug & multi-day stub leakage | Low | Immediately after Phase 2 merge |
| **P0** | Schedule live submissions **45–90 min pre-tip** (`--within-hours 2`) + daily data refresh | Captures officials, late injury scratches, & closing spreads/totals; avoids `-0.20 pts` feed-outage losses | Low | Day 1 of live ops |
| **P1** | Deploy **feed-outage skip guardrails** (spread/total missingness) & **crowd-Brier logger** (`GET /results`) | Prevents negative-EV submissions during ESPN outages; unlocks calibrated crowd-edge skipping | Low–Med | Week 1 of live ops |
| **P1** | Integrate **official NBA Injury Report / confirmed starting lineups** (30–60 min pre-tip) | Highest-ROI feature upgrade; directly attacks `30+pts` & `losing_25+` early-season/2027 drift | Medium | Before Nov 2026 round |
| **P2** | Add **sportsbook player-prop O/U & closing line movement** feeds (pts/reb/ast/3pm lines) | Direct market signal for the 4 highest-variance player props (`30+pts`, `5+3pm`, `2+DD`, `losing_25+`) | Med–High | Pre-season / Round 2 |
| **P2** | Build **nested inner-CV selection**, **`home_win` cubic-spread upgrade**, & early-season market-only Q1 fallback | Eliminates selection optimism (`#21`), lowers `home_win` ECE (`0.020->0.014`), addresses `GP<=5` Q1 drag | Medium | Pre-season |
| **P3** | Automated **weekly simulation & monthly drift monitoring** with rollback gates (`m5 -> m4 -> m3 -> m2`) | Protects monthly leaderboard standing against NBA scoring/whistle regime shifts | Low | Ongoing Nov 2026 – Apr 2027 |

---

## 1. Immediate Launch Checklist (P0 — Before Next Live Submission)

1. **Merge & Rebuild Dataset**:
   - Once Phase 2 combined M5 passes independent verification, merge to the deployment branch and run:
     ```bash
     .venv/bin/python -m nba_forecast.cli fetch
     .venv/bin/python -m nba_forecast.cli build-dataset
     .venv/bin/pytest -q && .venv/bin/ruff check src tests scripts
     ```
2. **Verify Fixed Live-Inference Pipeline**:
   - Confirm `src/nba_forecast/inference.py` includes all fixes from `405ab53`: exact `(home_id, away_id)` orientation, team-disjoint multi-day batching, US Eastern (`America/New_York`) NBA game dates, non-excluded odds filtering, and date-boundary train/cal splitting.
3. **Dry-Run Before Switching Live Model to `--model m5`**:
   - Run an end-to-end SportsPredict dry-run first and inspect logged market counts, resolved ESPN game IDs, spread/total coverage, and `[1, 99]` integer ranges:
     ```bash
     .venv/bin/python -m nba_forecast.cli submit --mode dry-run --model m5 --within-hours 3
     ```
   - Never hardcode or print `.env` API tokens; keep one bot per player strictly enforced.

---

## 2. Live Submission Timing & Retraining Cadence (P0)

1. **Submit Close to Tip-Off (`--within-hours 2`, run every 30–60 min on game days)**:
   - **Why**:
     - NBA officiating crews are released ~90 minutes before tip-off (worth `+0.125 pts` on `home_more_personal_fouls`).
     - Late injury scratches (`Out`/`Doubtful`) flip starter vs. 6th-man promotion, bench depth, and 30+/DD/5+3PM ceilings.
     - Pre-game spreads and totals are sharpest 30–60 minutes before tip (avoiding stale morning lines).
   - **Idempotent Reconciliation**: `SportsPredictClient.reconcile_and_submit` already updates only changed open markets (`PATCH /predictions/{id}`) and skips unchanged predictions, so polling at T-3h (safety baseline) and again at T-45m (final injury/officials/closing-odds update) is safe, idempotent, and rate-limit-compliant (`55 rpm` sliding window).
2. **Retrain Weekly (or Daily on Fresh Data)**:
   - Our 2025-26 full-season simulation proved **weekly expanding retraining beats monthly retraining** (`0.226592` vs `0.226786`, `+0.0194 pts` on 2025-26; `+0.0101 pts` on 2026-27 YTD) because models adapt faster to roster trades, rotation shifts, and seasonal scoring/whistle drift.
   - `cli.py:cmd_submit` already retrains fresh on all completed historical games (`< today`), so simply running `fetch` + `build-dataset` once every morning (after West Coast finals conclude, ~09:00 UTC / 04:00 ET) automatically gives daily-fresh expanding models!

---

## 3. Data-Backed Skipping Policy & Feed-Outage Guardrails (P1)

Because skipping a question nets **`0.0` points** while an uncalibrated or feed-starved forecast risks large negative points against a Vegas-informed crowd, implement explicit, logged skip rules rather than silent median imputation:

1. **Deploy Immediately (Hard Data-Quality Skip Rules — Backed by §9 Stress Tests)**:
   - **Missing `market_home_spread`** (ESPN summary returned no valid non-excluded spread):
     - **Skip `home_win`** (`-1.230 pts` degradation under Elo fallback) and **`both_lead_q4`** (`-0.279 pts`, leaving only `+0.103 pts` over naive `rec400`).
     - Keep other props unless total is also missing.
   - **Missing `market_total`** (`market_total_available == 0`):
     - **Skip `both_score_25_q1`** (`-0.689 pts`, leaving only `+0.056 pts` over `rec400`) and strongly consider skipping **`any_player_30_plus_pts`** (`-0.773 pts`) when total cannot be fetched from any book.
   - **Missing Officials (`ref_crew_known == 0`)**:
     - **Do NOT skip** `home_more_personal_fouls` — outage costs only `-0.125 pts`, leaving `+1.811 pts` vs `rec400`.
2. **Deploy Conditionally After Logging Live Crowd Brier (Empirical Calibration Rules)**:
   - **Early-Season Openers (`min(home_gp, away_gp) <= 2` / `<= 5`)**: Audit and `@feat-team`'s `#28` follow-up show `both_score_25_q1` turns negative vs `rec400` through `GP <= 5` (`-0.04 pts`, and `-0.93 pts` at `GP <= 2`), while `home_bench_outscores_away` (`-0.08`) and `any_player_30_plus_pts` (`-0.05`) dip at `GP <= 2` (`GP == 0` openers: `fouls -2.11`, `q1 -1.59`, `30+pts -1.19`). Because team-level season-carryover priors failed (`#28`), deploy either a **market-only Q1 fallback** or selective skip on `both_score_25_q1` during `GP <= 5` (and re-verify on Phase 2 M5).
   - **Low-Edge Threshold (`|p_model - p_crowd| < tau` or `|p_model - p_rec400| < 0.015`)**: In M4 OOS, the bottom 13.3% of predictions (`|p - p_rec400| < 0.02`) generated only `0.2%` of total skill points (`+0.028 pts` avg vs `rec400`). **Do not enable an arbitrary threshold blindly** — first log 2–4 weeks of real `GET /results` settled scores, measure exact `(Crowd_Brier - Your_Brier)` by edge decile and prop, and only enable skipping where empirical EV vs the actual crowd is negative.

---

## 4. Highest-ROI Next Feature & Data Investments (P1–P2)

Ranked directly by remaining resolution headroom in our M4/M5 error anatomy (`both_lead_q4`, `any_player_5_plus_3pm`, `both_score_25_q1`, `losing_team_player_25_plus_pts`, `any_player_30_plus_pts`):

1. **Official NBA Pre-Game Injury Report & Confirmed Starting Lineups (P1 — Highest ROI)**:
   - *Problem*: Historical training uses prior-game DNP status as a noisy proxy for pre-game injury status, while live inference uses ESPN summary `Out`/`Doubtful` flags. This train/serve gap and noisy DNP proxy contributed to `any_player_30_plus_pts` (`+0.066 pts`) and `losing_team_player_25_plus_pts` (`+0.134 pts`) softening in 2026-27 YTD.
   - *Action*: Archive official hourly NBA Injury Report PDFs/JSONs (`Out` / `Doubtful` / `Questionable` / `Probable` with explicit status probabilities) plus confirmed starting-5 lineups (released ~30 min pre-tip) going forward so training and live inference share identical, high-precision availability inputs.
2. **Player-Prop Market Lines & Multi-Book Closing Odds (P2 — Highest Structural Edge on Counting Props)**:
   - *Problem*: Even with V2 player features, single-game player variance dominates `any_player_30_plus_pts`, `any_player_5_plus_3pm`, `two_plus_double_doubles`, and `losing_team_player_25_plus_pts`.
   - *Action*: Ingest pre-game sportsbook player O/U lines (Points, 3PM, Rebounds, Assists) and consensus spread/total from a multi-book aggregator (e.g., Odds API) to replace/augment single-book ESPN Pickcenter. Market-implied player distributions automatically price late news, rest management, matchup defense, and minutes caps.
3. **Strict Nested Inner-CV Selection Pipeline (P2 — Methodological Rigor)**:
   - *Problem*: As candidly disclosed in `#21`/`#24`, Phase 1 architecture/feature ablations compared candidates on the shared 17-fold benchmark.
   - *Action*: Before the Nov 2026 launch, lock a nested chronological validation protocol: tune hyperparameters and prune features strictly on `2024-25 + 2025-26` (inner folds) and treat `2026-27` (plus each newly completed month) as an untouched outer holdout.
4. **Early-Season Preseason Projections & `home_win` Cubic Spread Refinement (P2)**:
   - *Evidence (`#28`)*: Team-box season-boundary carryover (`seb_*`) failed to improve overall 17-fold Brier because offseason roster turnover invalidates prior-year team averages; early-season `GP <= 5` weakness (`q1 -0.04 pts`, `30+pts +0.17 pts`) must be solved via **external preseason player projections + live starting-lineup feeds** and an **early-season (`GP <= 5`) market-only Q1 fallback**, not complex team-box carryover.
   - *Quick win for M5.1*: Test replacing `home_win`'s multi-knot cubic spline (`+0.0166 pts`) with a single `(market_home_spread / 10.0) ** 3` cubic term (`+0.0282 pts`, 14/17 folds, 3/3 seasons, ECE `0.02025 -> 0.01362` in `#28`).
5. **Q1 & Q4 Micro-Environment Features (P3)**:
   - Test coach-specific rotation patterns (e.g., 1st-quarter star sub-out minutes, 4th-quarter stagger timing), altitude/travel timezone shifts, and pace-of-play volatility (high-variance 3PT teams create larger Q4 lead swings for `both_lead_q4`).

---

## 5. Ongoing Season Monitoring & Drift Governance (P3 — Nov 2026 – Apr 2027)

1. **Automated Live-vs-Crowd Scoreboard (`scripts/track_live_results.py` — Recommended Addition)**:
   - Poll read-only `SportsPredictClient.list_predictions(lobby_id)` and `list_results(lobby_id)` daily after games settle.
   - Log a persistent append-only ledger (`artifacts/live_results_ledger.parquet` or `.jsonl`, gitignored) tracking per-game and per-prop: submitted `p_int`, actual outcome, `Your_Brier`, implied `Crowd_Brier` (if exposed via leaderboard/results), cumulative monthly leaderboard points, and calibration bias (`mean_pred - obs_rate`).
2. **Monthly Drift & Rollback Guardrails**:
   - **Calibration Alarm**: If any prop's rolling 150-game bias exceeds `±0.04` or 10-bin ECE exceeds `0.040`, trigger an audit of base-rate drift (e.g., NBA officiating emphasis changes affecting `fouls` or 3PT volume surges affecting `5+3pm`).
   - **Feed Health Alarm**: Alert immediately if ESPN spread or total coverage drops below `95%` on an active slate, or if `SportsPredictClient` reports `unrecognized > 0` market questions (guards against competition wording changes).
   - **Zero-Friction Rollback**: Maintain `--model m5`, `--model m4`, `--model m3`, and `--model m2` in `cli.py` with bit-for-bit regression tests so any live anomaly can roll back in one CLI flag change.
3. **Pre-Round Re-Simulation**:
   - At the end of every competition month (Nov, Dec, Jan, Feb, Mar), re-run `scripts/simulate_season.py --cadence weekly` on the updated `season == 2027` dataset to verify M5 continues outperforming M4/M3/M2 on genuinely unseen future games with paired bootstrap CIs.
