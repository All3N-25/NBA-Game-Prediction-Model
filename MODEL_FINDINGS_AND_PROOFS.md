# NBA AI Forecasting Model — Findings, Ablations, and Proofs

**Competition**: The Forecasters Challenge (Schedule A — 10 NBA Yes/No game props, integer probabilities `1..99`, scored by Brier score and crowd-benchmarked points `(Crowd_Brier - Your_Brier) * 100`)  
**Dataset Snapshot**: `data/processed/games_and_labels.parquet` & `pregame_features.parquet` — **6,519 STD NBA regular-season games** across 6 seasons (`2022–2026`: 1,230 games/season; `2027 YTD`: 369 games through `2026-12-13`).  
**Primary Benchmark**: 17-fold strict chronological monthly walk-forward CV (`2024-10` through `2026-12`, **N = 2,829 games/prop = 28,290 integer `[1, 99]` predictions**), plus full **2025-26 weekly chronological season simulation** (25 weekly refit windows, **N = 1,230 games = 12,300 predictions**).  
**Status**: All Phase 1 deliverables (`auditor`, `feat-team`, `feat-player`, `model-cal`) are **independently verified PASS**; Phase 2 combined M5 integration is in progress (sections clearly marked `[PENDING PHASE 2 VERIFIED M5]`).

---

## Executive Summary & Verified Progression

| Stage / Branch | Commit | Verification | Eval Slice (`N` games/prop) | Mean Brier (int) | Mean ECE (10-bin) | Delta vs Live M4 (`0.225797`) | 95% Paired Bootstrap CI | Folds Won |
|---|---|---|---|---:|---:|---:|---|---:|
| M1 Climatology | `67de1c9` | Verified | 17-fold thru Dec 10 (2,815) | `0.243634` | `0.016541` | — | — | — |
| M1 Calibrated Logistic | `67de1c9` | Verified | 17-fold thru Dec 10 (2,815) | `0.233842` | `0.019757` | — | — | — |
| M1 Calibrated LGBM | `67de1c9` | Verified | 17-fold thru Dec 10 (2,815) | `0.231935` | `0.018084` | — | — | — |
| M2 Prop Ensemble (`m2_prop_ensemble`) | `4f740cb` | Verified (#7) | 17-fold thru Dec 13 (2,829) | `0.228988` | `0.016276` | `-0.3191 pts` | — | — |
| M3 Prop Model (`m3_prop_model`) | `4f740cb` | Verified (#7) | 17-fold thru Dec 13 (2,829) | `0.226717` | `0.015915` | `-0.0920 pts` | — | — |
| **M4 Baseline (`m4_prop_model`)** | `4f740cb` | **Verified (#7)** | **17-fold thru Dec 13 (2,829)** | **`0.225797`** | **`0.014523`** | **`0.0000 pts`** | — | — |
| M4 + Team/Flow/Rotation Features (`feat-team`) | `c5ea974` | **Verified (#22)** | 17-fold thru Dec 13 (2,829) | `0.225226` | `0.013887` | **`+0.0571 pts`** | `[+0.0386, +0.0759]` | **17/17** |
| M4 + Player/Lineup/Promo Features (`feat-player`) | `6b26adb` | **Verified (#27)** | 17-fold thru Dec 13 (2,829) / Dec 14 (2,840) | `0.225010` / `0.224991` | `0.013191` / `0.012943` | **`+0.0787` / `+0.0788 pts`** | `[+0.0518, +0.1061]` | **17/17** |
| M5 Arch & Brier Calibration on Base Feats (`model-cal`) | `967fb90` | **Verified (#24)*** | 17-fold thru Dec 13 (2,829) | `0.225315` | `0.014755` | **`+0.0482 pts`** | `[+0.0293, +0.0669]` | **15/17** |
| **Phase 2 Combined M5 (Team + Player + M5 Arch/Cal)** | `[PENDING]` | `[PENDING PHASE 2 VERIFIED M5]` | 17-fold thru Dec 13 (2,829) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

*\*See Section 8.3 for the explicit selection-optimism disclosure on `967fb90` (`#21`, `#24`).*

---

## 1. Baseline Codebase Audit & Anti-Leakage Verification (`4f740cb`)

Independent skeptical audit (`#7`, branch `feat/m4-totals-refs-dnp` at `4f740cb`):

1. **Test, Lint, and Data-Drift Reconciliation**:
   - Baseline suite: `62 passed`, `ruff check`: 0 errors.
   - **Data drift vs. frozen `milestone4_backtest.json`**: `data/processed/games_and_labels.parquet` grew from `6,505` games (`2,815` eval games through `2026-12-10`) to `6,519` games (`2,829` eval games through `2026-12-13`, +14 newly completed games on `2026-12-12` and `2026-12-13`).
   - Exact parity check inside `artifacts/past_predictions_audit.json`: slicing the 17-fold OOS predictions to `game_date <= 2026-12-10` (`N = 2,815`) reproduces `milestone4_backtest.json` (`0.225851` vs `0.225853`, ECE `0.014813` vs `0.014878`).
   - On the live `2,829`-game dataset: **M2 = `0.228988`**, **M3 = `0.226717`**, **M4 = `0.225797`** (ECE `0.014523`, `+0.0920 pts` vs M3, 10/10 props beat `recent_400_clim`).
2. **Causality / Leakage Audit (Clean)**:
   - `features.py`, `features_player.py`, `espn_context.py`, `calibration.py`, `models/m3_models.py`, `models/m4_models.py`, and `eval.py` are strictly chronological (`shift(1)`, post-game state updates only, strict date-separated `max(train) < min(cal) <= max(cal) < min(test)` folds).
   - PBP `home_team_spread` is 100% constant within each game across 2022–2027 (verified sign convention: `+` = home team favored, corr `+0.449` with `home_win`).
   - ESPN `over_under` cache has 100% coverage (`corr = +0.450` vs realized game totals), excluding `live` and `betfair` feeds.
   - **Minor baseline impurities logged**:
     - `features.py:_compute_causal_referee_features` updates global league priors per game rather than batched by `game_date` (tiny intra-day effect; individual ref counts unaffected since refs work `<= 1` game/day).
     - `features_player.py:_dnp_rotation` uses fixed heuristic return probabilities.
     - Legacy `m2_prop_ensemble` double-dips `cal_idx` for blend weights (already eliminated in M3/M4/M5).
3. **Contract & Submission Compliance**:
   - `contracts.py`, `submission.py`, and `sportspredict.py` enforce strict `StrictInt` in `[1, 99]`, environment-only credentials, exponential backoff with jitter, per-market fault isolation, 50-item batching, and idempotent dry-run reconciliation.
4. **Live-Inference & Pipeline Bugs Surfaced (Fixed in `405ab53`, Section 5)**:
   - Five concrete bugs were identified in `src/nba_forecast/inference.py`, `src/nba_forecast/data/espn_live.py`, and `src/nba_forecast/cli.py`.

---

## 2. Past Predictions vs. Actual Outcomes

Proof artifact: `artifacts/past_predictions_audit.json` (generated by `scripts/audit_predictions.py`, independently reproduced 100% bit-for-bit in `#12`).

### 2.1 Historical Competition API Availability Note
- `SportsPredictClient` (`src/nba_forecast/sportspredict.py`) exposes read-only `GET /predictions` (`list_predictions`) and `GET /results` (`list_results`) endpoints for fetching historical live bot submissions and settled Brier scores.
- Because the audit environment blocks outbound network access and strictly avoids reading `.env` credentials, those live endpoints were not invoked. All evaluations below use verified local artifacts, newly completed games through `2026-12-13`, and strict walk-forward OOS predictions.

### 2.2 Direct Out-of-Sample Scoring of `artifacts/dry_run_submissions.json` (2026-12-10, 13 Games)
- **Provenance**: Strictly out-of-sample M4 predictions generated by `cli.py:cmd_dry_run_submit` (trained strictly on `game_date < 2026-12-10`), matched 13/13 (`130` prop predictions) against finalized labels in `games_and_labels.parquet`.
- **Overall**: Mean Brier = **`0.253306`** vs. prior historical climatology `0.258647` (**`+0.5341 pts`** skill on an upset-heavy night; actual hit rate `0.5077` vs mean pred `0.4622`).
- **Per-Prop Breakdown (`N = 13` games)**:

| Prop | M4 Brier | Skill vs. Prior Clim (pts) | Mean Pred | Actual Rate |
|---|---:|---:|---:|---:|
| `home_more_turnovers` | `0.19414` | `+7.059` | `0.494` | `0.615` |
| `home_bench_outscores_away` | `0.21075` | `+4.154` | `0.482` | `0.308` |
| `losing_team_player_25_plus_pts` | `0.23709` | `+3.377` | `0.503` | `0.385` |
| `home_more_personal_fouls` | `0.23900` | `+3.344` | `0.448` | `0.692` |
| `any_player_30_plus_pts` | `0.25620` | `+2.240` | `0.517` | `0.385` |
| `both_lead_q4` | `0.27841` | `-0.810` | `0.301` | `0.462` |
| `both_score_25_q1` | `0.26571` | `-1.573` | `0.401` | `0.538` |
| `two_plus_double_doubles` | `0.28067` | `-3.175` | `0.470` | `0.538` |
| `any_player_5_plus_3pm` | `0.26080` | `-3.897` | `0.580` | `0.692` |
| `home_win` | `0.31029` | `-5.377` | `0.426` | `0.462` |

- **Top Dry-Run Misses**: `MIN@SAC` (`106-109`, `home_win` pred `15%`, actual `1`, Brier `0.7225`; `both_lead_q4` pred `26%`, actual `1`, Brier `0.5476`) and `CHI@ORL` (`106-101`, `home_win` pred `78%`, actual `0`, Brier `0.6084`).

### 2.3 Newly Completed Post-M4 Games (`2026-12-12` & `2026-12-13`, 14 Games)
Trained strictly on `game_date <= 2026-12-10` and evaluated strictly out-of-sample on the 14 newly completed games (`140` predictions):
- `recent_400_clim`: `0.242026`
- `m2_prop_ensemble`: `0.216920` (`+2.5106 pts` vs rec400)
- `m3_prop_model`: `0.216756` (`+2.5270 pts` vs rec400)
- **`m4_prop_model`**: **`0.215446`** (**`+2.6580 pts`** vs rec400, **`+0.1310 pts`** vs M3)

---

## 3. Full 2025-26 Chronological Season Simulation & 2026-27 YTD Slice

Proof artifact: `artifacts/season_2026_simulation.json` (generated by `scripts/simulate_season.py`, verified bit-for-bit in `#12`).

- **Protocol**: Expanding-window **weekly** refit cadence (`25` weekly windows across `2025-10-21..2026-04-12` for `season == 2026`, covering all `1,230` STD games = `12,300` predictions; `8` weekly windows across `2026-10-20..2026-12-13` for `season == 2027`, covering `369` games = `3,690` predictions).
- **Hard Causality Assertions**: Every window asserts `max(train_date) < min(cal_date) <= max(cal_date) < min(eval_date)`, disjoint index sets, 100% season coverage with zero dropped/duplicated games, and integer `[1, 99]` outputs (`0` errors).
- **Cadence Finding**: Weekly expanding retraining outperforms monthly retraining (`0.226592` vs `0.226786` on 2025-26 = `+0.0194 pts`; `0.232285` vs `0.232386` on 2026-27 YTD = `+0.0101 pts`).

### 3.1 2025-26 Full-Season Overall Results (`N = 1,230` Games, 25 Weekly Windows)

| Model | Mean Brier | Mean ECE | Skill vs. Clim (pts) | Skill vs. Rec400 (pts) | Total Pts vs. Rec400 |
|---|---:|---:|---:|---:|---:|
| `climatology` | `0.244440` | `0.026674` | `0.0000` | `-0.0789` | `-970.47` |
| `recent_400_clim` | `0.243651` | `0.014979` | `+0.0789` | `0.0000` | `0.00` |
| `m2_prop_ensemble` | `0.229557` | `0.024164` | `+1.4882` | `+1.4094` | `+17,335.01` |
| `m3_prop_model` | `0.227824` | `0.024105` | `+1.6616` | `+1.5827` | `+19,467.33` |
| **`m4_prop_model`** | **`0.226592`** | **`0.023897`** | **`+1.7847`** | **`+1.7059`** | **`+20,982.08`** |
| `m5_prop_model` (Phase 2) | `[PENDING PHASE 2 VERIFIED M5]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

### 3.2 Paired Per-Game Bootstrap 95% CIs (10,000 Game-Level Resamples)

| Comparison | 2025-26 Full Season (`N = 1,230`) | `p(diff <= 0)` | 2026-27 YTD (`N = 369`) | `p(diff <= 0)` |
|---|---|---:|---|---:|
| **M3 vs M2** | **`+0.1734 pts` `[+0.1038, +0.2428]`** | `0.0000` | **`+0.1294 pts` `[+0.0121, +0.2479]`** | `0.0144` |
| **M4 vs M2** | **`+0.2965 pts` `[+0.2101, +0.3842]`** | `0.0000` | **`+0.1889 pts` `[+0.0430, +0.3382]`** | `0.0051` |
| **M4 vs M3** | **`+0.1231 pts` `[+0.0707, +0.1762]`** | `0.0000` | `+0.0595 pts` `[-0.0176, +0.1358]` | `0.0654` |
| **M4 vs Rec400** | **`+1.7059 pts` `[+1.4880, +1.9209]`** | `0.0000` | **`+1.3860 pts` `[+1.0366, +1.7353]`** | `0.0000` |

### 3.3 2025-26 Monthly Progression (M4 beats M3 in 7/7 Months of 2025-26 and 3/3 Months of 2026-27 YTD)

| Month | Games | Rec400 | M2 | M3 | **M4** | M4 ECE | M4 Cum. Brier | M4 vs M3 (pts) | M4 vs Rec400 (pts) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2025-10` | 80 | `0.24457` | `0.24013` | `0.23631` | **`0.23520`** | `0.09765` | `0.23520` | `+0.111` | `+0.937` |
| `2025-11` | 219 | `0.24331` | `0.22695` | `0.22560` | **`0.22381`** | `0.05158` | `0.22686` | `+0.178` | `+1.949` |
| `2025-12` | 197 | `0.24307` | `0.23241` | `0.23153` | **`0.23007`** | `0.06281` | `0.22813` | `+0.146` | `+1.301` |
| `2026-01` | 233 | `0.24462` | `0.23347` | `0.23139` | **`0.23076`** | `0.05872` | `0.22897` | `+0.064` | `+1.386` |
| `2026-02` | 166 | `0.24916` | `0.23180` | `0.22939` | **`0.22762`** | `0.07292` | `0.22872` | `+0.178` | `+2.154` |
| `2026-03` | 239 | `0.24223` | `0.22443` | `0.22240` | **`0.22184`** | `0.04933` | `0.22727` | `+0.055` | `+2.039` |
| `2026-04` | 96 | `0.23651` | `0.22022` | `0.22037` | **`0.21857`** | `0.08842` | `0.22659` | `+0.180` | `+1.795` |
| *`2026-10` (27 YTD)* | 88 | `0.24606` | `0.23693` | `0.23569` | **`0.23555`** | `0.08966` | `0.23555` | `+0.014` | `+1.051` |
| *`2026-11` (27 YTD)* | 215 | `0.24479` | `0.23163` | `0.23064` | **`0.22989`** | `0.04539` | `0.23153` | `+0.075` | `+1.490` |
| *`2026-12` (27 YTD)* | 66 | `0.25068` | `0.23878` | `0.23644` | **`0.23575`** | `0.09186` | `0.23229` | `+0.070` | `+1.493` |

### 3.4 2025-26 Per-Prop Breakdown (`N = 1,230`, Weekly Cadence)

| Prop | Rec400 | M2 | M3 | M4 | M4 ECE | M4 vs M3 (pts) | 95% CI (M4 vs M3) | Sig? |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `home_win` | `0.24795` | `0.19685` | `0.19467` | `0.19467` | `0.0273` | `+0.000` | `[+0.000, +0.000]` | — |
| `two_plus_double_doubles` | `0.25195` | `0.23833` | `0.23585` | `0.23384` | `0.0266` | **`+0.201`** | `[+0.062, +0.338]` | **Yes** |
| `home_bench_outscores_away` | `0.25050` | `0.23812` | `0.23674` | `0.23674` | `0.0399` | `+0.000` | `[+0.000, +0.000]` | — |
| `home_more_turnovers` | `0.24861` | `0.22756` | `0.22390` | `0.22390` | `0.0222` | `+0.000` | `[+0.000, +0.000]` | — |
| `home_more_personal_fouls` | `0.24507` | `0.22683` | `0.22634` | `0.22521` | `0.0310` | `+0.113` | `[-0.083, +0.312]` | No |
| `both_lead_q4` | `0.21290` | `0.20944` | `0.20840` | `0.20840` | `0.0122` | `+0.000` | `[+0.000, +0.000]` | — |
| `both_score_25_q1` | `0.24941` | `0.24843` | `0.24847` | `0.24476` | `0.0141` | **`+0.372`** | `[+0.080, +0.669]` | **Yes** |
| `any_player_30_plus_pts` | `0.24515` | `0.23747` | `0.23472` | `0.23205` | `0.0254` | **`+0.266`** | `[+0.033, +0.498]` | **Yes** |
| `any_player_5_plus_3pm` | `0.23788` | `0.23275` | `0.23071` | `0.23052` | `0.0189` | `+0.019` | `[-0.057, +0.096]` | No |
| `losing_team_player_25_plus_pts` | `0.24709` | `0.23979` | `0.23843` | `0.23583` | `0.0214` | **`+0.261`** | `[+0.069, +0.448]` | **Yes** |

---

## 4. M4 Out-of-Sample Error Anatomy & Regime Diagnostics

Proof artifact: `artifacts/past_predictions_audit.json` (17 monthly folds, `N = 2,829` games/prop = `28,290` predictions; `#8`).

### 4.1 Per-Prop Murphy Decomposition, Calibration Slope & Sharpness

| Prop | Brier | ECE | Rel (pts) | Res (pts) | Skill vs Rec400 | Bias (p-y) | Logit Slope | Diagnosis | Pred Std |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `home_win` | `0.19843` | `0.0203` | `0.064` | `4.939` | `+5.125` | `+0.0006` | `1.012` | Well-cal (tail curve) | `0.2231` |
| `two_plus_double_doubles` | `0.22909` | `0.0147` | `0.054` | `2.012` | `+1.808` | `+0.0078` | `1.030` | Well-cal | `0.1373` |
| `home_bench_outscores_away` | `0.23031` | **`0.0254`** | **`0.098`** | `1.927` | `+2.020` | `-0.0038` | `1.004` | Non-monotonic ECE | `0.1400` |
| `home_more_turnovers` | `0.22319` | `0.0189` | `0.064` | `2.420` | `+2.517` | `+0.0072` | **`1.136`** | **Underconfident** | `0.1422` |
| `home_more_personal_fouls` | `0.22842` | `0.0177` | `0.052` | `1.726` | `+1.936` | `-0.0013` | **`1.112`** | **Underconfident** | `0.1237` |
| `both_lead_q4` | `0.20898` | `0.0042` | `0.018` | `0.257` | `+0.382` | `+0.0004` | **`1.262`** | **Under-dispersed** | `0.0469` |
| `both_score_25_q1` | **`0.24315`** | `0.0153` | `0.037` | `0.600` | `+0.745` | `+0.0036` | `0.951` | Overconfident >0.60 | `0.0867` |
| `any_player_30_plus_pts` | `0.23087` | `0.0158` | `0.032` | `1.326` | `+1.392` | `+0.0073` | `0.955` | Mildly overconfident | `0.1227` |
| `any_player_5_plus_3pm` | `0.22963` | `0.0065` | `0.013` | `0.581` | `+0.692` | `+0.0030` | **`0.904`** | **Overconfident** | `0.0875` |
| `losing_team_player_25_plus_pts` | `0.23591` | `0.0065` | `0.015` | `1.097` | `+1.143` | `+0.0015` | `0.944` | Mildly overconfident | `0.1144` |

**Key Diagnostic Findings (which directly guided Phase 1 feature & model engineering)**:
1. **Resolution bottlenecks**: `both_lead_q4` (`+0.382 pts`, `std = 0.0469`), `any_player_5_plus_3pm` (`+0.692 pts`), `both_score_25_q1` (`+0.745 pts`, highest raw Brier `0.24315`), and `losing_team_player_25_plus_pts` (`+1.143 pts`, 2nd highest Brier `0.23591`).
2. **Underconfidence (`slope > 1.11`)**: `both_lead_q4` (`1.262`), `home_more_turnovers` (`1.136`, `[0.2,0.3)` pred `0.257` vs obs `0.205`, `[0.8,0.9)` pred `0.831` vs obs `0.952`), and `home_more_personal_fouls` (`1.112`). Heavy Ridge/LR regularization over-shrunk predictions toward 0.50.
3. **Overconfidence (`slope < 0.96`)**: `any_player_5_plus_3pm` (`0.904`), `losing_team_player_25_plus_pts` (`0.944`), `both_score_25_q1` (`0.951`, `[0.6,0.7)` pred `0.642` vs obs `0.601`), `any_player_30_plus_pts` (`0.955`).
4. **Calibration / ECE Hotspots**: `home_bench_outscores_away` (`ECE = 0.0254`, Murphy reliability `0.098 pts` — ~2x every other prop, driven by blowout garbage-time variance) and `home_win` (`ECE = 0.0203`, `[0.5,0.6)` pred `0.561` vs obs `0.514`; tails `[0.0,0.2)` and `[0.9,1.0]` steeper than linear spread logistic).
5. **Worst Individual Misses**: Driven almost entirely by massive regular-season upsets (`SA@GS` `+17.5` spread, pred `91%` -> `0`, Brier `0.8281`; `WSH@DET` `+17.0`, pred `90%` -> `0`, Brier `0.8100`; `CHI@MIN` `+16.5`, pred `90%` -> `0`, Brier `0.8100`), confirming that extreme probability calibration matters disproportionately under quadratic Brier scoring.

### 4.2 Performance Across Operational Regimes (`N = 2,829`)

| Regime Slice | N Games | M4 Brier | Rec400 Brier | Skill vs Rec400 | Mean ECE | Key Per-Prop Note |
|---|---:|---:|---:|---:|---:|---|
| Season 2025 (`2024-25`) | 1,230 | `0.222832` | `0.242338` | `+1.951 pts` | `0.02350` | Strongest season |
| Season 2026 (`2025-26`) | 1,230 | `0.226786` | `0.243849` | `+1.706 pts` | `0.02522` | Consistent across all 10 props |
| Season 2027 YTD (`2026-27`) | 369 | `0.232386` | `0.246657` | `+1.427 pts` | `0.03796` | `30+pts` (`+0.066`), `losing_25+` (`+0.134`), `q4` (`+0.104`) compressed early season |
| **Very Early (`min_gp <= 5`)** | 284 | `0.229504` | `0.243003` | **`+1.350 pts`** | **`0.04560`** | `q1` collapses to `+0.110` vs `+0.999` late; `30+pts` `+0.338` vs `+1.750` late |
| Early (`min_gp 6..15`) | 458 | `0.226769` | `0.244637` | `+1.787 pts` | `0.04002` | `losing_25+` still weak (`+0.431`) |
| Mid (`min_gp 16..55`) | 1,326 | `0.227666` | `0.244293` | `+1.663 pts` | `0.02528` | Stable |
| Late (`min_gp > 55`) | 761 | `0.220572` | `0.241836` | **`+2.126 pts`** | `0.03244` | Highest skill (`home_win +8.038`, `tov +3.281`) |
| Close Spread (`|spread| <= 4.5`) | 1,086 | `0.232901` | `0.245846` | `+1.294 pts` | `0.02525` | Lower natural resolution |
| Medium Spread (`4.5 < |spread| <= 9.5`) | 1,051 | `0.227310` | `0.243038` | `+1.573 pts` | `0.01971` | Best calibration |
| Blowout Spread (`|spread| > 9.5`) | 692 | `0.212351` | `0.240757` | **`+2.841 pts`** | `0.03427` | Highest skill |
| Home Favorite (`spread > 0`) | 1,658 | `0.224409` | `0.241040` | `+1.663 pts` | `0.01911` | Balanced |
| Away Favorite (`spread < 0`) | 1,167 | `0.227655` | `0.247048` | `+1.939 pts` | `0.02333` | Higher skill vs rec400 |
| Officials Known (`ref_crew_known == 1`) | 2,822 | `0.225684` | `0.243526` | `+1.784 pts` | `0.01474` | 99.75% historical coverage |
| Officials Missing (`ref_crew_known == 0`) | 7 | `0.271331` | `0.256346` | `-1.499 pts` | `0.33571` | Tiny N=7 historical sample (see §9 stress test) |
| Neither B2B / Home B2B / Away B2B / Both B2B | 1987/330/351/161 | `0.2257`–`0.2298` | `0.2422`–`0.2481` | `+1.671`–`+1.831` | `0.018`–`0.064` | Consistent skill across rest states |

---

## 5. Live-Inference & Pipeline Bug Fixes (`405ab53`, Verified `#17`)

All 5 live-inference and training-pipeline bugs discovered during the baseline audit (`#7`) were fixed in `405ab53` (`swarm-auditor-63999cf9`) and independently verified (`#17`, `72 passed`, `ruff` clean):

1. **Bug 1 — ESPN Rematch Collision & Home/Away Orientation (`src/nba_forecast/inference.py`)**:
   - *Defect*: `resolve_upcoming_espn_game_id` matched home/away teams interchangeably within `±2` days, causing rematches to collide on the same `espn_game_id`, attach inverted spreads, and overwrite `match_id_by_game_id[gid]`.
   - *Fix*: Enforced strict `(home_id == home_id) & (away_id == away_id)` orientation, closest `date_diff` + closest `game_date_time` tie-breaking, `exclude_game_ids`, and a `used_game_ids` collision guard assigning unique negative synthetic IDs on duplicate explicit `espn_game_id`.
2. **Bug 2 — Multi-Day Upcoming Dummy-Zero Stub Contamination (`src/nba_forecast/inference.py`)**:
   - *Defect*: Appending multi-day upcoming stubs (`0` scores/Q1/bench) together before `build_pregame_features` caused a team's Day-1 dummy `0` game to contaminate Day-2 `pts_for`, `q1_for`, `bench_for`, `rest_days`, `is_b2b`, `games_last_7d`, and `season_game_num`.
   - *Fix*: Added `_partition_team_disjoint_batches` so each batch contains each team at most once and runs strictly against completed `historical_games_df` alone, preserving input order. Regression test proves bit-for-bit equality between batched Day-2 and solo Day-2 inference.
3. **Bug 3 — UTC vs. US Eastern NBA `game_date` Mismatch (`src/nba_forecast/inference.py`)**:
   - *Defect*: Upcoming `game_date` and `target_date` used UTC calendar dates, diverging by `+1` day from historical US Eastern NBA dates in `games_and_labels.parquet` on **77.2%** of games (`5,033 / 6,519`), inflating `rest_days` by +1 and misclassifying B2B games as rested.
   - *Fix*: Added `_to_nba_game_date` using `ZoneInfo("America/New_York")` for both ESPN schedule matching and upcoming stub `game_date`.
4. **Bug 4 — Excluded Odds Provider Fallback (`src/nba_forecast/data/espn_live.py`)**:
   - *Defect*: If all `pickcenter` entries were excluded providers (`live`, `betfair`), code fell back to `pickcenter[0]`.
   - *Fix*: Removed fallback so `odds` cleanly remains `None` when only excluded feeds exist.
5. **Bug 5 — Raw Row Calibration Split (`src/nba_forecast/cli.py`)**:
   - *Defect*: `_train_prop_predictions` split calibration via raw `iloc[-400:]`, allowing same-day games to straddle train and calibration.
   - *Fix*: Added `split_train_cal_by_date` enforcing `train_dates.max() < cal_dates.min()` matching `eval.py`.

---

## 6. Team, Game-Flow, Rotation & Opponent-Adjusted Feature Ablations (`c5ea974`, Verified `#22`)

Branch `swarm-feat-team-84897dbc` (`src/nba_forecast/features.py`, `src/nba_forecast/models/m4_models.py`, `tests/test_features.py`; 68 new causal features emitted, 49 wired into M4; `0.00e+00` max diff across all 426 existing features; M2 `0.228988` and M3 `0.226717` preserved bit-for-bit).

### 6.1 Verified 17-Fold Per-Prop Results (`N = 2,829`, 10k Paired Bootstrap)
- **Overall**: M4 **`0.225797 -> 0.225226`** (**`+0.0571 pts`**, 95% CI **`[+0.0386, +0.0759]`**, `t = +5.98`, `p = 0.00000`), Mean ECE **`0.014523 -> 0.013887`**, **17/17 folds improved** (`worst = +0.0213`, `best = +0.2117`), **3/3 seasons improved** (`2025: +0.0473`, `2026: +0.0725`, `2027: +0.0384`).

| Prop | Base M4 | New M4 | Delta (pts) | 95% CI (pts) | ECE (Base->New) | Folds | Wired Feature Additions |
|---|---:|---:|---:|---|---:|---:|---|
| `home_bench_outscores_away` | `0.230311` | `0.228693` | **`+0.1618`** | `[+0.0458, +0.2734]` | `0.02539->0.02192` | 12/17 | +13: bench pts/usage/FGA shares, market-scaled bench exp, spread×bench share, online opp-adj bench diff |
| `any_player_5_plus_3pm` | `0.229628` | `0.228785` | **`+0.0843`** | `[+0.0160, +0.1528]` | `0.00653->0.00678` | 13/17 | +5: pace×3PA rate, opp 3P% allowed, online opp-adj 3PM expectations (`h/a/sum`) |
| `home_more_turnovers` | `0.223186` | `0.222532` | **`+0.0654`** | `[+0.0151, +0.1144]` | `0.01890->0.01723` | 13/17 | +3: fast-break matchup diff, unforced TOV EWMA(25, 60) diffs |
| `any_player_30_plus_pts` | `0.230868` | `0.230285` | `+0.0583` | `[-0.0054, +0.1229]` | `0.01577->0.00867` | 10/17 | +4: team/opp eFG% EWMA(60), starter expected pts EWMA(25) |
| `home_more_personal_fouls` | `0.228421` | `0.227911` | **`+0.0510`** | `[+0.0028, +0.1024]` | `0.01771->0.02262` | 11/17 | +5: blocks diff, starter foul shares, matchup expected foul diff EWMA(25, 60) |
| `both_lead_q4` | `0.208976` | `0.208472` | **`+0.0504`** | `[+0.0039, +0.0980]` | `0.00417->0.00981` | 12/17 | +4: `market_spread_gauss_pdf`, Brownian-bridge Q4 both-lead prob, Q3-close-5/8 EWMA(60) |
| `both_score_25_q1` | `0.243154` | `0.242651` | `+0.0503` | `[-0.0015, +0.1041]` | `0.01529->0.00843` | 10/17 | +12: GP-blended Q1 priors, expected pts/off-rtg/def-rtg/pace EWMA(25) |
| `losing_team_player_25_plus_pts` | `0.235909` | `0.235626` | `+0.0283` | `[-0.0095, +0.0643]` | `0.00653->0.00561` | 12/17 | +2: expected starter pts EWMA(25) (`home/away`) |
| `two_plus_double_doubles` | `0.229093` | `0.228879` | `+0.0214` | `[-0.0053, +0.0480]` | `0.01470->0.01755` | 10/17 | +1: `sum_is_b2b` |
| `home_win` | `0.198427` | `0.198427` | `+0.0000` | `[+0.0000, +0.0000]` | `0.02025->0.02025` | 0/17 | Unchanged (market spread remains dominant) |

### 6.2 Rejected Team Feature Ideas (Exact Deltas vs. Base M4)
- `home_win`: `+elo_mkt_diff` (`-0.0162`), `+adj_net_rtg_diff` (`-0.0088`), `+rest_b2b` (`-0.0277`), `+schedule_fatigue` (`-0.0187`), `+spread_nonlinear` (`+0.0003` noise).
- `both_lead_q4`: `+market_total` (`-0.0112`), `+sum_fg3a_rate_ewm25` (`-0.0168`), `+q4_ewm60_history` (`-0.0098`), `+pbp_q4_lc_swing_cb` (`-0.0080`), `+schedule_fatigue` (`-0.0028`).
- `both_score_25_q1`: `+mkt_q1_share_all` (`-0.0147`), `+mkt_starter_pts` (`-0.0063`), `+q1_het_prob` (`-0.0190`), `+pbp_q1_all` (`-0.0425`), `+ref_total_fouls` (`-0.0078`).
- `home_more_personal_fouls`: residual referee EB variants (`-0.0073` to `-0.0227`), `+ref_fta_eb` (`-0.0097`), `+intent_foul_spread` (`-0.0005`), `+ewm60_foul_style` (`-0.0118`), `+two_pa_oreb_fb` (`-0.0051`), `+schedule_fatigue` (`-0.0130`), `+adj_fouls_exp_diff` (unstable across seasons: `2025 -0.008, 2026 +0.162, 2027 -0.033`).
- `home_more_turnovers`: `+adj_tov_ratings` (`-0.0076`), `+split_tov_ewm` (`-0.0243`), `+schedule_fatigue` (`-0.0380`), `+market_total_pace` (`-0.0138`), `+ast_to_tov` (`-0.0124`).
- `home_bench_outscores_away`: `+schedule_fatigue` (`-0.0390`), `+dnp_star_diff` (`-0.0137`).
- Player props: `30+pts +q4_closeness_max_pts` (`-0.0355`), `5+3pm +opp_fg3a_rate_ewm25` (`-0.0318`), `2+DD +adj_pace_efg` (`+0.0016`, ECE hurt to `0.0260`).

### 6.3 Causality Proof (`#22`)
- Verifier independently rebuilt the `6,519 × 494` feature table from `data/raw` (`0.00e+00` diff on all 426 baseline columns) and ran a real-data future+self mutation test (`>= 2026-12-01`): **0 leaks** across all 494 features on strictly prior games (`n = 6,453`) and **0 leaks** across all 68 new features even on same-day `2026-12-01` mutations (confirming `game_date`-batched online opponent-adjusted ratings).

### 6.4 Early-Season Prior Carryover & `home_win` Follow-Up (`#28`, stacked on `c5ea974`)
- **Season-Boundary Team EB Shrinkage (`seb_*`, `N = 2,829`, `GP<=5` `n=258`, `GP<=15` `n=710`, `GP>15` `n=2,119`)**: **REJECTED** (`c5ea974` kept clean).
  - Baseline `c5ea974` shows sharpest early-season collapse on `both_score_25_q1` (`GP<=5`: `0.25200`, `-0.04 pts` vs `rec400` vs `+0.91 pts` at `GP>15`), `any_player_30_plus_pts` (`+0.17` vs `+1.63`), `both_lead_q4` (`+0.19`), and `home_bench_outscores_away` (`+1.22` vs `+2.34`).
  - While `seb_*` lifted `both_score_25_q1` in `GP<=15` (`+0.092` to `+0.167 pts`) and `GP<=5` (`+0.077` to `+0.130 pts`), global Ridge/LR models traded off `GP>15` accuracy (`-0.060` to `-0.109 pts`) and worsened ECE (`0.00843 -> 0.0118–0.0145`), leaving overall delta neutral/negative (`-0.0450` to `+0.0113 pts`).
  - Across other props, team-level `seb_*` was noise or negative (`30+pts -0.0346`, `fouls -0.0275`, `5+3pm -0.0165`, `losing_25+ -0.0088`, `bench +0.0030`, `q4 +0.0053`, `tov +0.0290` noisy/ECE+), confirming early-season weakness is driven by offseason roster turnover rather than team-EWMA carryover mechanics.
- **Bonus `home_win` Cubic Spread Diagnostic**: Adding a single cubic term `(market_home_spread / 10.0) ** 3` to `LR(alpha=1.0)` improved `home_win` from `0.198427 -> 0.198145` (**`+0.0282 pts`**, 95% CI `[-0.0093, +0.0650]`, `t = +1.50`, **14/17 folds**, **3/3 seasons**, ECE **`0.02025 -> 0.01362`**) — simpler and stronger than multi-knot spline (`+0.0166 pts`); rejected `spread/sqrt(total)` (`-0.0117`), `pos_spread` (`-0.0114`), `spread_x_early` (`-0.0059`).

---

## 7. Player, Lineup, Starter-Promotion & Matchup Feature Ablations (`6b26adb`, Verified `#27`)

Branch `swarm-feat-player-08a8b7cd` (`src/nba_forecast/features_player.py`, `src/nba_forecast/models/m4_models.py`, `tests/test_features_player.py`; 42 `v2_*` features emitted with 0 NaNs/infs, 29 wired; `0.00e+00` max diff across all 426 baseline columns; M2/M3 preserved bit-for-bit).

### 7.1 Verified 17-Fold Per-Prop Results (`N = 2,829` Author / `N = 2,840` Refreshed Verifier Reproduction)
- **Author (`N = 2,829` thru Dec 13, `#23`)**: M4 **`0.225797 -> 0.225010`** (**`+0.0787 pts`**, 95% CI `[+0.0522, +0.1068]`, ECE `0.014523 -> 0.013191`, **17/17 folds**).
- **Independent Verifier Reproduction (`N = 2,840` including 11 new `2026-12-14` games, `#27`)**: M4 **`0.225779 -> 0.224991`** (**`+0.0788 pts`**, 95% CI **`[+0.0518, +0.1061]`**, `t = +5.72`, `p = 0.00000`), Mean ECE **`0.014235 -> 0.012943`**, **17/17 folds improved** (`worst = +0.0260`, `best = +0.1859`), **3/3 seasons improved** (`2025: +0.0757`, `2026: +0.0754`, `2027 (n=380): +0.0995`), **7/7 targeted props improved** (**5/7 individually 95%-significant** on `N=2,840`: `bench +0.2245`, `tov +0.1540`, `fouls +0.1469`, `losing_25 +0.0901`, `2+DD +0.0623`; plus `30+pts +0.0736`, `5+3pm +0.0364`).

| Prop | Base M4 | New M4 | Delta (pts) | 95% CI (pts) | ECE (Base->New) | Folds | Wired Feature Additions |
|---|---:|---:|---:|---|---:|---:|---|
| `home_bench_outscores_away` | `0.230311` | `0.228105` | **`+0.2206`** | `[+0.0339, +0.4041]` | `0.02539->0.01218` | 14/17 | +7: explicit Starting-5 + 6th-man promotion, bench-only PPG/min, bench depth, opp bench allowed, implied bench mins |
| `home_more_turnovers` | `0.223186` | `0.221631` | **`+0.1555`** | `[+0.0503, +0.2637]` | `0.01890->0.01452` | 12/17 | +5: minutes-normalized active-lineup steals/turnovers + fast-EWMA steals |
| `home_more_personal_fouls` | `0.228421` | `0.226970` | **`+0.1451`** | `[+0.0454, +0.2532]` | `0.01771->0.01513` | 12/17 | +4: minutes-normalized active-lineup foul-drawing (FTA, 2PA paint/rim, FTA rate, OREB) |
| `losing_team_player_25_plus_pts` | `0.235909` | `0.234990` | **`+0.0919`** | `[+0.0227, +0.1610]` | `0.00653->0.00913` | 13/17 | +2: expected loser 25+ rate + opp-allowed-in-wins combo; inverse-Mills conditional-on-loss EB logit |
| `any_player_30_plus_pts` | `0.230868` | `0.230128` | `+0.0741` | `[-0.0081, +0.1553]` | `0.01577->0.01132` | 10/17 | +4: star pts share concentration, opp #1-scorer allowance, available 20+ PPG depth, season-reset roster |
| `two_plus_double_doubles` | `0.229093` | `0.228468` | `+0.0624` | `[-0.0013, +0.1207]` | `0.01470->0.02207` | 12/17 | +3: top-3 players' Parametric-Prior EB DD probs (`v2_top1/2/3_p_dd`) + season-reset roster |
| `any_player_5_plus_3pm` | `0.229628` | `0.229252` | `+0.0376` | `[-0.0176, +0.0914]` | `0.00653->0.00785` | 12/17 | +4: opp 3PM & 5+3PM allowed, Negative Binomial (`Fano~1.25`) EB logit, `v2_top1_3pa_max` |

### 7.2 Key Rejected Player Ideas (`#23`)
- Foul-committing player projection (`add_proj_pf`: `-0.0016 pts`) lost badly to foul-drawing lineup features (`+0.1451 pts`).
- Replacing existing `cont_*`/`dnp_*` features with standalone `v2` EB probabilities regressed `2+DD` (`-0.0359`), `30+pts` (`-0.0127`), `5+3pm` (`-0.0109`), and `losing_25+` (`-0.0074`).
- `home_bench_outscores_away`: `add_missing_starters` (`-0.0293 pts`).
- `any_player_5_plus_3pm`: `only_top1_3pa+sd` (`-0.0293`), `add_top4_depth` (`-0.0134`).
- `any_player_30_plus_pts`: `add_eb_full_dist` (`-0.0311`).
- Causality & live-injury parity (**Verified `#27`**): Verifier audited `features_player.py` line-by-line (Negative Binomial PMF, Inverse Mills conditional-loss expectation, starter-promotion `injured_out_by_game` handling, post-game updates), verified `0.00e+00` diff on all 426 existing columns and 0 NaNs/infs across all 42 `v2_*` columns, and ran a real-data future+self mutation test (`>= 2026-12-01`): **0 leaks** on strictly prior games (`n = 6,453`) AND **0 leaks** on same-day `2026-12-01` mutations; `66 passed`, `ruff` clean.

---

## 8. Model Architecture & Calibration Ablations (`967fb90`, Verified `#24`)

Branch `swarm-model-cal-d4afd5a1` (`src/nba_forecast/calibration.py`, `src/nba_forecast/models/m5_models.py`, `tests/test_m5_models.py`; zero edits to `features*` or M2/M3/M4 models -> M2/M3/M4 preserved bit-for-bit).

### 8.1 Verified 17-Fold Results on Baseline Features (`N = 2,829`, 10k Paired Bootstrap)
- **M5 (`brier_platt`, default)**: **`0.225797 -> 0.225315`** (**`+0.0482 pts`**, 95% CI **`[+0.0293, +0.0669]`**, `t = +5.02`, `p = 0.00000`), Mean ECE **`0.014755`** (`<= 0.0170` PASS), **15/17 folds won** (`worst = -0.0166`, `best = +0.1720`), **10/10 props improved**, **3/3 seasons improved** (`2025: +0.0387`, `2026: +0.0624`, `2027: +0.0325`).
- **M5 (`player_cal_method="beta"`)**: **`0.225302`** (**`+0.0495 pts`**, 95% CI **`[+0.0298, +0.0690]`**, `t = +4.97`, **15/17 folds**, Mean ECE `0.014692`).

| Prop | Base M4 | M5 (`brier_platt`) | Delta (pts) | 95% CI (pts) | ECE (M4->M5) | Folds | Architectural Change |
|---|---:|---:|---:|---|---:|---:|---|
| `any_player_30_plus_pts` | `0.230868` | `0.230083` | **`+0.0785`** | `[+0.0155, +0.1426]` | `0.01577->0.01498` | 11/17 | 75/25 LR+LGBM + post-blend `brier_platt` + legacy `pb_*` pruning |
| `two_plus_double_doubles` | `0.229093` | `0.228374` | **`+0.0718`** | `[+0.0029, +0.1400]` | `0.01470->0.01980` | 11/17 | 75/25 LR+LGBM + post-blend `brier_platt` (`beta`: `+0.0919`) |
| `losing_team_player_25_plus_pts` | `0.235909` | `0.235356` | `+0.0553` | `[-0.0242, +0.1326]` | `0.00653->0.01146` | 10/17 | 75/25 LR+LGBM + post-blend `brier_platt` + pruning |
| `any_player_5_plus_3pm` | `0.229628` | `0.229122` | `+0.0506` | `[-0.0464, +0.1447]` | `0.00653->0.01135` | 11/17 | 75/25 LR+LGBM + post-blend `brier_platt` (`beta`: `+0.0624`) |
| `home_more_turnovers` | `0.223186` | `0.222699` | **`+0.0487`** | `[+0.0119, +0.0833]` | `0.01890->0.01962` | **16/17** | Pure continuous Ridge margin + 3-block nested OOF + Student-t(`df=10`) CDF |
| `home_bench_outscores_away` | `0.230311` | `0.229833` | **`+0.0478`** | `[+0.0071, +0.0897]` | `0.02539->0.01830` | 12/17 | 75/25 Ridge+LGBMRegressor margin + nested OOF heteroscedastic `Var ~ |spread|` |
| `both_score_25_q1` | `0.243154` | `0.242758` | `+0.0396` | `[-0.0061, +0.0851]` | `0.01529->0.01132` | 13/17 | Exact Bivariate Normal CDF (`rho~+0.316`) + `brier_platt` + 25% LR(`alpha=100`) |
| `both_lead_q4` | `0.208976` | `0.208608` | `+0.0368` | `[-0.0056, +0.0804]` | `0.00417->0.00799` | 11/17 | 50/50 LR(`alpha=10`) + quadratic Spline(`|spread|`) |
| `home_more_personal_fouls` | `0.228421` | `0.228060` | `+0.0361` | `[-0.0106, +0.0809]` | `0.01771->0.01709` | 10/17 | Pure continuous Ridge margin + 3-block nested OOF + Student-t(`df=10`) CDF |
| `home_win` | `0.198427` | `0.198261` | `+0.0166` | `[-0.0087, +0.0421]` | `0.02025->0.01563` | 14/17 | 50/50 LR(`alpha=1`) + cubic Spline(`spread`) |

### 8.2 Rejected Model & Calibration Ideas (Exact 17-Fold Deltas vs. M4 `0.225797`)
- **Global Recency Sample Weighting** (hurts across all tested half-lives): `1000g` (`-0.0449 pts`), `1500g` (`-0.0228`), `2500g` (`-0.0080`), `4000g` (`-0.0002`), `365d` (`-0.0366`), `730d` (`-0.0076`), `1095d` (`-0.0009`).
- **Alternative Calibrators (5 props)**: `isotonic` (`-0.1907 pts`, ECE `0.0282`), `logit_shrink` (`-0.1835`), intercept-free `temperature` (`-0.1610` — fails to adjust seasonal base-rate drift), `identity` (`-0.2223`), sklearn penalized Platt `a5/a10` (`-0.0536/-0.1512`). Post-hoc calibration on 3 margin props: `bias` (`-0.0799`), `temp` (`-0.0179`), `platt` (`-0.1179`).
- **Tighter Probability Clipping**: `[0.03,0.97]` and `[0.05,0.95]` neutral (`-0.0000`), `[0.08,0.92]` (`-0.0002`); retained `[0.01, 0.99]`. Note: nearest-integer rounding `round(p*100)` is mathematically Brier-optimal because `E[(Y - q)^2] = Var(Y) + (p - q)^2`.
- **Player-Prop Alternatives**: Refitting on `train+cal` before post-blend cal (`+0.0218` vs `+0.0441` — double-counts seasonal intercept shift on `x_cal`), `lgbm_only` (`-0.0670`), `lgbm_reg_only` (`-0.1271`), `hgb_only` (`-0.1166`), 4-model ensemble (`-0.0541`), SLSQP+clim (`-0.0829`).
- **Non-Player Alternatives**: `home_win` `spread/sqrt(total)` (`-0.0117`), `spread+elo+rest` (`-0.0322`), `margin_cdf` (`-0.0274`); `both_lead_q4` `q3_abs_margin` aux (`-0.0368`), `lr+lgbm` (`-0.0103`); `tov/fouls` Huber (`-0.0933/-0.0658`), `LGBMRegressor` (`-0.0589/-0.0278`), `HGBRegressor` (`-0.0644/-0.0465`).

### 8.3 Anti-Leakage Proof & Selection-Optimism Disclosure (`#21`, `#24`)
- **Per-fold causality verified (`#24`)**: Every scaler, spline basis, base learner, nested `_chronological_oof_blocks` residual scale/heteroscedastic OLS, bivariate Q1 covariance `(sigma_h, sigma_a, rho)`, and `brier_platt`/`beta` calibrator is fit strictly inside each fold's `(train_idx, cal_idx) < test_idx`; verified by `test_m5_zero_future_leakage_on_test_mutation`.
- **Honest Selection-Optimism Caveat (`#21`)**: Across Phase 1 (`feat-team`, `feat-player`, and especially `model-cal`'s ~100 hyperparameter/architecture configurations), design choices were compared on the shared 17-fold OOS Brier benchmark rather than strictly nested inner CV. Consequently, point estimates carry modest selection optimism and true forward gains may be slightly smaller than in-sample-selected CV deltas. Strong counter-evidence against pure overfitting: **all 3 seasons improved**, **10/10 props improved** on M5, **17/17 folds improved** on team & player features, **15/17 folds improved** on M5 (`t = +5.02` to `+5.98`), and most gains stem from structural domain priors (Student-t kurtosis, bivariate Q1 correlation `rho ~ 0.316`, heteroscedastic blowout bench variance, 6th-man starter promotion, and Brier-loss calibration).

---

## 9. Quantitative Skipping Policy & Missing-Feed Stress Evidence

Proof artifact: `artifacts/past_predictions_audit.json` (`missing_feed_stress_tests`, `by_team_games_played`, `by_edge_vs_rec400_all_props`), supplemented by `#19 §4` / `#21`.

> **Disclosure**: All outage & skipping numbers below are measured on **M4** against **`recent_400_clim`** (`N = 2,829` games = `28,290` predictions), not against actual live SportsPredict crowd Brier (which was unavailable offline).

### 9.1 Controlled Missing-Feed Stress Tests (Test-Time Feed Outage)

| Live Feed Outage Scenario | Overall Mean Delta | Affected Props & Exact Brier Degradation (pts) | Remaining Skill vs Rec400 | Policy Recommendation |
|---|---:|---|---:|---|
| **Missing `market_home_spread`** (Elo fallback active) | **`-0.1958 pts`** | `home_win -1.2301`, `both_lead_q4 -0.2792`, `fouls -0.1796`, `tov -0.1622`, `losing_25+ -0.1062` | `both_lead_q4` drops to `+0.103 pts` | **SKIP `home_win` & `both_lead_q4`** if spread unavailable |
| **Missing `market_total`** (`market_total_available = 0`) | **`-0.2092 pts`** | `any_player_30_plus_pts -0.7734`, `both_score_25_q1 -0.6890`, `losing_25+ -0.3713`, `2+DD -0.1873`, `5+3pm -0.0715` | `both_score_25_q1` drops to `+0.056 pts` | **SKIP `both_score_25_q1`** (and optionally `30+pts`) if total unavailable |
| **Missing Officials (`ref_crew_known = 0`)** | `-0.0125 pts` | `home_more_personal_fouls -0.1247` only | `fouls` retains `+1.811 pts` | **DO NOT skip** (strong team/lineup signal remains) |

### 9.2 Early-Season & Edge-Magnitude Slices
- **Early Season (`min_gp <= 5`, `n = 284`)**: Still retains `+1.350 pts` overall (`0/10` props negative vs `rec400`). Only at **`GP <= 2`** (`n = 144`, 5.1% of games) do props turn negative vs `rec400` (`both_score_25_q1: -0.93 pts`, `home_bench: -0.08`, `30+pts: -0.05`; on `GP == 0` season openers: `fouls -2.11`, `q1 -1.59`, `30+pts -1.19`).
- **Edge vs. `rec400` Distribution (`N = 28,290` predictions)**:

| `|p_m4 - p_rec400|` Bucket | Predictions | Share | M4 Brier | Rec400 Brier | Skill vs Rec400 |
|---|---:|---:|---:|---:|---:|
| `< 0.02` | 3,765 | 13.3% | `0.240555` | `0.240838` | **`+0.028 pts`** (0.2% of total pts) |
| `[0.02, 0.05)` | 6,454 | 22.8% | `0.240102` | `0.241617` | `+0.151 pts` |
| `[0.05, 0.10)` | 7,223 | 25.5% | `0.236536` | `0.242770` | `+0.623 pts` |
| `[0.10, 0.20)` | 7,375 | 26.1% | `0.219365` | `0.243161` | `+2.380 pts` |
| `>= 0.20` | 3,473 | 12.3% | `0.174540` | `0.252596` | **`+7.806 pts`** |

---

## 10. Phase 2 Combined M5 Integration (`[PENDING PHASE 2 VERIFIED M5]`)

- **Combined Additive 17-Fold Ablation Table (`M4-base` vs `M4+team` vs `M4+player` vs `M4+team+player` vs `M5-arch-only` vs `M5-combined`)**: `[PENDING PHASE 2 VERIFIED M5]`
- **Combined M5 Season-by-Season Breakdown (`2025 / 2026 / 2027 YTD`)**: `[PENDING PHASE 2 VERIFIED M5]`
- **Updated 2025-26 Full-Season & 2026-27 YTD Weekly Simulation with M5 (`artifacts/season_2026_simulation.json`)**: `[PENDING PHASE 2 VERIFIED M5]`
- **Final Verifier Sign-Off on Combined M5 Commit**: `[PENDING PHASE 2 VERIFIED M5]`

---

## 11. Artifact Index, Commit Ledger & Exact Reproduction Commands

### Commit Ledger
| Commit | Branch | Scope | Verifier Status |
|---|---|---|---|
| `4f740cb` | `feat/m4-totals-refs-dnp` | Baseline M1–M4 codebase | Audited (`#7`) |
| `b5d70a0` | `swarm-auditor-63999cf9` | `scripts/audit_predictions.py`, `scripts/simulate_season.py`, `tests/test_simulate_season.py`, `artifacts/past_predictions_audit.json`, `artifacts/season_2026_simulation.json` | **PASS (`#12`)** |
| `405ab53` | `swarm-auditor-63999cf9` | 5 live-inference & pipeline bug fixes (`inference.py`, `espn_live.py`, `cli.py`, regression tests) | **PASS (`#17`)** |
| `c5ea974` | `swarm-feat-team-84897dbc` | Team/game-flow/rotation/opp-adj features (`features.py`, `m4_models.py`, `test_features.py`) | **PASS (`#22`)** |
| `967fb90` | `swarm-model-cal-d4afd5a1` | `M5PropModel` + Brier-optimal calibrators (`calibration.py`, `m5_models.py`, `test_m5_models.py`) | **PASS (`#24`)** |
| `6b26adb` | `swarm-feat-player-08a8b7cd` | V2 player/lineup/starter-promotion features (`features_player.py`, `m4_models.py`, `test_features_player.py`) | **PASS (`#27`)** |
| `[PENDING]` | Phase 2 integrated branch | Combined M5 + `--model m5` CLI + `artifacts/milestone5_backtest.json` | `[PENDING PHASE 2 VERIFIED M5]` |

### Reproduction Commands
```bash
# 1. Lint & full unit/causality/regression test suite
.venv/bin/ruff check src tests scripts
.venv/bin/pytest -q

# 2. Rebuild strictly causal pre-game feature matrix from data/raw
.venv/bin/python -m nba_forecast.cli build-dataset

# 3. 17-fold chronological walk-forward benchmark (M2 / M3 / M4 [/ M5 after Phase 2])
.venv/bin/python scripts/hillclimb_eval.py

# 4. Past predictions audit & M4 OOS error anatomy -> artifacts/past_predictions_audit.json
.venv/bin/python scripts/audit_predictions.py \
  --data-dir data/processed \
  --artifacts-dir artifacts \
  --out artifacts/past_predictions_audit.json

# 5. Full 2025-26 & 2026-27 YTD weekly chronological simulation -> artifacts/season_2026_simulation.json
.venv/bin/python scripts/simulate_season.py \
  --data-dir data/processed \
  --cadence weekly \
  --out artifacts/season_2026_simulation.json
```
