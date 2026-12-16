# NBA AI Forecasting Model — Findings, Ablations, and Proofs

**Competition**: The Forecasters Challenge (Schedule A — 10 NBA Yes/No game props, integer probabilities `1..99`, scored by Brier score and crowd-benchmarked points `(Crowd_Brier - Your_Brier) * 100`)  
**Dataset Snapshot**: `data/processed/games_and_labels.parquet` & `pregame_features.parquet` — **6,530 STD NBA regular-season games × 536 strictly causal pre-game features** across 6 seasons (`2022–2026`: 1,230 games/season; `2027 YTD`: 380 games through `2026-12-14`; earlier Phase 1 audits ran on `6,519` games through `2026-12-13` and are noted explicitly below).  
**Primary Benchmarks**:
- **17-Fold Strict Chronological Monthly Walk-Forward CV** (`2024-10` through `2026-12`, **N = 2,840 games/prop = 28,400 integer `[1, 99]` predictions**, `artifacts/milestone5_backtest.json`).
- **Full 2025-26 Weekly Chronological Season Simulation** (`25` weekly refit windows, **N = 1,230 games = 12,300 predictions**, `2025-10-21..2026-04-12`) + **2026-27 YTD Weekly Slice** (`9` weekly windows, **N = 380 games = 3,800 predictions**, `2026-10-20..2026-12-14`, `artifacts/season_2026_simulation.json`).  
**Status**: All Phase 1 and Phase 2 deliverables — baseline audit, past predictions audit, 2025-26 simulation, 5 live-inference bug fixes, team features, player features, M5 architecture/calibration, and integrated **M5 (`bf6a3ff`)** — have passed independent skeptical verification (`#7`, `#12`, `#17`, `#22`, `#24`, `#27`, `#33`).

---

## Executive Summary & Verified Progression

| Stage / Model | Commit | Verification | Eval Slice (`N` games/prop) | Mean Brier (int) | Mean ECE (10-bin) | Delta vs M4-base | 95% Paired Bootstrap CI | Folds Won |
|---|---|---|---|---:|---:|---:|---|---:|
| M1 Climatology | `67de1c9` | Verified | 17-fold thru Dec 10 (2,815) | `0.243634` | `0.016541` | — | — | — |
| M1 Calibrated Logistic | `67de1c9` | Verified | 17-fold thru Dec 10 (2,815) | `0.233842` | `0.019757` | — | — | — |
| M1 Calibrated LGBM | `67de1c9` | Verified | 17-fold thru Dec 10 (2,815) | `0.231935` | `0.018084` | — | — | — |
| `recent_400_clim` | `bf6a3ff` | Verified (#33) | 17-fold thru Dec 14 (2,840) | `0.243517` | `0.010709` | `-1.7738 pts` | — | — |
| M2 (`m2_prop_ensemble`) | `bf6a3ff` | Verified (#33) | 17-fold thru Dec 14 (2,840) | `0.228953` | `0.016160` | `-0.3174 pts` | — | — |
| M3 (`m3_prop_model`) | `bf6a3ff` | Verified (#33) | 17-fold thru Dec 14 (2,840) | `0.226694` | `0.015893` | `-0.0915 pts` | — | — |
| **M4 Baseline (`m4_prop_model`)** | `4f740cb` | **Verified (#7, #33)** | **17-fold thru Dec 14 (2,840)** | **`0.225779`** | **`0.014235`** | **`0.0000 pts`** | — | — |
| M4 + Team/Flow Features (`feat-team`) | `c5ea974` | **Verified (#22)** | 17-fold thru Dec 14 (2,840) | `0.225211` | `0.013756` | `+0.0568 pts` | `[+0.0379, +0.0756]` | **17/17** |
| M4 + Player/Lineup Features (`feat-player`) | `6b26adb` | **Verified (#27)** | 17-fold thru Dec 14 (2,840) | `0.224991` | `0.012943` | `+0.0788 pts` | `[+0.0518, +0.1061]` | **17/17** |
| M5 Arch & Cal Only (`model-cal`) | `967fb90` | **Verified (#24)*** | 17-fold thru Dec 14 (2,840) | `0.225294` | `0.014570` | `+0.0485 pts` | `[+0.0300, +0.0673]` | **15/17** |
| **M5 Final Combined (`m5_prop_model`)** | **`bf6a3ff`** | **Verified (#33)*** | **17-fold thru Dec 14 (2,840)** | **`0.224299`** | **`0.013084`** | **`+0.1480 pts`** | **`[+0.1108, +0.1853]`** | **17/17** |

- **Headline Lift (`M5` vs `M4`)**: **`+0.1480 pts`** (`t = +7.81`, `p = 0.00000`) on 17-fold CV (`+1.9218 pts` vs `recent_400_clim`, `+1.9283 pts` vs `climatology`), improving **17/17 folds** (`worst fold = +0.0501 pts`), **10/10 props**, and **3/3 seasons** (`2025: +0.1322`, `2026: +0.1646`, `2027 YTD: +0.1453`), while cutting pooled 17-fold ECE from `0.014235 -> 0.013084`.
- **Headline Weekly Season Simulation (`artifacts/season_2026_simulation.json`)**: On the full 2025-26 season (`N = 1,230`, 25 weekly windows), M5 improves over M4 from `0.226592 -> 0.225046` (**`+0.1546 pts [+0.0966, +0.2128]`**, **7/7 months improved**); on 2026-27 YTD (`N = 380`, 9 weekly windows), M5 improves `0.231962 -> 0.230622` (**`+0.1340 pts [+0.0302, +0.2380]`**, **3/3 months improved**).
- *\*Transparency Disclosures*: See Section 8.3 (`#21` 17-fold hyperparameter selection-optimism caveat) and Section 3.5 (`#33` single-season vs. pooled 10-bin ECE nuance).

---

## 1. Baseline Codebase Audit & Anti-Leakage Verification (`4f740cb`)

Independent skeptical audit (`#7`, branch `feat/m4-totals-refs-dnp` at `4f740cb`):

1. **Test, Lint, and Data-Drift Reconciliation**:
   - Baseline suite: `62 passed`, `ruff check`: 0 errors.
   - **Data drift reconciliation across snapshots**:
     - Frozen `milestone4_backtest.json` (`2026-12-13`): `6,505` games (`N = 2,815` eval games through `2026-12-10`), M4 = `0.225853`, ECE = `0.014878`.
     - Phase 1 audit snapshot (`2026-12-15`): `6,519` games (`N = 2,829` through `2026-12-13`), M4 = `0.225797`, ECE = `0.014523`. Slicing Phase 1 OOS predictions to `game_date <= 2026-12-10` (`N = 2,815`) matches `milestone4_backtest.json` (`0.225851` vs `0.225853`).
     - Phase 2 final snapshot (`2026-12-16`): `6,530` games (`N = 2,840` through `2026-12-14`, +11 newly completed Dec 14 games unseen during Phase 1), M2 = `0.228953`, M3 = `0.226694`, M4 = `0.225779` (ECE `0.014235`).
2. **Causality / Leakage Audit (Clean)**:
   - `features.py`, `features_player.py`, `espn_context.py`, `calibration.py`, `models/m3_models.py`, `models/m4_models.py`, and `eval.py` are strictly chronological (`shift(1)`, post-game state updates only, strict date-separated `max(train) < min(cal) <= max(cal) < min(test)` folds).
   - PBP `home_team_spread` is 100% constant within each game across 2022–2027 (verified sign convention: `+` = home team favored, corr `+0.421` across all 6 seasons / `+0.449` on 2025–2027 eval seasons with `home_win`).
   - ESPN `over_under` cache has 100% coverage (`corr = +0.450` vs realized game totals), excluding `live` and `betfair` feeds.
   - **Minor baseline impurities logged**: `features.py:_compute_causal_referee_features` updates global league priors per game rather than batched by `game_date` (tiny intra-day effect; individual ref counts unaffected since refs work `<= 1` game/day); `features_player.py:_dnp_rotation` uses fixed heuristic return probabilities; legacy `m2_prop_ensemble` double-dips `cal_idx` for blend weights (eliminated in M3/M4/M5).
3. **Contract & Submission Compliance**:
   - `contracts.py`, `submission.py`, and `sportspredict.py` enforce strict `StrictInt` in `[1, 99]`, environment-only credentials, exponential backoff with jitter, per-market fault isolation, 50-item batching, and idempotent dry-run reconciliation.
4. **Live-Inference & Pipeline Bugs Surfaced**:
   - Five concrete bugs were identified in `inference.py`, `espn_live.py`, and `cli.py` — all 5 were fixed and verified in `405ab53` (Section 5) and integrated into `bf6a3ff`.

---

## 2. Past Predictions vs. Actual Outcomes

Proof artifact: `artifacts/past_predictions_audit.json` (generated by `scripts/audit_predictions.py`, independently reproduced 100% bit-for-bit in `#12`).

### 2.1 Historical Competition API Availability Note
- `SportsPredictClient` (`src/nba_forecast/sportspredict.py`) exposes read-only `GET /predictions` (`list_predictions`) and `GET /results` (`list_results`) endpoints for fetching historical live bot submissions and settled Brier scores.
- Because the audit environment blocks outbound network access and strictly avoids reading `.env` credentials, those live endpoints were not invoked. All evaluations below use verified local artifacts, newly completed games, and strict walk-forward OOS predictions.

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

Proof artifact: `artifacts/season_2026_simulation.json` (generated by `scripts/simulate_season.py`, independently reproduced `EXACT JSON MATCH: True` in `#33`).

- **Protocol**: Expanding-window **weekly** refit cadence (`25` weekly windows across `2025-10-21..2026-04-12` for `season == 2026`, covering all `1,230` STD games = `12,300` predictions; `9` weekly windows across `2026-10-20..2026-12-14` for `season == 2027`, covering `380` games = `3,800` predictions).
- **Hard Causality Assertions**: Every window asserts `max(train_date) < min(cal_date) <= max(cal_date) < min(eval_date)`, disjoint index sets, 100% season coverage with zero dropped/duplicated games, and integer `[1, 99]` outputs (`0` errors).
- **Cadence Finding**: Weekly expanding retraining outperforms monthly retraining (`M4`: `0.226592` vs `0.226786` on 2025-26 = `+0.0194 pts`).

### 3.1 2025-26 Full-Season Overall Results (`N = 1,230` Games, 25 Weekly Windows)

| Model | Mean Brier | Mean ECE* | Skill vs. Clim (pts) | Skill vs. Rec400 (pts) | Total Pts vs. Rec400 |
|---|---:|---:|---:|---:|---:|
| `climatology` | `0.244440` | `0.026674` | `0.0000` | `-0.0789` | `-970.47` |
| `recent_400_clim` | `0.243651` | `0.014979` | `+0.0789` | `0.0000` | `0.00` |
| `m2_prop_ensemble` | `0.229557` | `0.024164` | `+1.4882` | `+1.4094` | `+17,335.01` |
| `m3_prop_model` | `0.227824` | `0.024105` | `+1.6616` | `+1.5827` | `+19,467.33` |
| `m4_prop_model` | `0.226592` | `0.023897` | `+1.7847` | `+1.7059` | `+20,982.08` |
| **`m5_prop_model` (`bf6a3ff`)** | **`0.225046`** | **`0.028898`** | **`+1.9394`** | **`+1.8605`** | **`+22,883.66`** |

### 3.2 Paired Per-Game Bootstrap 95% CIs (10,000 Game-Level Resamples)

| Comparison | 2025-26 Full Season (`N = 1,230`) | `p(diff <= 0)` | 2026-27 YTD (`N = 380`) | `p(diff <= 0)` |
|---|---|---:|---|---:|
| **M3 vs M2** | **`+0.1734 pts` `[+0.1038, +0.2428]`** | `0.0000` | **`+0.1236 pts` `[+0.0091, +0.2420]`** | `0.0165` |
| **M4 vs M2** | **`+0.2965 pts` `[+0.2101, +0.3842]`** | `0.0000` | **`+0.1828 pts` `[+0.0381, +0.3251]`** | `0.0068` |
| **M4 vs M3** | **`+0.1231 pts` `[+0.0707, +0.1762]`** | `0.0000` | `+0.0592 pts` `[-0.0149, +0.1353]` | `0.0610` |
| **M5 vs M4** | **`+0.1546 pts` `[+0.0966, +0.2128]`** | **`0.0000`** | **`+0.1340 pts` `[+0.0302, +0.2380]`** | **`0.0061`** |
| **M5 vs M3** | **`+0.2778 pts` `[+0.1962, +0.3587]`** | `0.0000` | **`+0.1931 pts` `[+0.0584, +0.3274]`** | `0.0021` |
| **M5 vs M2** | **`+0.4511 pts` `[+0.3432, +0.5574]`** | `0.0000` | **`+0.3168 pts` `[+0.1248, +0.5063]`** | `0.0005` |
| **M5 vs Rec400** | **`+1.8605 pts` `[+1.6327, +2.0832]`** | `0.0000` | **`+1.5191 pts` `[+1.1366, +1.8996]`** | `0.0000` |

### 3.3 Monthly Progression (M5 Beats M4 in 7/7 Months of 2025-26 and 3/3 Months of 2026-27 YTD)

| Month | Games | Rec400 | M2 | M3 | M4 | **M5** | M5 Cum. Brier | M5 vs M4 (pts) | M5 vs Rec400 (pts) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2025-10` | 80 | `0.24457` | `0.24013` | `0.23631` | `0.23520` | **`0.23334`** | `0.23334` | **`+0.186`** | `+1.122` |
| `2025-11` | 219 | `0.24331` | `0.22695` | `0.22560` | `0.22381` | **`0.22245`** | `0.22536` | **`+0.137`** | `+2.086` |
| `2025-12` | 197 | `0.24307` | `0.23241` | `0.23153` | `0.23007` | **`0.22806`** | `0.22643` | **`+0.200`** | `+1.501` |
| `2026-01` | 233 | `0.24462` | `0.23347` | `0.23139` | `0.23076` | **`0.22927`** | `0.22734` | **`+0.149`** | `+1.535` |
| `2026-02` | 166 | `0.24916` | `0.23180` | `0.22939` | `0.22762` | **`0.22639`** | `0.22716` | **`+0.123`** | `+2.277` |
| `2026-03` | 239 | `0.24223` | `0.22443` | `0.22240` | `0.22184` | **`0.22067`** | `0.22580` | **`+0.117`** | `+2.156` |
| `2026-04` | 96 | `0.23651` | `0.22022` | `0.22037` | `0.21857` | **`0.21618`** | `0.22505` | **`+0.239`** | `+2.033` |
| *`2026-10` (27 YTD)* | 88 | `0.24606` | `0.23693` | `0.23569` | `0.23555` | **`0.23426`** | `0.23426` | **`+0.128`** | `+1.180` |
| *`2026-11` (27 YTD)* | 215 | `0.24479` | `0.23163` | `0.23064` | `0.22989` | **`0.22848`** | `0.23016` | **`+0.141`** | `+1.631` |
| *`2026-12` (27 YTD)* | 77 | `0.24839` | `0.23623` | `0.23433` | `0.23366` | **`0.23244`** | `0.23062` | **`+0.122`** | `+1.596` |

### 3.4 2025-26 Per-Prop M5 vs. M4 Breakdown (`N = 1,230`, Weekly Cadence — 10/10 Props Improved, 5/10 Individually 95%-Sig)

| Prop | M4 Brier | **M5 Brier** | M5 ECE* | M5 vs M4 (pts) | 95% CI (M5 vs M4) | Sig? |
|---|---:|---:|---:|---:|---|---:|
| `home_bench_outscores_away` | `0.23674` | **`0.23299`** | `0.0470` | **`+0.375`** | `[+0.059, +0.684]` | **Yes** |
| `home_more_personal_fouls` | `0.22521` | **`0.22229`** | `0.0142` | **`+0.292`** | `[+0.090, +0.489]` | **Yes** |
| `any_player_5_plus_3pm` | `0.23052` | **`0.22799`** | `0.0242` | **`+0.253`** | `[+0.010, +0.493]` | **Yes** |
| `home_more_turnovers` | `0.22390` | **`0.22207`** | `0.0340` | **`+0.183`** | `[+0.003, +0.357]` | **Yes** |
| `any_player_30_plus_pts` | `0.23205` | **`0.23098`** | `0.0291` | `+0.107` | `[-0.090, +0.308]` | No |
| `both_lead_q4` | `0.20840` | **`0.20738`** | `0.0117` | **`+0.102`** | `[+0.018, +0.188]` | **Yes** |
| `losing_team_player_25_plus_pts` | `0.23583` | **`0.23492`** | `0.0290` | `+0.091` | `[-0.067, +0.252]` | No |
| `two_plus_double_doubles` | `0.23384` | **`0.23296`** | `0.0454` | `+0.088` | `[-0.037, +0.217]` | No |
| `both_score_25_q1` | `0.24476` | **`0.24445`** | `0.0252` | `+0.031` | `[-0.063, +0.126]` | No |
| `home_win` | `0.19467` | **`0.19443`** | `0.0292` | `+0.025` | `[-0.036, +0.085]` | No |

### 3.5 Transparency Note on Single-Season vs. Pooled 10-Bin ECE (`#33`)
- On the full pooled 17-fold benchmark (`N = 2,840`), M5 **improves** Mean 10-bin ECE from `0.014235 -> 0.013084`.
- On smaller single-season weekly slices, equal-width 10-bin ECE ticks slightly higher for M5 than M4 (`2025-26` `N=1,230`: `0.0239 -> 0.0289`; `2026-27 YTD` `N=380`: `0.0370 -> 0.0425`). Because equal-width ECE has positive finite-sample upward bias `O(1/sqrt(n_bin))`, sharper predictions spread probability mass across more sparsely populated outer bins on smaller single-season samples, even while true calibration improves on pooled data and M5 beats M4 on Brier in **10/10 calendar months** (`7/7` in 2025-26 + `3/3` in 2026-27 YTD).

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

**How This Anatomy Directly Drove M5 Gains**:
1. **Underconfident margin/Q4 props (`slope 1.11–1.26`)**: Dropping noisy 35% binary LR + switching to nested-OOF Student-t(`df=10`) CDF (`turnovers`/`fouls`) and loosening `both_lead_q4` regularization (`LR(10)` + spline + Brownian-bridge probability) directly unlocked `+0.215`, `+0.236`, and `+0.054 pts`.
2. **Overconfident player/Q1 props (`slope 0.90–0.95`)**: Brier-optimal regularized `beta`/`brier_platt` calibration + exact Bivariate Normal Q1 CDF (`rho ~ +0.316`) cut `both_score_25_q1` ECE from `0.01456 -> 0.00538` and lifted all 4 player props (`+0.085` to `+0.184 pts`).
3. **High-ECE `home_bench_outscores_away` (`ECE = 0.0254`) & `home_win` (`ECE = 0.0203`)**: Starting-5 + 6th-man promotion + heteroscedastic blowout variance (`Var ~ |spread|`) yielded the single largest prop gain (`+0.3364 pts`), while the 2-parameter cubic spread `(spread, (spread/10)^3)` cut `home_win` ECE from `0.01991 -> 0.01373`.
4. **Worst Individual Misses**: Driven overwhelmingly by massive regular-season upsets (`SA@GS` `+17.5` spread, pred `91% -> 0`, Brier `0.8281`; `WSH@DET` `+17.0`, `90% -> 0`, `0.8100`; `CHI@MIN` `+16.5`, `90% -> 0`, `0.8100`).

### 4.2 Performance Across Operational Regimes (`N = 2,829`, M4 Baseline)

| Regime Slice | N Games | M4 Brier | Rec400 Brier | Skill vs Rec400 | Mean ECE | Key Observation |
|---|---:|---:|---:|---:|---:|---|
| Season 2025 / 2026 / 2027 YTD | 1230/1230/369 | `0.2228`/`0.2268`/`0.2324` | `0.2423`/`0.2438`/`0.2467` | `+1.951`/`+1.706`/`+1.427` | `0.024`/`0.025`/`0.038` | `30+pts` (`+0.066`) & `losing_25+` (`+0.134`) softened in early 2027 |
| **Very Early (`min_gp <= 5`)** | 284 | `0.229504` | `0.243003` | **`+1.350 pts`** | **`0.04560`** | `q1` collapses (`+0.110` vs `+0.999` late); `30+pts` (`+0.338` vs `+1.750` late) |
| Early (`6..15`) / Mid (`16..55`) / Late (`>55`) | 458/1326/761 | `0.2268`/`0.2277`/`0.2206` | `0.2446`/`0.2443`/`0.2418` | `+1.787`/`+1.663`/`+2.126` | `0.040`/`0.025`/`0.032` | Late-season skill peaks (`home_win +8.038`, `tov +3.281`) |
| Close (`<=4.5`) / Med (`4.5..9.5`) / Blowout (`>9.5`) | 1086/1051/692 | `0.2329`/`0.2273`/`0.2124` | `0.2458`/`0.2430`/`0.2408` | `+1.294`/`+1.573`/`+2.841` | `0.025`/`0.020`/`0.034` | Blowout spreads drive highest skill |
| Home Fav (`>0`) / Away Fav (`<0`) | 1658 / 1167 | `0.2244` / `0.2277` | `0.2410` / `0.2470` | `+1.663` / `+1.939` | `0.019` / `0.023` | Symmetric across favorite side |
| Officials Known / Missing | 2,822 / 7 | `0.22568` / `0.27133` | `0.24353` / `0.25635` | `+1.784` / `-1.499` | `0.015` / `0.336` | Tiny N=7 historical missing sample (see §9 stress test) |
| Neither / Home / Away / Both B2B | 1987/330/351/161 | `0.2257`–`0.2298` | `0.2422`–`0.2481` | `+1.671`–`+1.831` | `0.018`–`0.064` | Stable across rest states |

---

## 5. Live-Inference & Pipeline Bug Fixes (`405ab53`, Verified `#17`, Shipped in `bf6a3ff`)

All 5 live-inference and training-pipeline bugs discovered during the baseline audit (`#7`) were fixed in `405ab53`, verified (`#17`), and merged into `bf6a3ff`:

1. **Bug 1 — ESPN Rematch Collision & Home/Away Orientation (`src/nba_forecast/inference.py`)**: Enforced strict `(home_id == home_id) & (away_id == away_id)` orientation, closest `date_diff` + closest `game_date_time` tie-breaking, `exclude_game_ids`, and a `used_game_ids` collision guard assigning unique negative synthetic IDs so `match_id_by_game_id` is never overwritten.
2. **Bug 2 — Multi-Day Upcoming Dummy-Zero Stub Contamination (`src/nba_forecast/inference.py`)**: Added `_partition_team_disjoint_batches` so each batch contains each team at most once and runs strictly against completed `historical_games_df` alone, preserving input order. Regression test proves bit-for-bit equality between batched Day-2 and solo Day-2 inference.
3. **Bug 3 — UTC vs. US Eastern NBA `game_date` Mismatch (`src/nba_forecast/inference.py`)**: Added `_to_nba_game_date` using `ZoneInfo("America/New_York")` for both ESPN schedule matching and upcoming stub `game_date`, eliminating the `+1d` UTC date offset affecting 77.2% (`5,033 / 6,519`) of evening games.
4. **Bug 4 — Excluded Odds Provider Fallback (`src/nba_forecast/data/espn_live.py`)**: Removed fallback to `pickcenter[0]` when all entries are excluded (`live`/`betfair`), leaving `odds = None`.
5. **Bug 5 — Raw Row Calibration Split (`src/nba_forecast/cli.py`)**: Added `split_train_cal_by_date` enforcing `train_dates.max() < cal_dates.min()` matching `eval.py`.

---

## 6. Team, Game-Flow, Rotation & Opponent-Adjusted Feature Ablations (`c5ea974`, Verified `#22`)

Branch `swarm-feat-team-84897dbc` (`src/nba_forecast/features.py`, `tests/test_features.py`; 68 new causal features emitted, 49 wired; `0.00e+00` max diff across all 426 baseline columns; zero leaks on real-data future+self mutation test including same-day `2026-12-01` mutations).

### 6.1 Verified 17-Fold Per-Prop Results (`N = 2,829`, 10k Paired Bootstrap)
- **Overall**: M4 **`0.225797 -> 0.225226`** (**`+0.0571 pts`**, 95% CI **`[+0.0386, +0.0759]`**, `t = +5.98`, `p = 0.00000`), Mean ECE **`0.014523 -> 0.013887`**, **17/17 folds improved** (`worst = +0.0213`), **3/3 seasons improved** (`2025: +0.0473`, `2026: +0.0725`, `2027: +0.0384`). On refreshed `N = 2,840`: `0.225779 -> 0.225211` (`+0.0568 pts [+0.0379, +0.0756]`).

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
| `home_win` | `0.198427` | `0.198427` | `+0.0000` | `[+0.0000, +0.0000]` | `0.02025->0.02025` | 0/17 | Unchanged (cubic spread added in M5, §6.3 & §10) |

### 6.2 Rejected Team Feature Ideas (Exact Deltas vs. Base M4)
- `home_win`: `+elo_mkt_diff` (`-0.0162`), `+adj_net_rtg_diff` (`-0.0088`), `+rest_b2b` (`-0.0277`), `+schedule_fatigue` (`-0.0187`), `+spread_nonlinear` (`+0.0003` noise).
- `both_lead_q4`: `+market_total` (`-0.0112`), `+sum_fg3a_rate_ewm25` (`-0.0168`), `+q4_ewm60_history` (`-0.0098`), `+pbp_q4_lc_swing_cb` (`-0.0080`), `+schedule_fatigue` (`-0.0028`).
- `both_score_25_q1`: `+mkt_q1_share_all` (`-0.0147`), `+mkt_starter_pts` (`-0.0063`), `+q1_het_prob` (`-0.0190`), `+pbp_q1_all` (`-0.0425`), `+ref_total_fouls` (`-0.0078`).
- `home_more_personal_fouls`: residual referee EB variants (`-0.0073` to `-0.0227`), `+ref_fta_eb` (`-0.0097`), `+intent_foul_spread` (`-0.0005`), `+ewm60_foul_style` (`-0.0118`), `+two_pa_oreb_fb` (`-0.0051`), `+schedule_fatigue` (`-0.0130`), `+adj_fouls_exp_diff` (unstable: `2025 -0.008, 2026 +0.162, 2027 -0.033`).
- `home_more_turnovers`: `+adj_tov_ratings` (`-0.0076`), `+split_tov_ewm` (`-0.0243`), `+schedule_fatigue` (`-0.0380`), `+market_total_pace` (`-0.0138`), `+ast_to_tov` (`-0.0124`).
- `home_bench_outscores_away`: `+schedule_fatigue` (`-0.0390`), `+dnp_star_diff` (`-0.0137`).
- Player props: `30+pts +q4_closeness_max_pts` (`-0.0355`), `5+3pm +opp_fg3a_rate_ewm25` (`-0.0318`), `2+DD +adj_pace_efg` (`+0.0016`, ECE hurt to `0.0260`).

### 6.3 Early-Season Prior Carryover & `home_win` Cubic Follow-Up (`#28`)
- **Season-Boundary Team EB Shrinkage (`seb_*`, `N = 2,829`, `GP<=5` `n=258`, `GP<=15` `n=710`, `GP>15` `n=2,119`)**: **REJECTED**. While `seb_*` lifted `both_score_25_q1` in `GP<=15` (`+0.092` to `+0.167 pts`) and `GP<=5` (`+0.077` to `+0.130 pts`), global models traded off `GP>15` accuracy (`-0.060` to `-0.109 pts`) and worsened ECE (`0.00843 -> 0.0118–0.0145`), leaving overall delta neutral/negative (`-0.0450` to `+0.0113 pts`). On other props, team-level `seb_*` was negative/noisy (`30+pts -0.0346`, `fouls -0.0275`, `5+3pm -0.0165`, `losing_25+ -0.0088`), confirming `GP<=5` drag is caused by offseason roster turnover rather than team-EWMA carryover.
- **Cubic Spread Discovery (Adopted in M5 `bf6a3ff`)**: A single cubic term `(market_home_spread / 10.0) ** 3` in `home_win` `LR(alpha=1.0)` yielded `+0.0282 pts` (`14/17` folds, 3/3 seasons, ECE `0.02025 -> 0.01362`) — simpler and stronger than the multi-knot spline (`+0.0166 pts`).

---

## 7. Player, Lineup, Starter-Promotion & Matchup Feature Ablations (`6b26adb`, Verified `#27`)

Branch `swarm-feat-player-08a8b7cd` (`src/nba_forecast/features_player.py`, `tests/test_features_player.py`; 42 `v2_*` features emitted with 0 NaNs/infs, 29 wired; `0.00e+00` max diff across all 426 baseline columns; zero leaks on real-data future+self mutation test including same-day `2026-12-01` mutations).

### 7.1 Verified 17-Fold Per-Prop Results (`N = 2,840`, 10k Paired Bootstrap, `#27`)
- **Overall**: M4 **`0.225779 -> 0.224991`** (**`+0.0788 pts`**, 95% CI **`[+0.0518, +0.1061]`**, `t = +5.72`, `p = 0.00000`), Mean ECE **`0.014235 -> 0.012943`** (`-0.001292`), **17/17 folds improved** (`worst = +0.0260`, `best = +0.1859`), **3/3 seasons improved** (`2025: +0.0757`, `2026: +0.0754`, `2027 (n=380): +0.0995`), **7/7 targeted props improved** (**5/7 individually 95%-significant**).

| Prop | Verifier Delta (`N=2,840`, pts) | 95% CI (pts) | ECE (Base->New, `N=2,829`) | Folds | Wired Feature Additions |
|---|---:|---|---:|---:|---|
| `home_bench_outscores_away` | **`+0.2245`** | `[+0.0433, +0.4059]` | `0.02539->0.01218` | 14/17 | +7: Starting-5 + 6th-man promotion, bench-only PPG/min, bench depth, opp bench allowed, implied bench mins |
| `home_more_turnovers` | **`+0.1540`** | `[+0.0469, +0.2571]` | `0.01890->0.01452` | 12/17 | +5: minutes-normalized active-lineup steals/turnovers + fast-EWMA steals |
| `home_more_personal_fouls` | **`+0.1469`** | `[+0.0437, +0.2489]` | `0.01771->0.01513` | 12/17 | +4: minutes-normalized active-lineup foul-drawing (FTA, 2PA paint/rim, FTA rate, OREB) |
| `losing_team_player_25_plus_pts` | **`+0.0901`** | `[+0.0189, +0.1619]` | `0.00653->0.00913` | 13/17 | +2: expected loser 25+ rate + opp-allowed-in-wins combo; inverse-Mills conditional-on-loss EB logit |
| `any_player_30_plus_pts` | `+0.0736` | `[-0.0031, +0.1511]` | `0.01577->0.01132` | 10/17 | +4: star pts share concentration, opp #1-scorer allowance, available 20+ PPG depth, season-reset roster |
| `two_plus_double_doubles` | **`+0.0623`** | `[+0.0046, +0.1217]` | `0.01470->0.02207` | 12/17 | +3: top-3 players' Parametric-Prior EB DD probs (`v2_top1/2/3_p_dd`) + season-reset roster |
| `any_player_5_plus_3pm` | `+0.0364` | `[-0.0190, +0.0910]` | `0.00653->0.00785` | 12/17 | +4: opp 3PM & 5+3PM allowed, Negative Binomial (`Fano~1.25`) EB logit, `v2_top1_3pa_max` |

### 7.2 Rejected Player Ideas (`#23`)
- Foul-committing player projection (`add_proj_pf`: `-0.0016 pts`) lost decisively to foul-drawing lineup features (`+0.1469 pts`).
- Replacing existing `cont_*`/`dnp_*` features with standalone `v2` EB probabilities regressed `2+DD` (`-0.0359`), `30+pts` (`-0.0127`), `5+3pm` (`-0.0109`), and `losing_25+` (`-0.0074`).
- `home_bench_outscores_away`: `add_missing_starters` (`-0.0293`); `5+3pm`: `only_top1_3pa+sd` (`-0.0293`), `add_top4_depth` (`-0.0134`); `30+pts`: `add_eb_full_dist` (`-0.0311`).

---

## 8. Model Architecture & Calibration Ablations (`967fb90`, Verified `#24`)

Branch `swarm-model-cal-d4afd5a1` (`src/nba_forecast/calibration.py`, `src/nba_forecast/models/m5_models.py`, `tests/test_m5_models.py`; M2/M3/M4 preserved bit-for-bit).

### 8.1 Verified 17-Fold Architecture-Only Results on Baseline Features (`N = 2,829`, `#24`)
- **M5 (`brier_platt`)**: **`0.225797 -> 0.225315`** (**`+0.0482 pts`**, 95% CI **`[+0.0293, +0.0669]`**, `t = +5.02`, **15/17 folds**, **10/10 props**, **3/3 seasons**, ECE `0.014755`).
- **M5 (`beta`)**: **`0.225302`** (**`+0.0495 pts`**, 95% CI **`[+0.0298, +0.0690]`**, `t = +4.97`, **15/17 folds**, ECE `0.014692`).
- **Core Architectural Upgrades**:
  1. **Brier-Optimal Regularized Calibration (`calibration.py`)**: L-BFGS-B Brier-minimizing `brier_platt` (shrunk toward `(1,0)`) and `beta` (shrunk toward `(1,1,0)` — selected as M5 final default in `bf6a3ff` because it beat `brier_platt` on all 3 seasons and lowered ECE `0.01344 -> 0.01297`).
  2. **4 Player-Counting Props**: `75% LR(alpha=20) + 25% LGBM` fit on `x_train` + single post-blend `beta` calibrator + legacy `pb_*` de-collinearization.
  3. **Turnovers & Fouls**: Pure continuous `Ridge(500/200)` margin + 3-block nested chronological OOF residual scale + `Student-t(df=10)` CDF.
  4. **Bench**: `75% Ridge(300) + 25% shallow LGBMRegressor` margin + nested OOF heteroscedastic variance `Var(resid) ~ market_abs_spread`.
  5. **Q1 (`both_score_25_q1`)**: Exact Bivariate Normal CDF (`Phi_2((mu_h - 24.5)/s_h, (mu_a - 24.5)/s_a; rho)` with causal `rho ~ +0.316`) + `brier_platt` + 25% calibrated `LR(alpha=100)`.
  6. **Q4 & Home Win**: `both_lead_q4` `75/25 LR(alpha=10) + quadratic Spline(|spread|)` (updated from 50/50 in `bf6a3ff` to preserve `feat-team`'s Brownian-bridge feature); `home_win` 2-parameter cubic spread `(spread, (spread/10)^3)` `LR(alpha=1.0)`.

### 8.2 Rejected Model & Calibration Ideas (`#19`, Exact 17-Fold Deltas vs. M4 `0.225797`)
- **Global Recency Sample Weighting** (hurt across all half-lives): `1000g` (`-0.0449`), `1500g` (`-0.0228`), `2500g` (`-0.0080`), `4000g` (`-0.0002`), `365d` (`-0.0366`), `730d` (`-0.0076`), `1095d` (`-0.0009`).
- **Rejected Calibrators**: `isotonic` (`-0.1907`, ECE `0.0282`), `logit_shrink` (`-0.1835`), intercept-free `temperature` (`-0.1610`), `identity` (`-0.2223`), sklearn Platt `a5/a10` (`-0.0536/-0.1512`); post-hoc calibration on 3 margin props (`-0.0179` to `-0.1179`).
- **Tighter Clipping**: `[0.03, 0.97]`/`[0.05, 0.95]` neutral (`-0.0000`), `[0.08, 0.92]` (`-0.0002`); retained `[0.01, 0.99]` with Brier-optimal nearest-integer rounding.
- **Rejected Learners**: `refit_full` before player cal (`+0.0218` vs `+0.0441` — double-counts seasonal intercept shift), `lgbm_only` (`-0.0670`), `lgbm_reg_only` (`-0.1271`), `hgb_only` (`-0.1166`), 4-model ensemble (`-0.0541`), SLSQP+clim (`-0.0829`); `tov/fouls` Huber (`-0.0933/-0.0658`), `LGBMRegressor` (`-0.0589/-0.0278`), `HGBRegressor` (`-0.0644/-0.0465`).

### 8.3 Anti-Leakage Proof & Honest Selection-Optimism Disclosure (`#21`, `#24`, `#33`)
- **Strict per-fold causality verified (`#24`, `#33`)**: Every scaler, spline basis, base learner, nested `_chronological_oof_blocks` residual scale/heteroscedastic OLS, bivariate Q1 covariance, and calibrator is fit strictly inside `(train_idx, cal_idx) < test_idx`, proven by `test_m5_zero_future_leakage_on_test_mutation`.
- **Selection-Optimism Caveat (`#21`)**: Hyperparameters and feature subsets across Phase 1 (`~100` model-cal configs plus team/player ablations) were compared on the shared 17-fold OOS Brier benchmark rather than strictly nested inner CV. True forward out-of-sample lift may therefore be slightly smaller than the `+0.1480 pts` CV delta. Strong evidence that the bulk of the gain is genuine rather than overfit: **17/17 folds improved** (`worst fold = +0.0501 pts`), **10/10 props improved**, **all 3 seasons independently pass 2.75–5.50 sigma** (`2025: +0.1322 t=+4.87`, `2026: +0.1646 t=+5.45`, `2027: +0.1453 t=+2.75`), gains held on the 11 unseen `2026-12-14` games, and the upgrades reflect structural basketball priors.

---

## 9. Quantitative Skipping Policy & Missing-Feed Stress Evidence

Proof artifact: `artifacts/past_predictions_audit.json` (`missing_feed_stress_tests`, `by_team_games_played`, `by_edge_vs_rec400_all_props`).

> **Disclosure (`#21`)**: Outage & skip numbers below are measured on **M4** against **`recent_400_clim`** (`N = 2,829` games = `28,290` predictions), not on M5 or live SportsPredict crowd Brier (unavailable offline).

| Live Feed Outage Scenario | Overall Mean Delta | Affected Props & Degradation (pts) | Remaining Skill vs Rec400 | Action |
|---|---:|---|---:|---|
| **Missing `market_home_spread`** (Elo fallback) | **`-0.1958 pts`** | `home_win -1.2301`, `both_lead_q4 -0.2792`, `fouls -0.1796`, `tov -0.1622`, `losing_25+ -0.1062` | `both_lead_q4`: `+0.103 pts` | **SKIP `home_win` & `both_lead_q4`** |
| **Missing `market_total`** (`available = 0`) | **`-0.2092 pts`** | `30+pts -0.7734`, `q1 -0.6890`, `losing_25+ -0.3713`, `2+DD -0.1873`, `5+3pm -0.0715` | `both_score_25_q1`: `+0.056 pts` | **SKIP `both_score_25_q1`** (opt. `30+pts`) |
| **Missing Officials (`ref_crew_known = 0`)** | `-0.0125 pts` | `home_more_personal_fouls -0.1247` only | `fouls`: `+1.811 pts` | **DO NOT skip** |

- **Early Season**: `min_gp <= 5` retains `+1.350 pts` overall (`0/10` negative on M4; `both_score_25_q1` dips to `-0.04 pts` on `c5ea974` per `#28`); at `GP <= 2` (`n = 144`, 5.1%), `both_score_25_q1` (`-0.93`), `bench` (`-0.08`), and `30+pts` (`-0.05`) turn negative vs `rec400`.
- **Low-Edge Bucket (`|p_m4 - p_rec400| < 0.02`)**: 13.3% of predictions (`n = 3,765`) contribute only `0.2%` of total skill points (`+0.028 pts` vs `rec400`) vs. `+7.806 pts` for `|p - p_rec400| >= 0.20` (12.3%). Gate any edge-skip threshold on empirical live crowd Brier once logged.

---

## 10. Phase 2 Combined M5 Integration (`bf6a3ff`, Verified `#33`)

Integrated commit `bf6a3ff` (`swarm-model-cal-d4afd5a1`) stacks all verified Phase 1 components while keeping `src/nba_forecast/models/m4_models.py` bit-for-bit identical to `4f740cb` (`git diff 4f740cb -- src/nba_forecast/models/m4_models.py` is empty). Rebuilt `6,530 × 536` causal feature matrix passed real-data future+self mutation test (`>= 2026-12-01`) with **0 leaks** across all 110 new combined features (both strictly prior `n = 6,453` and same-day `2026-12-01`), `0.00e+00` diff on all 426 baseline columns, `85 passed` pytest, and `ruff` clean (`#33`).

### 10.1 Full Additive 17-Fold Ablation (`N = 2,840`, 10k Paired Bootstrap)

| Configuration | Mean Brier | Mean ECE | vs M4-base (pts) | 95% CI (pts) | `t` | Folds Won | Worst Fold | 2025 / 2026 / 2027 (pts) |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `M4-base` (`4f740cb`) | `0.225779` | `0.014235` | `+0.0000` | — | — | — | — | — |
| `M4 + team` (`c5ea974`) | `0.225211` | `0.013756` | `+0.0568` | `[+0.0379, +0.0756]` | `+5.93` | 17/17 | `+0.0161` | `+0.0494` / `+0.0712` / `+0.0345` |
| `M4 + player` (`6b26adb`) | `0.225017` | `0.012914` | `+0.0762` | `[+0.0492, +0.1034]` | `+5.49` | 17/17 | `+0.0185` | `+0.0721` / `+0.0736` / `+0.0982` |
| `M4 + team + player` | `0.224670` | `0.014010` | `+0.1109` | `[+0.0794, +0.1429]` | `+6.87` | 17/17 | `+0.0559` | `+0.1084` / `+0.1128` / `+0.1130` |
| `M5-arch-only` (`967fb90`) | `0.225294` | `0.014570` | `+0.0485` | `[+0.0300, +0.0673]` | `+5.08` | 15/17 | `-0.0166` | `+0.0387` / `+0.0624` / `+0.0351` |
| `M5 + team` | `0.224859` | `0.013104` | `+0.0920` | `[+0.0655, +0.1179]` | `+6.91` | 17/17 | `+0.0042` | `+0.0678` / `+0.1203` / `+0.0790` |
| `M5 + player` | `0.224665` | `0.013214` | `+0.1114` | `[+0.0790, +0.1445]` | `+6.64` | 17/17 | `+0.0039` | `+0.1015` / `+0.1195` / `+0.1172` |
| `M5-comb (brier_platt)` | `0.224334` | `0.013441` | `+0.1445` | `[+0.1077, +0.1811]` | `+7.73` | 17/17 | `+0.0473` | `+0.1283` / `+0.1621` / `+0.1400` |
| **`M5-final (bf6a3ff)`** | **`0.224299`** | **`0.013084`** | **`+0.1480`** | **`[+0.1108, +0.1853]`** | **`+7.81`** | **17/17** | **`+0.0501`** | **`+0.1322` / `+0.1646` / `+0.1453`** |

*Notice the near-perfect additivity*: Team (`+0.057`) + Player (`+0.076`) + M5 Arch/Cal (`+0.049`) combine cleanly to **`+0.1480 pts`** with **17/17 folds won** and **+0.0501 pts on the single worst fold**. Per-season 17-fold verified CIs (`#33`): `2025 (n=1,230): +0.1322 [+0.0783, +0.1846] t=+4.87`; `2026 (n=1,230): +0.1646 [+0.1051, +0.2249] t=+5.45`; `2027 (n=380): +0.1453 [+0.0408, +0.2474] t=+2.75`.

### 10.2 Per-Prop 17-Fold Results (`M5-final` vs `M4-base`, `artifacts/milestone5_backtest.json`, `N = 2,840`)

| Prop | Rec400 | M4 Brier | **M5 Brier** | Delta vs M4 (pts) | 95% CI (pts) | `t` | ECE (M4->M5) | M5 vs Rec400 | Folds |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `home_bench_outscores_away` | `0.250481` | `0.230184` | **`0.226820`** | **`+0.3364`** | `[+0.1340, +0.5394]` | `+3.23` | `0.02484->0.02036` | `+2.3661` | 14/17 |
| `home_more_personal_fouls` | `0.247727` | `0.228539` | **`0.226179`** | **`+0.2360`** | `[+0.1017, +0.3685]` | `+3.46` | `0.01706->0.01559` | `+2.1548` | 14/17 |
| `home_more_turnovers` | `0.248384` | `0.223321` | **`0.221168`** | **`+0.2153`** | `[+0.0971, +0.3402]` | `+3.47` | `0.01851->0.01796` | `+2.7215` | 14/17 |
| `any_player_5_plus_3pm` | `0.236397` | `0.229455` | **`0.227619`** | **`+0.1836`** | `[+0.0495, +0.3156]` | `+2.68` | `0.00709->0.00853` | `+0.8778` | 13/17 |
| `any_player_30_plus_pts` | `0.244803` | `0.230894` | **`0.229234`** | **`+0.1660`** | `[+0.0385, +0.2928]` | `+2.55` | `0.01563->0.01157` | `+1.5569` | 9/17 |
| `two_plus_double_doubles` | `0.247204` | `0.228910` | **`0.227844`** | **`+0.1066`** | `[+0.0213, +0.1937]` | `+2.41` | `0.01537->0.01963` | `+1.9360` | 11/17 |
| `losing_team_player_25_plus_pts` | `0.247364` | `0.235994` | **`0.235140`** | `+0.0854` | `[-0.0109, +0.1836]` | `+1.72` | `0.00593->0.01025` | `+1.2224` | 11/17 |
| `both_score_25_q1` | `0.250597` | `0.243155` | **`0.242437`** | **`+0.0718`** | `[+0.0088, +0.1351]` | `+2.22` | `0.01456->0.00538` | `+0.8160` | 12/17 |
| `both_lead_q4` | `0.212570` | `0.208901` | **`0.208366`** | `+0.0535` | `[+0.0006, +0.1067]`* | `+1.99` | `0.00345->0.00784` | `+0.4204` | 11/17 |
| `home_win` | `0.249647` | `0.198439` | **`0.198184`** | `+0.0255` | `[-0.0106, +0.0613]` | `+1.39` | `0.01991->0.01373` | `+5.1463` | 14/17 |

*\*`both_lead_q4` sits right on the 95% boundary (`[+0.0006, +0.1067]` in `#31` vs `[-0.0003, +0.1056]`, `t = +1.98` on verifier's bootstrap seed in `#33`), giving 7–8/10 props individually 95%-significant and 10/10 improved.*

---

## 11. Artifact Index, Commit Ledger & Exact Reproduction Commands

### Commit Ledger
| Commit | Branch / Origin | Scope | Verifier Status |
|---|---|---|---|
| `4f740cb` | `feat/m4-totals-refs-dnp` | Baseline M1–M4 codebase | Audited (`#7`) |
| `b5d70a0` (`708c3e0` on `swarm-final`) | `auditor` | `scripts/audit_predictions.py`, `scripts/simulate_season.py`, `tests/test_simulate_season.py`, `artifacts/past_predictions_audit.json`, `artifacts/season_2026_simulation.json` | **PASS (`#12`)** |
| `405ab53` (`6d8eeaf` on `swarm-final`) | `auditor` | 5 live-inference & pipeline bug fixes (`inference.py`, `espn_live.py`, `cli.py`, regression tests) | **PASS (`#17`)** |
| `c5ea974` (`6997544` on `swarm-final`) | `feat-team` | 68 team/game-flow/rotation/opp-adj features (`features.py`, `tests/test_features.py`) | **PASS (`#22`)** |
| `967fb90` | `model-cal` | `M5PropModel` + Brier-optimal calibrators (`calibration.py`, `m5_models.py`, `tests/test_m5_models.py`) | **PASS (`#24`)** |
| `6b26adb` (`b1da351` on `swarm-final`) | `feat-player` | 42 V2 player/lineup/starter-promotion features (`features_player.py`, `tests/test_features_player.py`) | **PASS (`#27`)** |
| **`bf6a3ff`** | `swarm-model-cal-d4afd5a1` / `swarm-final` | Phase 2 combined M5 (`536` causal features, `M4` preserved bit-for-bit, `--model m5` default CLI, `artifacts/milestone5_backtest.json`, updated `artifacts/season_2026_simulation.json`) | **PASS (`#33`)** |

### Exact Reproduction Commands
```bash
# 1. Lint & full unit/causality/regression test suite (85 passed)
.venv/bin/ruff check src tests scripts
.venv/bin/pytest -q

# 2. Rebuild strictly causal 6,530 x 536 pre-game feature matrix from data/raw
.venv/bin/python -m nba_forecast.cli build-dataset

# 3. 17-fold chronological walk-forward benchmark (M2 / M3 / M4 / M5 -> 0.224299, ECE 0.013084)
OMP_NUM_THREADS=1 .venv/bin/python scripts/hillclimb_eval.py

# 4. Full backtest report -> artifacts/milestone5_backtest.json
.venv/bin/python -m nba_forecast.cli backtest

# 5. Past predictions audit & M4 OOS error anatomy -> artifacts/past_predictions_audit.json
.venv/bin/python scripts/audit_predictions.py \
  --data-dir data/processed \
  --artifacts-dir artifacts \
  --out artifacts/past_predictions_audit.json

# 6. Full 2025-26 & 2026-27 YTD weekly chronological simulation -> artifacts/season_2026_simulation.json
OMP_NUM_THREADS=1 .venv/bin/python scripts/simulate_season.py \
  --data-dir data/processed \
  --cadence weekly \
  --out artifacts/season_2026_simulation.json

# 7. Idempotent dry-run check with default M5 model
.venv/bin/python -m nba_forecast.cli dry-run-submit --model m5
```
