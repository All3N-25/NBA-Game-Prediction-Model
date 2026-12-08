---
trigger: always_on
---

# NBA AI Forecasting Competition Guidelines

All data pipelines, feature engineering, modeling, evaluation, and submission code in this workspace must adhere to these competition mechanics and engineering rules.

## 1. Event Overview & Mechanics
- **Schedule**: 6 monthly NBA AI forecasting rounds (**Nov 2026 – Apr 2027**), each scored on an individual monthly leaderboard.
- **Submission Policy**: Automated API submissions; strictly **one bot per player**.

## 2. Forecast Output Contract (The 10 Questions)
For each NBA game, output an **integer probability from `1` to `99`** (inclusive, representing `0.01` to `0.99`) across 10 specific Yes/No game props covering:
1. Game outcomes
2. Double-doubles
3. Bench scoring
4. Turnovers
5. Fouls
6. 4th-quarter lead changes
7. 1st-quarter scoring
8. 30-point scorers
9. 3-pointers
10. Losing-team high scorers

**Hard Output Constraints**:
- Every submitted probability must be an integer `p` satisfying `1 <= p <= 99`. Never emit `0`, `100`, floats, `NaN`, or `null` in active answer payloads.

## 3. Scoring & Evaluation Rules
- **Brier Score**: Each answered question is evaluated via Brier score: `(outcome - probability)^2`, where `outcome` is `1` (Yes) or `0` (No) and `probability = p / 100.0`.
- **Crowd Benchmark**: Leaderboard points are benchmarked against crowd performance: `(Crowd_Brier - Your_Brier) * 100` (beating the crowd's Brier score yields positive points; worse than crowd yields negative points).
- **Skipping Policy**: Skipping a question nets **`0` points**. Never skip due to unhandled exceptions; only skip deliberately when data is critically missing or expected edge vs. the crowd is uncalibrated/negative.
- **Validation Metric Alignment**: Always evaluate models using strictly chronological (leak-free) splits on Brier score (and calibration metrics), never raw classification accuracy.

## 4. Core Strategy & Engineering Mandates
1. **Probability Calibration First**:
   - Prioritize post-hoc and native probability calibration (e.g., Platt scaling, isotonic regression, beta calibration, reliability curves) and shrink/clip extreme outputs away from `1` and `99` unless overwhelmingly supported by calibrated evidence, avoiding severe quadratic Brier penalties from overconfident predictions.
2. **Targeted Prop-Specific Features**:
   - Engineer dedicated domain features tailored to each of the 10 props (e.g., team pace, bench rotation depth/minutes, turnover and foul tendencies, 1Q starts and 4Q clutch/lead-change dynamics, player usage/3PT volume/30-pt & double-double distributions, lineup/injury availability, rest/travel/back-to-backs) rather than reusing a single generic game-outcome feature set.
3. **Resilient Automated API Submissions**:
   - Enforce pre-submission schema and range validation (`int` in `[1, 99]` across expected question IDs).
   - Implement timeouts, exponential backoff with jitter for transient network/HTTP errors, idempotent re-runs, structured logging, and per-game/per-question fault isolation so a single failure never aborts an entire slate.
   - Load all API credentials strictly from environment variables (never hardcode secrets or commit tokens).
