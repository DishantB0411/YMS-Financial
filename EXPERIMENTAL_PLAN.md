# Experiment Action Plan: Nifty-50 Greater Than 2% Intraday Move Prediction

## 1. Objective & Hard Constraints

Predict before **09:15 IST** on trading day `D` whether each Nifty-50 stock (`50` stocks across `97` training days and `41` test days, `2026-03-04` to `2026-10-30`) will satisfy:

`moved = max(high - pclose, pclose - low) / pclose > 0.02`

### Non-Negotiable Rules & Grading Constraints
1. **Strict Pre-09:15 Causal Cutoff:** Any feature or external datum for date `D` may only use information available before `09:15` on date `D`. When grading date `D`, the evaluator provides `historical_info/` up to `D` and strips rows in `user_historical_info.csv` dated after `D`.
2. **No Test-Date Leakage:** Never tune thresholds, select features, impute using test labels, or inspect test outcomes during model development. Use only training dates (`train_dates.txt` / `data/historical_info/` / `data/train_labels.csv`) for model selection and threshold tuning.
3. **Evaluation Metric & Pass Gate:**
   - Must achieve **precision greater than 0.60** (`TP / (TP + FP) > 0.60`) on test predictions to pass.
   - Ranking metric: `score = sqrt(1 / (0.75 / precision + 0.25 / recall))`.
   - Training base rate is ~41.2% and test base rate is ~34.4%, so target well above `0.60` precision in training validation (e.g., `0.66` to `0.72` target validation precision) to preserve a safety margin.
4. **Submission Packaging Rules:**
   - Do not rely on `.pkl`, `.parquet`, `.feather`, or `.zip` files being copied into the isolated grading directory; store learned parameters/weights/thresholds in clean `.py` modules or lightweight `.json` files.
   - Keep runtime fast and CPU-friendly (well within the 300s/date limit; target `< 2` seconds per date).
   - Handle missing/blank fields (`pclose`, `phi`, `plo`, `pvolume`, `mddv_20`, VIX columns) and partial early-window history (`2026-03-02` start) without crashing.

---

## 2. Lightweight Compute Policy (No Heavy Models)

- **Allowed Model Families:** Logistic Regression (`L1`/`L2`/ElasticNet), Ridge/Lasso/Huber regressors (for predicting continuous expected daily range/volatility if used as a meta-feature), shallow/regularized Gradient Boosted Trees (`LightGBM` or `scikit-learn` `HistGradientBoostingClassifier` with small `n_estimators` and shallow `max_depth`), small `RandomForest` / `ExtraTrees`, calibrated probability blenders, and low-state Gaussian/Student-t `Hidden Markov Models` (`hmmlearn` or compact NumPy forward filter).
- **Explicitly Excluded:** Deep neural networks, transformers, heavy hyperparameter grid/Bayesian sweeps over thousands of configs, multi-seed ensembles of large trees, or heavy simulation loops inside `predict.py`.

---

## 3. Phase 0: Repository Audit & Leak-Free Data Harness

1. **Inspect Existing Scripts & Data:**
   - Read `predict.py`, `prepare_user_historical_info.py`, `test_predictions.py`, `evaluator/run_evaluation.py`, and `evaluator/baselines.py`.
   - Verify how `run_evaluation.py` invokes `predict.py` per date and how `user_historical_info.csv` is filtered by date.
2. **Audit Missingness & Blank Patterns:**
   - Log missing/blank rates per column across all training info files and across `info_all.csv` (features only, without using test labels for decisions).
   - Identify dates where `pclose`, `phi`, `plo`, or VIX fields are blank or where lookback history is short.
3. **Build an Offline Local Experiment Runner (`experiments/run_experiments.py`):**
   - Must simulate the **exact causal per-date cutoff** used by `run_evaluation.py` (when evaluating date `D`, only info files `<= D` and `user_historical_info` rows `<= D` are visible).
   - Must compute and log for every experiment: `precision`, `recall`, `score`, `pass_flag` (`precision > 0.60`), positive prediction count, and per-fold variance across walk-forward splits.

---

## 4. Phase 1: Missing Value Imputation & Blank-Handling Experiments

Because blank values appear naturally (incomplete prior-day data or masked prior-day test info), test imputation strictly inside each causal step using only past/current pre-open info:

- **EXP-I0 (Baseline Safe Masking):** Keep `NaN`s for tree/hist-GB models that support native missing splits; for linear/HMM models, apply causal fallback rules below.
- **EXP-I1 (Causal Stock-Level Last-Known Carry-Forward):** For a stock on date `D`, fill missing `pclose`, `phi`, `plo`, `pvolume`, `mddv_20`, or VIX values from the most recent non-null prior observation `<= D` for that same stock, plus a binary missingness indicator flag (`is_missing_phi_plo`, `is_missing_vix`, `is_missing_pclose`).
- **EXP-I2 (Cross-Sectional / Peer Ratio Imputation):** When a stock's `vix` or range metric is missing on date `D`, impute using that stock's historical ratio to the Nifty-50 cross-sectional median multiplied by today's Nifty-50 cross-sectional median (computed strictly from non-missing pre-open rows on date `D`).
- **Selection Rule:** Compare out-of-fold validation `score` and `precision` across `EXP-I0`, `EXP-I1`, and `EXP-I2` on a fixed baseline classifier. Keep the simplest imputation strategy that improves stability and avoids errors on blank rows.

---

## 5. Phase 2: Feature Engineering & Transformation Experiments

All features must be computed strictly from pre-09:15 data on or before date `D`.

### Group A: Implied Volatility & Threshold Physics
- `implied_daily_vol = vix / sqrt(252)`
- `implied_daily_vol_raw = vix_raw_equivalent_if_available_else_vix / sqrt(252)` (use actual available columns in info files)
- `vol_to_2pct_ratio = implied_daily_vol / 2.0`
- `vol_log_ratio_2pct = log((implied_daily_vol + 1e-6) / 2.0)`
- `vix_zscore_diff = vix_zscore_raw - vix_zscore_smooth` (captures short-term intraday VIX spikes vs smoothed level)
- `vix_zscore_abs = abs(vix_zscore_smooth)`

### Group B: Volatility Term Structure & Momentum
- `vix_ratio_1m = vix / max(vix_1m, 1e-6)`
- `vix_ratio_3m = vix / max(vix_3m, 1e-6)`
- `vix_1m_to_3m = vix_1m / max(vix_3m, 1e-6)`
- `vix_3m_to_6m = vix_3m / max(vix_6m, 1e-6)`
- `vix_diff_1m = vix - vix_1m`
- Causal rolling `1d`, `3d`, and `5d` changes in `vix` and `vix_zscore_smooth` per stock (using only dates `<= D`).

### Group C: Prior-Day Range, Price Position & Liquidity
- `prev_range_pct = (phi - plo) / max(pclose, 1e-6)` (when `phi`, `plo`, `pclose` are present)
- `prev_up_wick_pct = (phi - pclose) / max(pclose, 1e-6)`
- `prev_down_wick_pct = (pclose - plo) / max(pclose, 1e-6)`
- `prev_range_to_implied_ratio = (prev_range_pct * 100.0) / max(implied_daily_vol, 1e-6)`
- `rel_volume_20d = pvolume / max(mddv_20, 1.0)`
- `log_mddv_20 = log(max(mddv_20, 1.0))`

### Group D: Similar-Stock, Cross-Sectional & Sector Dynamics
- **Market-wide pre-open breadth on date `D` (across the 50 stocks):**
  - Cross-sectional mean, median, 75th percentile, and std of `implied_daily_vol`, `vix_zscore_smooth`, `vix_ratio_1m`, and `prev_range_pct`.
  - Share of Nifty-50 stocks on date `D` with `implied_daily_vol > 2.0` or `vix_zscore_smooth > 0.5`.
- **Relative-to-market features per stock on date `D`:**
  - `stock_vol_minus_mkt_med = implied_daily_vol - mkt_med_implied_daily_vol`
  - `stock_vol_ratio_mkt_med = implied_daily_vol / max(mkt_med_implied_daily_vol, 1e-6)`
  - `stock_prev_range_minus_mkt_med = prev_range_pct - mkt_med_prev_range_pct`
- **Sector / peer group features (static Nifty-50 sector mapping, zero look-ahead):**
  - Map each Nifty-50 symbol to a broad sector (e.g., Financials/Banking, IT, Auto, Energy/Oil & Gas, Metals/Mining, FMCG, Pharma/Healthcare, Consumer/Telecom/Infra).
  - Compute sector-level mean/median of `implied_daily_vol`, `vix_zscore_smooth`, and `prev_range_pct` on date `D`, plus stock-minus-sector spreads.
- **Historical co-movement / peer similarity (strictly causal up to `D - 1`):**
  - Using only past pre-open `vix` or `prev_range_pct` series available up to `D - 1`, compute each stock's correlation or Euclidean similarity to the market/sector or top-K correlated peers, and include the average `implied_daily_vol` of top-K correlated peers on date `D`.

### Group E: Transformations & Feature Ablation Experiments
Test transformations and ablations incrementally:
- `EXP-F1`: Group A only (baseline physics).
- `EXP-F2`: Group A + Group B (term structure & short changes).
- `EXP-F3`: EXP-F2 + Group C (prior-day range & liquidity).
- `EXP-F4`: EXP-F3 + Group D market & sector peer features.
- `EXP-F5`: EXP-F4 + Group D historical peer correlation features.
- `EXP-F6`: Test rank/quantile scaling or winsorization (clipping extreme outliers at 1st/99th causal percentiles) for linear models vs raw/monotone features for tree models.

---

## 6. Phase 3: Regime-Switching Model Experiments

Test whether explicit regime-switching signals improve precision and calibration without overfitting the 97 training dates:

1. **Construct a Causal Market Regime Time Series:**
   - Using daily pre-open cross-sectional summaries (e.g., Nifty-50 median `implied_daily_vol`, median `vix_zscore_smooth`, median `vix_ratio_1m`, and median `prev_range_pct`), fit a **2-state** (and optionally **3-state**) regime model (`calm / low-swing` vs. `elevated / high-swing`).
2. **Strict Causal Filtering Rule (No Smoothing / No Future Fit):**
   - For any prediction date `D`, fit or run the forward filter strictly on observations up to `D - 1` (or `D` pre-open inputs where defined) so no future dates (`> D`) ever enter state estimation.
   - Extract:
     - `p_regime_high_vol` (filtered probability of being in the higher-volatility regime)
     - `p_regime_next_high_vol` (one-step-ahead expected probability using the estimated transition matrix)
     - `regime_expected_vol_scale` (regime-weighted expected volatility level)
3. **Regime Integration Experiments:**
   - `EXP-R1`: Add filtered regime probabilities and next-step regime probability as features to the main classifier.
   - `EXP-R2`: Train separate lightweight classifiers per regime (when enough samples exist per regime) and blend probabilities using filtered regime weights.
   - `EXP-R3`: Regime-aware probability adjustment / threshold shift (e.g., requiring higher predicted probability in calmer regimes to protect precision).

---

## 7. Phase 4: Model Family & Calibration Experiments

Compare fast, low-compute models on the exact same feature sets and validation splits:

- `EXP-M1`: Regularized Logistic Regression (`L2` / `ElasticNet`) with standardized features.
- `EXP-M2`: Shallow Gradient Boosted Trees (`HistGradientBoostingClassifier` / `LightGBM` with `max_depth` between `2` and `4`, `min_samples_leaf` >= `30`, low learning rate).
- `EXP-M3`: Shallow Random Forest / Extra Trees (`max_depth` between `3` and `6`, `n_estimators` around `100` to `200`).
- `EXP-M4`: Probability calibration (`Platt scaling` / logistic recalibration or `isotonic` fitted strictly inside each training fold, never on validation/test).
- `EXP-M5`: Lightweight blend (e.g., weighted average of predicted probabilities from a regularized linear model and a shallow tree model).

---

## 8. Phase 5: Validation Scheme & Precision-Constrained Threshold Tuning

Because test dates have a lower positive rate (~34.4%) than training dates (~41.2%) and precision must exceed `0.60`:

1. **Time-Ordered / Walk-Forward Validation on Training Dates:**
   - Sort the `97` training dates chronologically.
   - Use **expanding-window walk-forward splits** (for example, `5` chronological validation blocks covering later training dates while keeping an initial burn-in window for training and rolling features) AND a final held-out chronological block (e.g., last ~20–25 training dates) to check regime shift stability.
   - Never use random k-fold shuffling across dates.
2. **Threshold Selection Rule:**
   - Collect out-of-fold predicted probabilities across walk-forward validation folds.
   - Evaluate candidate thresholds `tau` in `[0.35, 0.85]`.
   - Filter to thresholds that achieve **out-of-fold precision >= 0.68** (giving a strong cushion above the `0.60` pass bar when moving to a calmer regime).
   - Among qualifying thresholds, select the one maximizing `score` (and verify consistent precision across individual walk-forward folds, not just pooled).
   - Save the final model parameters and chosen threshold(s) in a lightweight `.json` / `.py` config (no large binary files).

---

## 9. Phase 6: Final Pipeline & Grading Verification Checklist

1. Implement `prepare_user_historical_info.py` to generate `user_historical_info.csv` covering **every date in `data/all_dates.txt`** strictly from pre-09:15 information.
2. Implement `predict.py` accepting `--date`, `--historical-info`, `--user-historical-info`, and `--out-dir`, writing `<out-dir>/<YYYYMMDD>.predictions.csv` with columns `name,prediction` (`True`/`False` for all 50 stocks).
3. Run both grading commands:
   - `python evaluator/run_evaluation.py my_submission`
   - `python evaluator/run_evaluation.py my_submission --data evaluator/data`
4. Verify zero crashes, fast execution per date, clean handling of blank fields, and `PASS` (`precision > 0.60`) with strong `score`.
5. Write `NOTES.md` documenting final features, imputation, regime/peer experiments, walk-forward threshold tuning, and what did not improve validation performance.