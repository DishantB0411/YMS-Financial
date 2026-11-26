# Approach Notes (`NOTES.md`)

## 1. Problem & Key Regime Insight
We predict before **09:15 IST** on trading day `D` whether each Nifty-50 stock (`50` stocks) will satisfy:
`max(high - pclose, pclose - low) / pclose > 0.02`.

Exploratory analysis across the `97` training dates (`2026-03-04` to `2026-10-30`, `4,850` rows, `41.15%` positive base rate) confirmed:
1. **Severe Regime Shift:** March–April 2026 had `58%–67%` daily `>2%` move rates (`India VIX ~21`), dropping to `18.3%–31.6%` in June–September (`India VIX ~11.5–14.8`), and rebounding to `46.0%` in October.
2. **29 Masked Dates (`29.9%` of rows):** On `29` training dates, `vix`, `vix_1m..1y`, `vix_zscore_*`, `pclose`, `phi`, and `plo` are completely blanked in `historical_info/`.

---

## 2. Systematic Experimental Findings

### Phase 1: Missing Value Imputation (`EXP-I0` vs `EXP-I1` vs `EXP-I2`)
Evaluated on strictly chronological expanding-window walk-forward (`27` burn-in dates in Mar–Apr + `5` chronological blocks of `14` dates = `70` OOF dates, `3,500` rows, May–Oct `33.0%` base rate):
- **`EXP-I0` (Native NaN / fold median):** `HGBC AUC = 0.6420`, `Linear AUC = 0.6274`.
- **`EXP-I1` (Causal stock carry-forward):** Improved `HGBC AUC = 0.6508` (`AP = 0.4704`), `Linear AUC = 0.6267`.
- **`EXP-I2` (Causal carry-forward + peer/macro `indiavix` scaling):** When tested on parsimonious internal + external features (`core_10_int_ext`), `I2` beat `I1` on every compact feature set (`AUC: 0.6689 vs 0.6647`, `AP: 0.4894 vs 0.4863`), and lifting masked-date `Model B` AUC to `0.6311` (`AP = 0.4563`). **Selected `EXP-I2`**.

### Phase 2: Feature Engineering & Parsimony (`EXP-F1..F6`)
- Adding large collinear feature sets (`56` to `78` features, or Group D sector/peer-correlation expansions) degraded chronological OOF generalization (`Linear AUC` fell from `0.6689` to `0.5790` due to overfitting across only `27–83` unique macro dates).
- Dropping noisy overnight/macro ratios (`usvix`, `ixic_abs_ret1`, `indiavix_ma5_rat`, `yf_sys_vol`, `yf_idio_vol`) and retaining a parsimonious **14-feature `Model A`** (`prob_vix`, `vix_zscore_smooth`, `vix_ratio_1m`, `prev_range_pct`, `mkt_med_implied_daily_vol`, `vix_rel_mkt`, `prob_consensus`, `rank_consensus`, `yf_prob_gk5`, `yf_prob_gk20`, `yf_q75_40`, `yf_moved_rate20`, `indiavix`, `log_vol_ratio`) and **8-feature `Model B`** (`yf_prob_gk5`, `yf_prob_gk20`, `yf_q75_40`, `yf_moved_rate20`, `indiavix`, `log_vol_ratio`, `I2`-imputed `prob_vix`, `I2`-imputed `vix_zscore_smooth`) jumped chronological WF to **`AUC = 0.6744–0.6778`, `AP = 0.4949–0.4987`** (and Unmasked `AUC = 0.7000, AP = 0.5122`).

### Phase 3: Causal Regime-Switching (`EXP-R1..R3`)
We fit a pure-NumPy **2-state diagonal Gaussian HMM** strictly on training daily pre-open summaries (`indiavix`, `nsei_rv5`, `mkt_yf_moved5`, `mkt_med_implied_daily_vol`, `mkt_med_vix_zscore_smooth`) and run a strictly causal forward filter `P(S_D = 1 | x_{1:D})` at inference time (no backward smoothing, no future dates):
- **`EXP-R1` (HMM probabilities as features):** Boosted `score` in high-threshold tail, though increased variance in Fold 5.
- **`EXP-R2` (Separate per-regime classifiers):** Fragmented limited date counts (`AUC` dropped to `0.6434`).
- **`EXP-R3` (Regime-aware probability shift `p_adj = clip(p - 0.02 * (1 - p_regime_high_vol), 0, 1)`):** Preserved full ranking (`WF AUC = 0.6744, AP = 0.4949`) while trimming calm-regime false positives. **Selected `EXP-R3 (gamma = 0.02)`**.

### Phase 4 & 5: Model Families, Calibration & Threshold Selection (`EXP-M1..M5`)
- **Pure tree models (`EXP-M2` HGBC, `EXP-M3` RF/ET)** overfit early high-vol folds (`WF AUC = 0.611–0.633`).
- **In-fold Platt / Isotonic calibration (`EXP-M4`)** hurt WF ranking (`AUC = 0.626 / 0.592`) because nested temporal splits inside small folds shrunk training windows.
- **Final Selected Architecture (`C5_ultra_lgb_R3_0.02`, `EXP-M5` blend):**
  - Dual routing (`w_a = 0.70` when `vix` is present on date `D`, falling back to `Model B` on masked dates).
  - **Model A (68 unmasked training dates, 14 features, `0.3x` Mar–Apr weight):** `Ridge(alpha=150)` on `log(max_move_pct)` (`0.45`) + `LogisticRegression(C=0.03)` (`0.35`) + shallow `LGBMRegressor` (`max_depth=3, num_leaves=6, min_child_samples=80`, `0.20`).
  - **Model B (97 dates with `I2` imputation, 8 features, `0.3x` Mar–Apr weight):** `Ridge(alpha=200)` (`0.4125`) + `LogisticRegression(C=0.02)` (`0.3375`) + shallow `LGBMRegressor` (`max_depth=2, num_leaves=5, min_child_samples=100`, `0.25`).
  - **Threshold (`0.63`):** Selected on walk-forward + calm subsample stability:
    - Chronological WF (`70` May–Oct OOF dates): `prec = 0.656`, `rec = 0.069`, `score = 0.459` (vs baseline WF `prec = 0.561` FAIL).
    - Last-25 chronological training dates: `prec = 0.733`, `rec = 0.053`.
    - 5-fold `StratifiedGroupKFold` (97 dates): `prec = 0.742`, `rec = 0.269`, `score = 0.718`.
    - 1,000 Monte Carlo 25-date calm draws (`move_rate <= 0.36`): **`91.1%` pass rate (`>0.60` precision)**, **`mean_prec = 0.678`**, **`p10_prec = 0.605`**, **`mean_rec = 0.200`**, **`mean_score = 0.641`**.

---

## 3. Packaging & Zero-Leakage Compliance
- `user_historical_info.csv` covers all `138` dates in `data/all_dates.txt` (`6,900` rows, `0` NaNs) strictly from exchange sessions `< D`.
- `model_params.json`, `model_a_lgb.txt`, and `model_b_lgb.txt` serialize all linear weights, scalers, medians, HMM parameters, and shallow LightGBM boosters without `.pkl`/`.csv` model artifacts.
- `predict.py` reads only `historical_info/` files `<= --date` and `user_historical_info.csv` rows `<= --date`, running causal `I2` imputation and causal HMM forward filtering in `< 0.3s` per date.
