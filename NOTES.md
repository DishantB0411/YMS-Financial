# Approach Notes (`NOTES.md`)

## 1. Problem & Key Regime Insight
We predict before the 09:15 IST market open whether each Nifty-50 stock will breach `(pclose × 0.98, pclose × 1.02)` intraday (`max_move_pct > 2%`).

Exploratory analysis on the 97 training dates (`2026-03-04` to `2026-10-30`, 4,850 rows) revealed a severe market-regime shift:
- **March–April 2026:** 58%–67% daily move rate (`India VIX ~21`, `Nifty 5-day RV ~21%–23%`).
- **June–September 2026:** 16%–33% daily move rate (`India VIX ~11.5–14.8`, `Nifty 5-day RV ~7%–11%`).
- **October 2026:** Rebounded to ~46%–51% move rate.

Because the pass bar requires `precision > 0.60` and the test dates are calmer overall (34.4% moved vs. 41.2% in train), calibrating on aggregate training precision alone causes models to over-flag stocks in calm months and drop below 0.60 precision.

---

## 2. Features (`features.py` & `prepare_user_historical_info.py`)

### Strict Zero-Look-Ahead External Features (`user_historical_info.csv`)
All external features for date `D` are computed strictly from exchange sessions dated `< D` (via `yfinance`):
- **Indian Market Regime (`^NSEI`, `^INDIAVIX`, latest session `< D`):** `indiavix`, `indiavix_ma5_rat` (India VIX vs. 5-day average), `nsei_rv5` (5-day annualised Nifty realized volatility), plus cross-sectional breadth across the 50 stocks (`mkt_yf_moved1`, `mkt_yf_moved5`: fraction of Nifty-50 stocks moving >2% on `D-1` and over the past 5 days).
- **Overnight US Volatility (`^IXIC`, `^VIX`, latest US session `< D`, closing ~01:30–02:30 IST before India opens at 09:15 IST):** `usvix`, `ixic_abs_ret1`.
- **Per-Stock Realized Volatility & Tail Quantiles (`<NAME>.NS`, `< D`):**
  - Garman-Klass range-based volatility at 5-, 20-, and 60-day horizons (`yf_gk5`, `yf_gk20`, `yf_gk60`) and analytical 2% barrier-hit probabilities `4 * Φ(-0.02 / σ_daily)` (`yf_prob_gk5`, `yf_prob_gk20`).
  - Empirical tail quantiles of `max_move_pct` (`yf_q75_40`, `yf_q80_60`) and historical >2% move rates (`yf_moved_rate20`, `yf_moved_rate60`).
  - Prior-day overnight gap (`yf_gap1`), systematic Nifty-beta volatility (`yf_sys_vol`), and 20-day idiosyncratic volatility (`yf_idio_vol`).

### Pre-Open Info Features (`historical_info/<D>_n50.info.csv`)
- Analytical 2% barrier-hit probability from option-implied volatility (`prob_vix`), `vix`, `vix_zscore_smooth`, `vix_zscore_raw`, relative VIX vs. market median (`vix_rel_mkt`), volatility term-structure ratios (`vix_1m_ratio`, `vix_3m_ratio`), prior-day range (`prev_range`), cross-sectional 80th-percentile VIX (`mkt_vix_p80`), abnormal volume ratio (`log_vol_ratio = log1p(pvolume) - log1p(mddv_20)`), and `weekday`.

### External Data Ablation (5-Fold Date-Grouped CV on 68 Unmasked Training Dates)
- **Internal features only:** AUC = `0.7113`, AP = `0.6198`, `@precision>=0.68` score = `0.7193` (recall `0.300`).
- **Internal + External features:** AUC = `0.7380–0.7426`, AP = `0.6754–0.6826`, `@precision>=0.68` score = `0.7708–0.7777` (recall `0.412–0.451`).
External regime and realized tail features improved AP by ~+0.06 and score by ~+0.055, so `user_historical_info.csv` was retained.

---

## 3. Modeling & Training Strategy (`train_model.py`, `predict.py`)

A key finding was that **continuous regression on `log(max_move_pct)`** (exploiting the full continuous magnitude in `train_labels.csv` and converting predicted log-move $\hat{\mu}$ via $\Phi((\hat{\mu} - \log 2)/\hat{\sigma})$) outperformed pure binary classification in both AUC and log-loss.

We combine two complementary ensembles (with March–April dates weighted `0.4x` vs. `1.0x` for May–October so calm-regime performance is not dominated by early high-vol months):
1. **Model A (trained on the 68 unmasked training dates, all 30 features):**
   - `Ridge(alpha=90.0)` on `log(max_move_pct)` (weight `0.35`)
   - `LGBMRegressor` (shallow depth 3, strong L1/L2 regularization) on `log(max_move_pct)` (weight `0.25`)
   - `LogisticRegression(C=0.03)` on `moved` (weight `0.25`)
   - `MLPClassifier(hidden_layer_sizes=(16,), alpha=6.0)` on `moved` (weight `0.15`)
2. **Model B (trained on all 97 training dates, 21 unmasked external + volume/weekday features):**
   - `Ridge(alpha=90.0)` on `log(max_move_pct)` (weight `0.60`)
   - `LogisticRegression(C=0.03)` on `moved` (weight `0.40`)

Final probability when `vix` is present: `0.70 * p_A + 0.30 * p_B` (falling back cleanly to `p_B` when `vix` is blanked, such as on masked practice dates).

All linear, MLP, and imputer/scaler parameters are serialized to `model_params.json`, and the LightGBM booster is saved to `model_a_lgb.txt` so no `.pkl`/`.csv` model artifacts are needed in the grading sandbox.

---

## 4. Validation & Threshold Tuning (No Test Data Used)
- **Validation scheme:** 5-fold `StratifiedGroupKFold` grouped by `date` (all 50 stocks of a date kept together) and stratified by month, plus targeted validation inside the **May–October subset** (`46` unmasked dates, `33.2%` move rate — matching the calmer test regime) and 2,000 Monte Carlo 21-date random subsamples filtered to calm draws (`move_rate <= 0.36`).
- **Threshold choice (`0.62`):**
  - On 5-fold date-grouped CV (`w_A=0.70`): OOF AUC = `0.7385`, May–Oct AUC = `0.7038`, OOF precision = **`0.728`**, recall = **`0.338`**, score = **`0.7516`**.
  - Inside the calm/normal May–October subset (`33.2%` move rate): precision = **`0.663`**.
  - In Monte Carlo 21-date calm draws (`move_rate <= 0.36`), `th=0.62` improved the `precision > 0.60` pass rate from `65.6%` (`th=0.60`) to **`89.3%`** (`mean precision = 0.662`).

---

## 5. What We Tried That Did Not Work
- **Naive VIX / prior-range rule (starter `predict.py`):** Achieves ~`0.627` precision on train but collapses on calm dates because it ignores market-wide volatility regimes.
- **Large collinear feature set (46 features):** Hurt generalization (AUC dropped from `~0.74` to `~0.722`) and caused sign flips in logistic regression due to collinearity across rolling windows.
- **Log-transforming macro volatility (`log(indiavix)`, `log(usvix)`):** Compressed the contrast between high-vol and calm regimes, dropping OOF AUC from `0.742` to `0.730`.
- **Expanding-window stock historical move rate (`yf_moved_rate_exp`):** Overweighted March–April shock days early in the sample and slightly degraded May–October AUC.
