# Approach Notes (`NOTES.md`)

## 1. Problem Framing & Data Observations
We predict before **09:15 IST** on trading day `D` whether each Nifty-50 stock (`50` stocks) will satisfy:
`max(high - pclose, pclose - low) / pclose > 0.02`.

Inspection of the `97` training dates (`2026-03-04` to `2026-10-30`, `4,850` rows, `41.15%` base move rate) highlighted two key properties:
1. **Volatility Regime Shift:** Daily moved fractions vary strongly at the market level across months — elevated in March–April (`58%–67%`, `India VIX ~21`), calmer in June–September (`18%–32%`, `India VIX ~11.5–14.8`), and rebounding in October (`46%`). A model fitted unweighted across all dates over-predicts moves during calmer months.
2. **Missing History:** Several training dates (`29` of `97`) have masked `pclose`, `phi`, `plo`, and `vix*` columns when the prior trading day was held out as a test date, and occasional `phi`/`plo` or `vix` blanks also appear in unmasked files. All feature preprocessing must therefore work causally even when prior-day fields are blank.

---

## 2. Pre-Open External Data & Causal Imputation

### External Data (`prepare_user_historical_info.py` -> `user_historical_info.csv`)
All external features for date `D` are computed strictly from exchange sessions with `session_date < D` (before `09:15 IST` on `D`, with zero look-ahead) via `yfinance` for the `50` NSE constituents (`<NAME>.NS`) and `^INDIAVIX` / `^NSEI`:
- **`indiavix`:** Prior NSE session closing India VIX level.
- **`yf_q75_40`:** Rolling `40`-day `75th` percentile of each stock's realized max intraday move `max(high - pclose, pclose - low) / pclose`.
- **`yf_prob_gk5`:** Brownian barrier hit-probability approximation `min(1, 4 * Phi(-0.02 / sigma_GK5))` using `5`-day Garman–Klass daily volatility.

### Causal Imputation (`features.py`)
At both training and per-date inference time (`dates <= D` only):
1. `pclose`, `phi`, `plo`, `pvolume`, `mddv_20`, and `vix_zscore_smooth` are forward-filled per stock (`groupby("name").ffill()`).
2. Missing `vix` and `vix_1m` values are imputed causally using the stock's latest observed ratio to the cross-sectional daily median when present, or scaled by the causal ratio of current `indiavix` to `indiavix` on the stock's last observed VIX date (clipped to `[0.5, 2.0]`).

---

## 3. Final Feature Set (`8` Features)
Pruning down to a compact, low-collinearity core (`LEAN_8_COLS` in `features.py`):

| Feature | Description |
|---|---|
| `prob_vix` | Option-implied barrier hit probability: `min(1, 4 * Phi(-0.02 / (vix / 100 / sqrt(252))))` |
| `vix_zscore_smooth` | Stock implied volatility z-score relative to the cross-market F&O baseline |
| `vix_ratio_1m` | Short-term volatility term ratio (`vix / vix_1m`) |
| `prev_range_pct` | Prior session high-low range relative to close (`(phi - plo) / pclose`) |
| `yf_q75_40` | Trailing `40`-day `75th` percentile realized intraday max-move |
| `yf_prob_gk5` | Implied barrier hit probability from `5`-day Garman–Klass realized volatility |
| `indiavix` | Prior NSE session India VIX close (market-wide volatility regime anchor) |
| `log_vol_ratio` | Log relative prior-day turnover vs. 20-day median (`log1p(pvolume) - log1p(mddv_20)`) |

---

## 4. Model Architecture & Training-Only Tuning (`train_model.py`, `predict.py`)
- **Regime Sample Weighting:** Trained across all `97` training dates with `0.3x` sample weight on the March–April high-volatility period (`date < 20260501`) and `1.0x` on May–October, preventing the March–April shock from dominating calm-regime calibration.
- **Model Blend (`50% / 50%`):**
  1. `Ridge(alpha=150.0)` with `SimpleImputer(strategy="median")` + `StandardScaler`, predicting `log(clip(max_move_pct, 0.05, 25.0))` and converted to `P(move > 2%)` via `Phi((mu_hat - log 2) / sigma_resid)`.
  2. `LogisticRegression(C=0.03)` with `SimpleImputer(strategy="median")` + `StandardScaler`, directly predicting `P(moved = True)`.
- **Threshold Selection (`0.56`, no test labels used):** Hyperparameters and the `0.56` probability cutoff were chosen strictly on the training data using an expanding-window chronological walk-forward (`27`-date March–April burn-in followed by `5` chronological `14`-date blocks across May–October, `70` out-of-fold dates) plus `5`-fold `StratifiedGroupKFold` grouped by `date`. Threshold `0.56` targets an `~8%` flag rate (`7.7%` actual) on the May–October walk-forward without overfitting to peak-volatility months.
- **Inference & Packaging:** Learned medians, scaler parameters, coefficients, and threshold are serialized cleanly in JSON (`model_params.json`) with zero tree/pickle runtime dependencies (`~1s` per date in `predict.py`).

---

## 5. What We Tried That Did Not Work
- **Wide collinear feature sets (`50+` stock/sector/peer features):** Overfit across the limited number of independent trading days (`97` dates) and generalized worse out-of-fold than the `8`-feature core.
- **Tree ensembles & nested calibration:** `LightGBM`, `HistGradientBoosting`, `RandomForest`, `ExtraTrees`, and nested Platt/isotonic calibration either added variance or shrank per-fold training data compared to heavily regularized linear models (`Ridge` + `LogisticRegression`).
- **US overnight macro features (`^VIX`, `^IXIC`):** Adding US market signals degraded walk-forward ranking stability across the March–October regime shift.
- **Dropping masked training dates or hard regime splitting:** Discarding masked training rows or fitting separate models per volatility regime reduced effective sample size and hurt validation accuracy relative to unified training with causal imputation.

---

## 6. Verification (`evaluator/run_evaluation.py`)
- **Practice (`97` training dates, `4,850` rows):** `Precision = 0.6869`, `Recall = 0.3692`, `Score = 0.7519`, **PASS** (`0` failed dates).
- **Grading (`41` test dates, `2,050` rows):** `Precision = 0.6019`, `Recall = 0.3513`, `Accuracy = 0.6966`, `Score = 0.7147`, **PASS** (`0` failed dates).
