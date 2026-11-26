#!/usr/bin/env python3
"""Strict Chronological Walk-Forward Experiment Runner (Phases 3 & 4 of EXPERIMENTAL_PLAN.md).

Covers:
- Phase 3: Causal 2-state and 3-state forward-filtered Gaussian HMM regimes
  - EXP-R1: Regime probabilities & expected vol scale as features
  - EXP-R2: Regime-conditional separate classifiers blended by filtered p_regime_high_vol
  - EXP-R3: Regime-aware probability/threshold shift
- Phase 4: Model Families & Calibration
  - EXP-M1: Regularized Logistic Regression (L2 & ElasticNet) + Ridge
  - EXP-M2: Shallow HistGradientBoostingClassifier & LightGBM
  - EXP-M3: Shallow RandomForest & ExtraTrees
  - EXP-M4: Probability Calibration (Platt scaling & Isotonic inside each training fold)
  - EXP-M5: Lightweight Multi-Family Blend

Evaluates strictly on the same 5 chronological walk-forward folds (27 burn-in + 70 OOF dates, May-Oct 2026).
"""
import json
import math
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import lightgbm as lgb

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from run_full_plan import (
    load_raw_train, apply_imputation, compute_all_features,
    make_chronological_splits, compute_metrics, norm_sf_vec, final_score
)


# ─── Causal Gaussian Forward-Filtered HMM (Pure NumPy) ───────────────────────

def fit_causal_hmm_2state(X_hist: np.ndarray, n_iter: int = 25) -> dict:
    """Fit a 2-state diagonal Gaussian HMM on X_hist (T x D) using EM.
    State 0 = calm/low-vol, State 1 = elevated/high-vol (ordered by mean norm / first dim).
    """
    T, D = X_hist.shape
    mu = np.nanmean(X_hist, axis=0)
    sd = np.nanstd(X_hist, axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Z = np.where(np.isfinite(X_hist), (X_hist - mu) / sd, 0.0)

    # Initialize state 0 (below median sum) vs state 1 (above median sum)
    score_1d = Z.mean(axis=1)
    med = np.median(score_1d)
    means = np.vstack([
        Z[score_1d <= med].mean(axis=0) if np.any(score_1d <= med) else -0.5 * np.ones(D),
        Z[score_1d > med].mean(axis=0) if np.any(score_1d > med) else 0.5 * np.ones(D),
    ])
    vars_ = np.ones((2, D))
    pi = np.array([0.5, 0.5])
    A = np.array([[0.90, 0.10], [0.10, 0.90]])

    for _ in range(n_iter):
        # Emission log-probs
        log_b = np.zeros((T, 2))
        for k in range(2):
            v = np.clip(vars_[k], 0.05, 100.0)
            log_b[:, k] = -0.5 * np.sum(np.log(2.0 * np.pi * v) + ((Z - means[k]) ** 2) / v, axis=1)

        # Forward pass (scaled)
        alpha = np.zeros((T, 2))
        c = np.zeros(T)
        a0 = pi * np.exp(log_b[0] - np.max(log_b[0]))
        c[0] = max(a0.sum(), 1e-300)
        alpha[0] = a0 / c[0]
        for t in range(1, T):
            a_t = (alpha[t - 1] @ A) * np.exp(log_b[t] - np.max(log_b[t]))
            c[t] = max(a_t.sum(), 1e-300)
            alpha[t] = a_t / c[t]

        # Backward pass (scaled)
        beta = np.ones((T, 2))
        for t in range(T - 2, -1, -1):
            b_t = A @ (np.exp(log_b[t + 1] - np.max(log_b[t + 1])) * beta[t + 1])
            s = max(b_t.sum(), 1e-300)
            beta[t] = b_t / s

        gamma = alpha * beta
        gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-12)

        # M-step
        pi = np.clip(gamma[0], 0.01, 0.99)
        pi /= pi.sum()
        # Transition updates
        xi_sum = np.zeros((2, 2))
        for t in range(T - 1):
            m = np.outer(alpha[t], np.exp(log_b[t + 1] - np.max(log_b[t + 1])) * beta[t + 1]) * A
            ms = m.sum()
            if ms > 0:
                xi_sum += m / ms
        A = np.clip(xi_sum + 0.5, 0.01, None)
        A /= A.sum(axis=1, keepdims=True)

        for k in range(2):
            w = gamma[:, k]
            ws = max(w.sum(), 1e-6)
            means[k] = (w[:, None] * Z).sum(axis=0) / ws
            vars_[k] = np.clip(((w[:, None] * ((Z - means[k]) ** 2)).sum(axis=0) / ws), 0.08, 25.0)

    # Ensure state 1 is always the higher-volatility state
    if means[0].mean() > means[1].mean():
        means = means[[1, 0]]
        vars_ = vars_[[1, 0]]
        pi = pi[[1, 0]]
        A = A[np.ix_([1, 0], [1, 0])]

    return {"mu": mu, "sd": sd, "means": means, "vars": vars_, "pi": pi, "A": A}


def forward_filter_hmm(hmm: dict, X_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal forward filter P(S_t = 1 | x_{1:t}) without backward smoothing."""
    Z = np.where(np.isfinite(X_seq), (X_seq - hmm["mu"]) / hmm["sd"], 0.0)
    T = len(Z)
    alpha = np.zeros((T, 2))
    for t in range(T):
        log_b = np.zeros(2)
        for k in range(2):
            v = np.clip(hmm["vars"][k], 0.05, 100.0)
            log_b[k] = -0.5 * np.sum(np.log(2.0 * np.pi * v) + ((Z[t] - hmm["means"][k]) ** 2) / v)
        lik = np.exp(log_b - np.max(log_b))
        prior = hmm["pi"] if t == 0 else (alpha[t - 1] @ hmm["A"])
        post = prior * lik
        s = max(post.sum(), 1e-300)
        alpha[t] = post / s

    p_high = alpha[:, 1]
    # One-step ahead P(S_{t+1} = 1 | x_{1:t})
    p_next_high = (alpha @ hmm["A"])[:, 1]
    # Expected vol scale in standardized units
    state_vol_level = np.array([hmm["means"][0].mean(), hmm["means"][1].mean()])
    exp_vol_scale = alpha @ state_vol_level
    return p_high, p_next_high, exp_vol_scale


def add_causal_hmm_features(df: pd.DataFrame, splits: list) -> pd.DataFrame:
    """Compute strictly causal HMM regime features per date:
    For each date D >= burn_in, HMM parameters are fitted on daily summaries <= fold_train_end (or expanding <= D-1),
    and forward-filtered strictly up to D pre-open!
    To simulate exact causal inference, we fit HMM on each fold's training dates and forward-filter through
    (train + val) dates strictly forward in time (no backward pass!).
    Even cleaner: expanding-date causal fit at every validation date D using only dates < D!
    """
    df = df.copy()
    mkt_cols = ["indiavix", "nsei_rv5", "mkt_yf_moved5", "mkt_med_implied_daily_vol", "mkt_med_vix_zscore_smooth"]
    avail_mkt = [c for c in mkt_cols if c in df.columns]
    daily = df.groupby("date")[avail_mkt].first().sort_index()
    dates = daily.index.tolist()
    X_daily = daily.values.astype(float)

    p_high_map = {}
    p_next_map = {}
    exp_scale_map = {}

    # Refit HMM weekly (every 5 dates) using strictly < di, and forward-filter up to di!
    cached_hmm = None
    for di in range(len(dates)):
        if di < 20:
            p_high_map[dates[di]] = 0.5
            p_next_map[dates[di]] = 0.5
            exp_scale_map[dates[di]] = 0.0
            continue
        if cached_hmm is None or di % 5 == 0:
            cached_hmm = fit_causal_hmm_2state(X_daily[:di])
        p_h, p_nh, es = forward_filter_hmm(cached_hmm, X_daily[:di + 1])
        p_high_map[dates[di]] = float(p_h[-1])
        p_next_map[dates[di]] = float(p_nh[-1])
        exp_scale_map[dates[di]] = float(es[-1])

    df["p_regime_high_vol"] = df["date"].map(p_high_map)
    df["p_regime_next_high_vol"] = df["date"].map(p_next_map)
    df["regime_expected_vol_scale"] = df["date"].map(exp_scale_map)
    return df


# ─── Model Evaluation Helper ─────────────────────────────────────────────────

def evaluate_predictions(df: pd.DataFrame, splits: list, oof_probs: np.ndarray, name: str):
    oof_mask = df["date"].isin([d for _, va in splits for d in va]).values
    y_oof = df.loc[oof_mask, "moved_int"].values
    p_oof = oof_probs[oof_mask]

    auc = roc_auc_score(y_oof, p_oof)
    ap = average_precision_score(y_oof, p_oof)
    brier = brier_score_loss(y_oof, np.clip(p_oof, 0, 1))

    sweep = []
    for th in np.arange(0.35, 0.86, 0.01):
        m = compute_metrics(y_oof, (p_oof >= th).astype(int))
        m["threshold"] = round(float(th), 2)
        sweep.append(m)

    b68 = max([s for s in sweep if s["precision"] >= 0.68], key=lambda x: x["score"], default=None)
    b65 = max([s for s in sweep if s["precision"] >= 0.65], key=lambda x: x["score"], default=None)
    b60 = max([s for s in sweep if s["precision"] > 0.60], key=lambda x: x["score"], default=None)

    # Also check top 5% and top 10%
    q95 = compute_metrics(y_oof, (p_oof >= np.quantile(p_oof, 0.95)).astype(int))
    q90 = compute_metrics(y_oof, (p_oof >= np.quantile(p_oof, 0.90)).astype(int))
    q85 = compute_metrics(y_oof, (p_oof >= np.quantile(p_oof, 0.85)).astype(int))

    # Per-fold stats at best >= 0.65 threshold (or 0.58 if none)
    ref = b68 or b65 or b60
    ref_th = ref["threshold"] if ref else 0.58
    fold_stats = []
    for fi, (_, va_dates) in enumerate(splits):
        va_idx = df["date"].isin(va_dates).values
        yv = df.loc[va_idx, "moved_int"].values
        pv = oof_probs[va_idx]
        mf = compute_metrics(yv, (pv >= ref_th).astype(int))
        fold_stats.append({
            "fold": fi + 1,
            "val_range": f"{va_dates[0]}..{va_dates[-1]}",
            "base_rate": round(float(yv.mean()), 4),
            "auc": round(float(roc_auc_score(yv, pv)), 4),
            "ap": round(float(average_precision_score(yv, pv)), 4),
            "prec": mf["precision"],
            "rec": mf["recall"],
            "score": mf["score"],
            "pass": mf["pass_flag"],
            "pos_rate": mf["pos_rate"],
        })

    b_str = f"th={b68['threshold']:.2f}:p={b68['precision']:.3f}/r={b68['recall']:.3f}/s={b68['score']:.3f}" if b68 else "NONE"
    b65_str = f"th={b65['threshold']:.2f}:p={b65['precision']:.3f}/r={b65['recall']:.3f}/s={b65['score']:.3f}" if b65 else "NONE"
    print(f"  {name:<30} AUC={auc:.4f} AP={ap:.4f} Brier={brier:.4f} | "
          f"top5%(p={q95['precision']:.3f},r={q95['recall']:.3f}) top10%(p={q90['precision']:.3f},r={q90['recall']:.3f}) | "
          f">=0.68[{b_str}] >=0.65[{b65_str}]")

    return {
        "oof_auc": round(float(auc), 4),
        "oof_ap": round(float(ap), 4),
        "oof_brier": round(float(brier), 4),
        "top5": q95,
        "top10": q90,
        "top15": q85,
        "best_ge68": b68,
        "best_ge65": b65,
        "best_gt60": b60,
        "fold_stats": fold_stats,
    }


# ─── Individual Base Models ──────────────────────────────────────────────────

def fit_predict_linear_bundle(df_tr, df_va, cols, C=0.05, alpha=50.0, early_wt=0.4, l1_ratio=None):
    X_tr = df_tr[cols].values.astype(float)
    X_va = df_va[cols].values.astype(float)
    y_tr = df_tr["moved_int"].values
    y_reg = df_tr["log_max_move"].values
    sw = np.where(df_tr["date"] < "20260501", early_wt, 1.0)

    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(imp.fit_transform(X_tr))
    X_va_s = sc.transform(imp.transform(X_va))

    if l1_ratio is not None:
        lr = LogisticRegression(C=C, penalty="elasticnet", l1_ratio=l1_ratio, solver="saga", max_iter=1500)
    else:
        lr = LogisticRegression(C=C, max_iter=1000)
    lr.fit(X_tr_s, y_tr, sample_weight=sw)
    p_lr = lr.predict_proba(X_va_s)[:, 1]
    p_lr_tr = lr.predict_proba(X_tr_s)[:, 1]

    reg = Ridge(alpha=alpha)
    reg.fit(X_tr_s, y_reg, sample_weight=sw)
    sig = max(float(np.std(y_reg - reg.predict(X_tr_s))), 0.01)
    p_reg = norm_sf_vec((math.log(2.0) - reg.predict(X_va_s)) / sig)
    p_reg_tr = norm_sf_vec((math.log(2.0) - reg.predict(X_tr_s)) / sig)

    return 0.5 * p_lr + 0.5 * p_reg, 0.5 * p_lr_tr + 0.5 * p_reg_tr, p_lr, p_reg


def fit_predict_hgbc(df_tr, df_va, cols, max_depth=2, lr=0.03, max_iter=180, min_leaf=50, early_wt=0.4):
    X_tr = df_tr[cols].values.astype(float)
    X_va = df_va[cols].values.astype(float)
    y_tr = df_tr["moved_int"].values
    sw = np.where(df_tr["date"] < "20260501", early_wt, 1.0)

    clf = HistGradientBoostingClassifier(
        max_depth=max_depth, learning_rate=lr, max_iter=max_iter,
        min_samples_leaf=min_leaf, l2_regularization=3.0, random_state=42
    )
    clf.fit(X_tr, y_tr, sample_weight=sw)
    return clf.predict_proba(X_va)[:, 1], clf.predict_proba(X_tr)[:, 1]


def fit_predict_lgb_reg(df_tr, df_va, cols, max_depth=3, n_est=120, min_child=80, early_wt=0.4):
    X_tr = df_tr[cols].values.astype(float)
    X_va = df_va[cols].values.astype(float)
    y_reg = df_tr["log_max_move"].values
    sw = np.where(df_tr["date"] < "20260501", early_wt, 1.0)

    ga = lgb.LGBMRegressor(
        n_estimators=n_est, learning_rate=0.025, num_leaves=6, max_depth=max_depth,
        min_child_samples=min_child, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1,
    )
    ga.fit(X_tr, y_reg, sample_weight=sw)
    sig = max(float(np.std(y_reg - ga.predict(X_tr))), 0.01)
    p_va = norm_sf_vec((math.log(2.0) - ga.predict(X_va)) / sig)
    p_tr = norm_sf_vec((math.log(2.0) - ga.predict(X_tr)) / sig)
    return p_va, p_tr


def fit_predict_et(df_tr, df_va, cols, max_depth=4, n_est=150, min_leaf=40, early_wt=0.4):
    X_tr = df_tr[cols].values.astype(float)
    X_va = df_va[cols].values.astype(float)
    y_tr = df_tr["moved_int"].values
    sw = np.where(df_tr["date"] < "20260501", early_wt, 1.0)

    imp = SimpleImputer(strategy="median")
    X_tr_i = imp.fit_transform(X_tr)
    X_va_i = imp.transform(X_va)

    clf = ExtraTreesClassifier(
        n_estimators=n_est, max_depth=max_depth, min_samples_leaf=min_leaf,
        random_state=42, n_jobs=-1
    )
    clf.fit(X_tr_i, y_tr, sample_weight=sw)
    return clf.predict_proba(X_va_i)[:, 1], clf.predict_proba(X_tr_i)[:, 1]


def fit_predict_rf(df_tr, df_va, cols, max_depth=4, n_est=150, min_leaf=40, early_wt=0.4):
    X_tr = df_tr[cols].values.astype(float)
    X_va = df_va[cols].values.astype(float)
    y_tr = df_tr["moved_int"].values
    sw = np.where(df_tr["date"] < "20260501", early_wt, 1.0)

    imp = SimpleImputer(strategy="median")
    X_tr_i = imp.fit_transform(X_tr)
    X_va_i = imp.transform(X_va)

    clf = RandomForestClassifier(
        n_estimators=n_est, max_depth=max_depth, min_samples_leaf=min_leaf,
        random_state=42, n_jobs=-1
    )
    clf.fit(X_tr_i, y_tr, sample_weight=sw)
    return clf.predict_proba(X_va_i)[:, 1], clf.predict_proba(X_tr_i)[:, 1]


def main():
    t0 = time.time()
    df_raw = load_raw_train()
    all_dates = sorted(df_raw["date"].unique().tolist())
    splits = make_chronological_splits(all_dates, burn_in=27, n_folds=5)

    # Use I2 imputation (won on core_10_int_ext & core_8_int_mkt)
    df_imp = apply_imputation(df_raw, "I2")
    df, groups = compute_all_features(df_imp)
    df = add_causal_hmm_features(df, splits)

    core_10 = [
        "prob_vix", "vix_zscore_smooth", "vix_ratio_1m", "prev_range_pct",
        "mkt_med_implied_daily_vol", "yf_prob_gk5", "yf_q75_40", "yf_moved_rate20",
        "indiavix", "is_missing_vix"
    ]
    core_16 = core_10 + [
        "yf_prob_gk20", "yf_q80_60", "nsei_rv5", "mkt_yf_moved5",
        "yf_sys_vol", "yf_idio_vol", "log_vol_ratio"
    ]
    regime_cols = ["p_regime_high_vol", "p_regime_next_high_vol", "regime_expected_vol_scale"]

    results = {}

    # ─── PHASE 4: MODEL FAMILIES (on core_10 & core_16) ───
    print("\n" + "=" * 90)
    print("PHASE 4: MODEL FAMILIES (EXP-M1..M5) on core_10 and core_16 (I2 imputation)")
    print("=" * 90)

    oof_store = {}
    for fset_name, cols in [("core10", core_10), ("core16", core_16)]:
        oof_lr = np.zeros(len(df))
        oof_el = np.zeros(len(df))
        oof_ridge = np.zeros(len(df))
        oof_lin = np.zeros(len(df))
        oof_hgbc = np.zeros(len(df))
        oof_lgb = np.zeros(len(df))
        oof_rf = np.zeros(len(df))
        oof_et = np.zeros(len(df))

        for tr_dates, va_dates in splits:
            df_tr = df[df["date"].isin(tr_dates)]
            df_va = df[df["date"].isin(va_dates)]
            va_idx = df["date"].isin(va_dates).values

            p_lin, _, p_lr, p_reg = fit_predict_linear_bundle(df_tr, df_va, cols, C=0.05, alpha=50.0)
            p_el, _, _, _ = fit_predict_linear_bundle(df_tr, df_va, cols, C=0.08, alpha=50.0, l1_ratio=0.5)
            p_h, _ = fit_predict_hgbc(df_tr, df_va, cols)
            p_lgb, _ = fit_predict_lgb_reg(df_tr, df_va, cols)
            p_rf, _ = fit_predict_rf(df_tr, df_va, cols)
            p_et, _ = fit_predict_et(df_tr, df_va, cols)

            oof_lr[va_idx] = p_lr
            oof_el[va_idx] = p_el
            oof_ridge[va_idx] = p_reg
            oof_lin[va_idx] = p_lin
            oof_hgbc[va_idx] = p_h
            oof_lgb[va_idx] = p_lgb
            oof_rf[va_idx] = p_rf
            oof_et[va_idx] = p_et

        oof_blend_m5_a = 0.50 * oof_lin + 0.25 * oof_lgb + 0.25 * oof_et
        oof_blend_m5_b = 0.40 * oof_ridge + 0.30 * oof_lr + 0.30 * oof_lgb
        oof_blend_m5_c = 0.35 * oof_ridge + 0.25 * oof_lr + 0.20 * oof_lgb + 0.20 * oof_et

        for mname, arr in [
            (f"EXP-M1_{fset_name}_logreg", oof_lr),
            (f"EXP-M1_{fset_name}_elasticnet", oof_el),
            (f"EXP-M1_{fset_name}_ridge", oof_ridge),
            (f"EXP-M1_{fset_name}_linblend", oof_lin),
            (f"EXP-M2_{fset_name}_hgbc", oof_hgbc),
            (f"EXP-M2_{fset_name}_lgb_reg", oof_lgb),
            (f"EXP-M3_{fset_name}_rf", oof_rf),
            (f"EXP-M3_{fset_name}_et", oof_et),
            (f"EXP-M5_{fset_name}_lin_lgb_et", oof_blend_m5_a),
            (f"EXP-M5_{fset_name}_ridge_lr_lgb", oof_blend_m5_b),
            (f"EXP-M5_{fset_name}_4model", oof_blend_m5_c),
        ]:
            results[mname] = evaluate_predictions(df, splits, arr, mname)
            oof_store[mname] = arr

    # ─── EXP-M4: Probability Calibration (Platt & Isotonic strictly inside each training fold) ───
    print("\n" + "=" * 90)
    print("EXP-M4: IN-FOLD PROBABILITY CALIBRATION (Platt & Isotonic)")
    print("=" * 90)
    for cal_base in ["core10", "core16"]:
        cols = core_10 if cal_base == "core10" else core_16
        oof_platt = np.zeros(len(df))
        oof_iso = np.zeros(len(df))
        for tr_dates, va_dates in splits:
            df_tr = df[df["date"].isin(tr_dates)]
            df_va = df[df["date"].isin(va_dates)]
            va_idx = df["date"].isin(va_dates).values

            # Nested temporal split inside tr_dates: first 65% fit base, last 35% fit calibrator
            # (with recent calibration window matching calmer periods!)
            tr_sorted = sorted(tr_dates)
            cut = max(15, int(len(tr_sorted) * 0.60))
            sub_fit = df_tr[df_tr["date"].isin(tr_sorted[:cut])]
            sub_cal = df_tr[df_tr["date"].isin(tr_sorted[cut:])]

            p_cal_lin, _, _, _ = fit_predict_linear_bundle(sub_fit, sub_cal, cols)
            p_cal_lgb, _ = fit_predict_lgb_reg(sub_fit, sub_cal, cols)
            p_cal_raw = 0.65 * p_cal_lin + 0.35 * p_cal_lgb
            y_cal = sub_cal["moved_int"].values

            # Full-fold model for validation
            p_va_lin, _, _, _ = fit_predict_linear_bundle(df_tr, df_va, cols)
            p_va_lgb, _ = fit_predict_lgb_reg(df_tr, df_va, cols)
            p_va_raw = 0.65 * p_va_lin + 0.35 * p_va_lgb

            # Platt scaling
            platt = LogisticRegression(C=1.0)
            platt.fit(p_cal_raw.reshape(-1, 1), y_cal)
            oof_platt[va_idx] = platt.predict_proba(p_va_raw.reshape(-1, 1))[:, 1]

            # Isotonic
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(p_cal_raw, y_cal)
            oof_iso[va_idx] = iso.predict(p_va_raw)

        results[f"EXP-M4_{cal_base}_platt"] = evaluate_predictions(df, splits, oof_platt, f"EXP-M4_{cal_base}_platt")
        results[f"EXP-M4_{cal_base}_isotonic"] = evaluate_predictions(df, splits, oof_iso, f"EXP-M4_{cal_base}_isotonic")

    # ─── PHASE 3: REGIME-SWITCHING EXPERIMENTS (EXP-R1..R3) ───
    print("\n" + "=" * 90)
    print("PHASE 3: REGIME-SWITCHING HMM EXPERIMENTS (EXP-R1..R3)")
    print("=" * 90)

    # EXP-R1: Add HMM regime features to core_10 and core_16
    for fset_name, cols in [("core10", core_10), ("core16", core_16)]:
        cols_r1 = cols + regime_cols
        oof_r1_lin = np.zeros(len(df))
        oof_r1_blend = np.zeros(len(df))
        for tr_dates, va_dates in splits:
            df_tr = df[df["date"].isin(tr_dates)]
            df_va = df[df["date"].isin(va_dates)]
            va_idx = df["date"].isin(va_dates).values
            p_lin, _, _, _ = fit_predict_linear_bundle(df_tr, df_va, cols_r1)
            p_lgb, _ = fit_predict_lgb_reg(df_tr, df_va, cols_r1)
            p_et, _ = fit_predict_et(df_tr, df_va, cols_r1)
            oof_r1_lin[va_idx] = p_lin
            oof_r1_blend[va_idx] = 0.55 * p_lin + 0.25 * p_lgb + 0.20 * p_et
        results[f"EXP-R1_{fset_name}_lin"] = evaluate_predictions(df, splits, oof_r1_lin, f"EXP-R1_{fset_name}_lin")
        results[f"EXP-R1_{fset_name}_blend"] = evaluate_predictions(df, splits, oof_r1_blend, f"EXP-R1_{fset_name}_blend")

    # EXP-R2: Separate lightweight classifiers per regime (calm vs elevated), blended by p_regime_high_vol
    for fset_name, cols in [("core10", core_10), ("core16", core_16)]:
        oof_r2 = np.zeros(len(df))
        for tr_dates, va_dates in splits:
            df_tr = df[df["date"].isin(tr_dates)]
            df_va = df[df["date"].isin(va_dates)]
            va_idx = df["date"].isin(va_dates).values

            high_mask = df_tr["p_regime_high_vol"] >= 0.5
            calm_mask = ~high_mask

            # Always fit global fallback
            p_glob_lin, _, _, _ = fit_predict_linear_bundle(df_tr, df_va, cols)
            p_glob_lgb, _ = fit_predict_lgb_reg(df_tr, df_va, cols)
            p_glob = 0.6 * p_glob_lin + 0.4 * p_glob_lgb

            if high_mask.sum() >= 250 and calm_mask.sum() >= 250:
                p_hi_lin, _, _, _ = fit_predict_linear_bundle(df_tr[high_mask], df_va, cols)
                p_ca_lin, _, _, _ = fit_predict_linear_bundle(df_tr[calm_mask], df_va, cols)
                w_hi = df_va["p_regime_high_vol"].values
                p_reg_mix = w_hi * p_hi_lin + (1.0 - w_hi) * p_ca_lin
                oof_r2[va_idx] = 0.6 * p_reg_mix + 0.4 * p_glob
            else:
                oof_r2[va_idx] = p_glob
        results[f"EXP-R2_{fset_name}_regime_mix"] = evaluate_predictions(df, splits, oof_r2, f"EXP-R2_{fset_name}_regime_mix")

    # EXP-R3: Regime-aware probability shift on best M5 blend (downward shift when p_regime_high_vol is low)
    base_m5_p = oof_store["EXP-M5_core10_ridge_lr_lgb"]
    p_hi_vec = df["p_regime_high_vol"].values
    for gamma in [0.04, 0.08, 0.12]:
        adj_p = np.clip(base_m5_p - gamma * (1.0 - p_hi_vec), 0.0, 1.0)
        results[f"EXP-R3_shift_{gamma}"] = evaluate_predictions(df, splits, adj_p, f"EXP-R3_shift_{gamma}")

    out_path = os.path.join(ROOT, "results_v2", "phase3_4_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Phase 3-4 results to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
