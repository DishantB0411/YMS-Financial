#!/usr/bin/env python3
"""Practical improvement experiments using the same validation scheme as the baseline
(StratifiedGroupKFold by date) but testing:
1. New feature groups (A, B, C, D)
2. HGBC model component (NaN-native, no A/B split needed)
3. Threshold tuning on calm-regime subsets
4. Different ensemble blends

This avoids the noisy early-fold problem of strict walk-forward while maintaining
no-leakage guarantees (all 50 stocks on each date stay together in one fold).
"""
import glob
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
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from features import ALL_COLS, EXT_COLS, INT_COLS, build_features


# ─── Scoring ─────────────────────────────────────────────────────────────────

def final_score(prec, rec):
    if prec <= 0 or rec <= 0:
        return 0.0
    return math.sqrt(1.0 / (0.75 / prec + 0.25 / rec))

def compute_metrics(y_true, y_pred):
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(prec, 4), "recall": round(rec, 4),
        "score": round(final_score(prec, rec), 4),
        "pass_flag": prec > 0.60,
        "pos_rate": round((tp + fp) / n, 4) if n > 0 else 0.0,
        "base_rate": round((tp + fn) / n, 4) if n > 0 else 0.0, "n": n,
    }

def norm_sf_vec(z):
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    return np.array([0.5 * math.erfc(float(val) * inv_sqrt2) for val in z], dtype=float)


# ─── Feature Groups ──────────────────────────────────────────────────────────

def build_new_features(df):
    """Build all new feature groups A–D on top of existing features."""
    sqrt252 = math.sqrt(252.0)
    df = df.copy()
    
    # Group A: Implied Vol Physics
    df["implied_daily_vol"] = df["vix"] / 100.0 / sqrt252
    df["vol_to_2pct_ratio"] = df["implied_daily_vol"] / 2.0
    df["vol_log_ratio_2pct"] = np.log((df["implied_daily_vol"].clip(lower=1e-6)) / 2.0)
    df["vix_zscore_diff"] = df["vix_zscore_raw"] - df["vix_zscore_smooth"]
    df["vix_zscore_abs"] = df["vix_zscore_smooth"].abs()
    
    # Group B: Term Structure
    df["vix_ratio_1m_new"] = df["vix"] / df["vix_1m"].clip(lower=1e-6)
    df["vix_ratio_3m_new"] = df["vix"] / df["vix_3m"].clip(lower=1e-6)
    df["vix_1m_to_3m"] = df["vix_1m"] / df["vix_3m"].clip(lower=1e-6)
    df["vix_diff_1m"] = df["vix"] - df["vix_1m"]
    
    # Group C: Prior-Day Range & Liquidity
    df["prev_range_pct"] = np.where(
        (df["pclose"] > 0) & df["phi"].notna() & df["plo"].notna(),
        (df["phi"] - df["plo"]) / df["pclose"], np.nan,
    )
    df["prev_up_wick_pct"] = np.where(
        (df["pclose"] > 0) & df["phi"].notna(),
        (df["phi"] - df["pclose"]) / df["pclose"], np.nan,
    )
    df["prev_down_wick_pct"] = np.where(
        (df["pclose"] > 0) & df["plo"].notna(),
        (df["pclose"] - df["plo"]) / df["pclose"], np.nan,
    )
    df["rel_volume_20d"] = np.where(
        (df["mddv_20"] > 0) & df["pvolume"].notna(),
        df["pvolume"] / df["mddv_20"], np.nan,
    )
    df["log_mddv_20"] = np.log(df["mddv_20"].clip(lower=1.0))
    
    # Group D: Cross-sectional
    for feat in ["implied_daily_vol", "vix_zscore_smooth"]:
        if feat in df.columns:
            mkt_med = df.groupby("date")[feat].transform("median")
            df[f"mkt_med_{feat}"] = mkt_med
            df[f"stock_minus_mkt_{feat}"] = df[feat] - mkt_med
            df[f"stock_ratio_mkt_{feat}"] = np.where(mkt_med.abs() > 1e-6, df[feat] / mkt_med, np.nan)
    
    if "implied_daily_vol" in df.columns:
        df["mkt_high_vol_share"] = df.groupby("date")["implied_daily_vol"].transform(
            lambda x: (x > 2.0).mean() if x.notna().sum() >= 5 else np.nan
        )
    
    return df


NEW_FEATURE_COLS = [
    # Group A
    "implied_daily_vol", "vol_to_2pct_ratio", "vol_log_ratio_2pct",
    "vix_zscore_diff", "vix_zscore_abs",
    # Group B
    "vix_ratio_1m_new", "vix_ratio_3m_new", "vix_1m_to_3m", "vix_diff_1m",
    # Group C
    "prev_range_pct", "prev_up_wick_pct", "prev_down_wick_pct",
    "rel_volume_20d", "log_mddv_20",
    # Group D (cross-sectional)
    "mkt_med_implied_daily_vol", "stock_minus_mkt_implied_daily_vol",
    "stock_ratio_mkt_implied_daily_vol",
    "mkt_med_vix_zscore_smooth", "stock_minus_mkt_vix_zscore_smooth",
    "mkt_high_vol_share",
]


# ─── Data Loading ────────────────────────────────────────────────────────────

def load_data():
    labels = pd.read_csv(os.path.join(ROOT, "data", "train_labels.csv"), dtype={"date": str})
    labels["moved_int"] = labels["moved"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    labels["log_max_move"] = np.log(np.clip(labels["max_move_pct"].values, 0.05, 25.0))
    
    info_files = sorted(glob.glob(os.path.join(ROOT, "data", "historical_info", "*_n50.info.csv")))
    info = pd.concat([pd.read_csv(p, dtype={"date": str, "vix_asof": str}) for p in info_files], ignore_index=True)
    
    user_path = os.path.join(ROOT, "user_historical_info.csv")
    user_df = pd.read_csv(user_path, dtype={"date": str}) if os.path.exists(user_path) else None
    
    feat_df = build_features(info, user_df)
    df = labels.merge(feat_df, on=["date", "name"], how="inner").sort_values(["date", "name"]).reset_index(drop=True)
    df = build_new_features(df)
    return df


# ─── CV & Threshold ──────────────────────────────────────────────────────────

def run_cv(df, feature_cols, model_fn, n_splits=5, **model_kwargs):
    """Run StratifiedGroupKFold CV grouped by date and return OOF probabilities."""
    # Create monthly stratification variable
    df = df.copy()
    df["month"] = df["date"].str[:6]
    
    dates = df["date"].values
    y = df["moved_int"].values
    groups = dates
    
    # Stratify by monthly bucket of the date
    # (to ensure each fold has mix of early and late months)
    month_map = {d: i for i, d in enumerate(sorted(df["month"].unique()))}
    strat = np.array([month_map[m] for m in df["month"]])
    
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=False)
    
    oof_probs = np.full(len(df), np.nan)
    fold_results = []
    
    for fold_i, (train_idx, val_idx) in enumerate(cv.split(df, y, groups)):
        df_train = df.iloc[train_idx].reset_index(drop=True)
        df_val = df.iloc[val_idx].reset_index(drop=True)
        y_val = df_val["moved_int"].values
        
        probs = model_fn(df_train, df_val, feature_cols, **model_kwargs)
        oof_probs[val_idx] = probs
        
        # Record fold metrics at different thresholds
        fold_m = {}
        for th in [0.50, 0.55, 0.60, 0.62, 0.65, 0.70, 0.75]:
            m = compute_metrics(y_val, (probs >= th).astype(int))
            fold_m[f"th_{th}"] = m
        
        val_dates = sorted(df_val["date"].unique())
        fold_results.append({
            "fold": fold_i + 1,
            "train_n": len(train_idx),
            "val_n": len(val_idx),
            "train_dates": len(set(df_train["date"])),
            "val_dates": len(val_dates),
            "val_base_rate": round(y_val.mean(), 4),
            "val_date_range": f"{val_dates[0]}..{val_dates[-1]}",
            "metrics": fold_m,
        })
        
        m62 = fold_m["th_0.62"]
        print(f"  Fold {fold_i+1}: val_dates={len(val_dates)} base={y_val.mean():.3f} "
              f"@0.62: prec={m62['precision']:.3f} rec={m62['recall']:.3f} score={m62['score']:.3f} "
              f"{'✓' if m62['pass_flag'] else '✗'}")
    
    return oof_probs, fold_results


def threshold_analysis(y_true, probs, label=""):
    """Comprehensive threshold analysis."""
    results = {}
    for th in np.arange(0.35, 0.86, 0.01):
        m = compute_metrics(y_true, (probs >= th).astype(int))
        m["threshold"] = round(float(th), 3)
        results[f"{th:.3f}"] = m
    
    # Find best with precision >= 0.68
    qual = [m for m in results.values() if m["precision"] >= 0.68]
    if not qual:
        qual = [m for m in results.values() if m["precision"] >= 0.60]
    best = max(qual, key=lambda x: x["score"]) if qual else max(results.values(), key=lambda x: x["score"])
    
    print(f"  {label} Best th={best['threshold']:.3f}: prec={best['precision']:.3f} rec={best['recall']:.3f} score={best['score']:.3f}")
    
    # Key thresholds
    for th in [0.50, 0.55, 0.60, 0.62, 0.65, 0.70, 0.75]:
        m = results.get(f"{th:.3f}", {})
        if m:
            print(f"    @{th:.2f}: prec={m['precision']:.3f} rec={m['recall']:.3f} score={m['score']:.3f} "
                  f"pos_rate={m['pos_rate']:.3f} {'✓' if m['pass_flag'] else '✗'}")
    
    return best, results


# ─── Model Functions ─────────────────────────────────────────────────────────

def get_sw(df, cutoff="20260501", early_wt=0.4):
    return np.where(df["date"] < cutoff, early_wt, 1.0)


def model_baseline_ensemble(df_train, df_val, feature_cols, **kwargs):
    """Existing baseline ensemble (Model A + B)."""
    import lightgbm as lgb
    
    w_a = kwargs.get("w_a", 0.70)
    ext_cols = [c for c in EXT_COLS if c in feature_cols]
    all_cols = [c for c in feature_cols if c in df_val.columns]
    
    date_vix_na = df_train.groupby("date")["vix"].apply(lambda s: s.isna().mean())
    unmasked = set(date_vix_na[date_vix_na <= 0.5].index.tolist())
    um = df_train[df_train["date"].isin(unmasked)].reset_index(drop=True)
    
    sw_all = get_sw(df_train)
    sw_um = get_sw(um)
    
    # Model B
    X_b_tr = df_train[ext_cols].values.astype(float)
    X_b_v = df_val[ext_cols].values.astype(float)
    y_bin = df_train["moved_int"].values
    y_reg = df_train["log_max_move"].values
    
    rb = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=90.0))])
    rb.fit(X_b_tr, y_reg, reg__sample_weight=sw_all)
    sig_rb = max(float(np.std(y_reg - rb.predict(X_b_tr))), 0.01)
    p_rb = norm_sf_vec((math.log(2.0) - rb.predict(X_b_v)) / sig_rb)
    lrb = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("clf", LogisticRegression(C=0.03, max_iter=1000))])
    lrb.fit(X_b_tr, y_bin, clf__sample_weight=sw_all)
    p_lrb = lrb.predict_proba(X_b_v)[:, 1]
    p_b = 0.60 * p_rb + 0.40 * p_lrb
    
    has_vix = df_val["vix"].notna().values
    
    if len(um) >= 30 and has_vix.any():
        X_a_tr = um[all_cols].values.astype(float)
        X_a_v = df_val[all_cols].values.astype(float)
        y_um_bin = um["moved_int"].values
        y_um_reg = um["log_max_move"].values
        
        ra = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=90.0))])
        ra.fit(X_a_tr, y_um_reg, reg__sample_weight=sw_um)
        sig_ra = max(float(np.std(y_um_reg - ra.predict(X_a_tr))), 0.01)
        p_ra = norm_sf_vec((math.log(2.0) - ra.predict(X_a_v)) / sig_ra)
        
        lra = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                         ("clf", LogisticRegression(C=0.03, max_iter=1000))])
        lra.fit(X_a_tr, y_um_bin, clf__sample_weight=sw_um)
        p_lra = lra.predict_proba(X_a_v)[:, 1]
        
        try:
            ga = lgb.LGBMRegressor(
                n_estimators=150, learning_rate=0.025, num_leaves=6, max_depth=3,
                min_child_samples=90, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1,
            )
            ga.fit(X_a_tr, y_um_reg, sample_weight=sw_um)
            sig_ga = max(float(np.std(y_um_reg - ga.predict(X_a_tr))), 0.01)
            p_lgb = norm_sf_vec((math.log(2.0) - ga.predict(X_a_v)) / sig_ga)
        except Exception:
            p_lgb = np.full(len(df_val), 0.5)
        
        p_a = 0.35 * p_ra + 0.25 * p_lgb + 0.25 * p_lra + 0.15 * ((p_ra + p_lra) / 2)
        probs = np.where(has_vix, w_a * p_a + (1 - w_a) * p_b, p_b)
    else:
        probs = p_b
    
    return probs


def model_hgbc_enhanced(df_train, df_val, feature_cols, **kwargs):
    """HGBC that handles NaN natively — single model, no A/B split needed.
    Uses all features including new groups, with NaN treated as missing splits."""
    max_depth = kwargs.get("max_depth", 3)
    n_est = kwargs.get("n_estimators", 200)
    min_leaf = kwargs.get("min_samples_leaf", 30)
    lr = kwargs.get("learning_rate", 0.05)
    l2 = kwargs.get("l2_reg", 1.0)
    
    avail = [c for c in feature_cols if c in df_val.columns]
    X_tr = df_train[avail].values.astype(float)
    X_v = df_val[avail].values.astype(float)
    y_tr = df_train["moved_int"].values
    sw = get_sw(df_train)
    
    clf = HistGradientBoostingClassifier(
        max_depth=max_depth, learning_rate=lr, max_iter=n_est,
        min_samples_leaf=min_leaf, l2_regularization=l2,
        random_state=42,
    )
    clf.fit(X_tr, y_tr, sample_weight=sw)
    return clf.predict_proba(X_v)[:, 1]


def model_enhanced_ensemble(df_train, df_val, feature_cols, **kwargs):
    """Enhanced ensemble: existing baseline + HGBC with new features.
    
    Blends:
    - Original ensemble (Model A + B): 60%
    - HGBC on all features (NaN-native): 40%
    """
    w_hgbc = kwargs.get("w_hgbc", 0.40)
    
    p_base = model_baseline_ensemble(df_train, df_val, ALL_COLS, **kwargs)
    p_hgbc = model_hgbc_enhanced(df_train, df_val, feature_cols, **kwargs)
    
    return (1 - w_hgbc) * p_base + w_hgbc * p_hgbc


def model_ridge_hgbc_logreg(df_train, df_val, feature_cols, **kwargs):
    """Clean 3-component ensemble: Ridge(log_move) + HGBC + LogReg.
    Uses all features, HGBC handles NaN natively, Ridge/LogReg use imputed data."""
    avail = [c for c in feature_cols if c in df_val.columns]
    X_tr = df_train[avail].values.astype(float)
    X_v = df_val[avail].values.astype(float)
    y_bin = df_train["moved_int"].values
    y_reg = df_train["log_max_move"].values
    sw = get_sw(df_train)
    
    # Ridge regression -> probability
    pipe_r = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=90.0))])
    pipe_r.fit(X_tr, y_reg, reg__sample_weight=sw)
    sig_r = max(float(np.std(y_reg - pipe_r.predict(X_tr))), 0.01)
    p_ridge = norm_sf_vec((math.log(2.0) - pipe_r.predict(X_v)) / sig_r)
    
    # LogReg
    pipe_lr = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                         ("clf", LogisticRegression(C=0.03, max_iter=1000))])
    pipe_lr.fit(X_tr, y_bin, clf__sample_weight=sw)
    p_lr = pipe_lr.predict_proba(X_v)[:, 1]
    
    # HGBC (NaN-native)
    hgbc = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200,
        min_samples_leaf=30, l2_regularization=1.0, random_state=42,
    )
    hgbc.fit(X_tr, y_bin, sample_weight=sw)
    p_hgbc = hgbc.predict_proba(X_v)[:, 1]
    
    w_ridge = kwargs.get("w_ridge", 0.35)
    w_lr = kwargs.get("w_lr", 0.30)
    w_hgbc = kwargs.get("w_hgbc", 0.35)
    
    return w_ridge * p_ridge + w_lr * p_lr + w_hgbc * p_hgbc


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    df = load_data()
    print(f"Loaded {len(df)} rows, {df['date'].nunique()} dates")
    
    # Define experiments
    experiments = {
        "baseline_original_feats": {
            "desc": "Original baseline ensemble with ALL_COLS only",
            "fn": model_baseline_ensemble,
            "cols": ALL_COLS,
            "kwargs": {},
        },
        "baseline_plus_new_feats": {
            "desc": "Original baseline + new feature groups A-D",
            "fn": model_baseline_ensemble,
            "cols": ALL_COLS + [c for c in NEW_FEATURE_COLS if c not in ALL_COLS],
            "kwargs": {},
        },
        "hgbc_all_feats": {
            "desc": "HGBC on ALL features (NaN-native, no A/B split)",
            "fn": model_hgbc_enhanced,
            "cols": ALL_COLS + NEW_FEATURE_COLS,
            "kwargs": {"max_depth": 3, "n_estimators": 200, "min_samples_leaf": 30, "learning_rate": 0.05},
        },
        "hgbc_shallow": {
            "desc": "HGBC depth-2 (more regularized)",
            "fn": model_hgbc_enhanced,
            "cols": ALL_COLS + NEW_FEATURE_COLS,
            "kwargs": {"max_depth": 2, "n_estimators": 300, "min_samples_leaf": 50, "learning_rate": 0.03},
        },
        "enhanced_ensemble": {
            "desc": "Baseline ensemble (60%) + HGBC (40%) blend",
            "fn": model_enhanced_ensemble,
            "cols": ALL_COLS + NEW_FEATURE_COLS,
            "kwargs": {"w_hgbc": 0.40},
        },
        "ridge_hgbc_logreg": {
            "desc": "Clean 3-part: Ridge(35%) + HGBC(35%) + LogReg(30%)",
            "fn": model_ridge_hgbc_logreg,
            "cols": ALL_COLS + NEW_FEATURE_COLS,
            "kwargs": {"w_ridge": 0.35, "w_lr": 0.30, "w_hgbc": 0.35},
        },
    }
    
    all_results = {}
    
    for exp_name, exp in experiments.items():
        print(f"\n{'='*70}")
        print(f"Experiment: {exp_name}")
        print(f"  {exp['desc']}")
        print(f"  Features: {len(exp['cols'])} cols")
        print(f"{'='*70}")
        
        oof_probs, fold_results = run_cv(
            df, exp["cols"], exp["fn"], n_splits=5, **exp["kwargs"]
        )
        
        # Threshold analysis on full OOF
        valid = np.isfinite(oof_probs)
        y_valid = df["moved_int"].values[valid]
        probs_valid = oof_probs[valid]
        
        print(f"\n  Overall OOF analysis ({valid.sum()} rows):")
        best, sweep = threshold_analysis(y_valid, probs_valid, label="Overall")
        
        # Also analyze on May-October subset (calmer regime matching test)
        calm_mask = valid & (df["date"] >= "20260501") & (df["date"] <= "20261031")
        if calm_mask.sum() > 0:
            y_calm = df["moved_int"].values[calm_mask]
            probs_calm = oof_probs[calm_mask]
            print(f"\n  May-Oct OOF analysis ({calm_mask.sum()} rows, base_rate={y_calm.mean():.3f}):")
            best_calm, sweep_calm = threshold_analysis(y_calm, probs_calm, label="May-Oct")
        else:
            best_calm = best
        
        all_results[exp_name] = {
            "description": exp["desc"],
            "n_features": len(exp["cols"]),
            "fold_results": fold_results,
            "overall_best_th": best,
            "calm_best_th": best_calm,
        }
    
    # Save results
    out_path = os.path.join(ROOT, "results_v2", "practical_experiments.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    
    # Print comparison
    print(f"\n{'='*100}")
    print(f"{'Experiment':<30} {'#Feats':>6} {'Overall Best':>35} {'May-Oct Best':>30}")
    print(f"{'':30} {'':>6} {'th':>5} {'prec':>7} {'rec':>7} {'score':>7} {'th':>5} {'prec':>7} {'score':>7}")
    print(f"{'='*100}")
    for name, r in all_results.items():
        ob = r["overall_best_th"]
        cb = r["calm_best_th"]
        print(f"{name:<30} {r['n_features']:>6} "
              f"{ob['threshold']:>5.3f} {ob['precision']:>7.3f} {ob['recall']:>7.3f} {ob['score']:>7.3f} "
              f"{cb['threshold']:>5.3f} {cb['precision']:>7.3f} {cb['score']:>7.3f}")
    print(f"{'='*100}")
    
    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.1f}s")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
