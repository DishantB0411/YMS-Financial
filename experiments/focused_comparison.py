#!/usr/bin/env python3
"""Focused experiment: Compare model architectures with proper threshold sweep 
on walk-forward validation, testing different split strategies.

Key insight: The existing model uses a dual ensemble (Model A on unmasked dates,
Model B fallback on all dates). But walk-forward with expanding window starting 
from 15 dates is too aggressive. Test:
1. More realistic splits (larger minimum training window)
2. HGBC which handles NaN natively (no A/B split needed)
3. Threshold sweep focused on precision >= 0.68 target
"""
import json
import math
import os
import sys
import time
import warnings
import glob

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from features import ALL_COLS, EXT_COLS, INT_COLS, build_features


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
        "base_rate": round((tp + fn) / n, 4) if n > 0 else 0.0,
        "n": n,
    }

def norm_sf_vec(z):
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    return np.array([0.5 * math.erfc(float(val) * inv_sqrt2) for val in z], dtype=float)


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
    return df


def make_splits_last_block(dates, val_sizes=[20, 25]):
    """Create splits where validation is a contiguous block at the end.
    
    This is more realistic: the model trains on most dates and predicts the last block.
    """
    dates = sorted(dates)
    splits = []
    for vs in val_sizes:
        if vs < len(dates):
            train_dates = dates[:-vs]
            val_dates = dates[-vs:]
            splits.append((train_dates, val_dates, f"last-{vs}"))
    return splits


def make_splits_rolling(dates, val_size=20, step=10, min_train=30):
    """Create rolling-window walk-forward splits."""
    dates = sorted(dates)
    splits = []
    start = min_train
    while start + val_size <= len(dates):
        train_dates = dates[:start]
        val_dates = dates[start:start + val_size]
        splits.append((train_dates, val_dates, f"roll-{start}"))
        start += step
    # Ensure last block is included
    if start < len(dates):
        train_dates = dates[:start]
        val_dates = dates[start:]
        if len(val_dates) > 0:
            splits.append((train_dates, val_dates, f"roll-{start}-end"))
    return splits


# ─── Model variants ──────────────────────────────────────────────────────────

def get_sample_weights(df, cutoff="20260501", early_wt=0.4):
    return np.where(df["date"] < cutoff, early_wt, 1.0)


def model_hgbc(df_train, df_val, feature_cols, **kwargs):
    """Single HistGradientBoosting model (handles NaN natively, no A/B split needed)."""
    max_depth = kwargs.get("max_depth", 3)
    lr = kwargs.get("learning_rate", 0.05)
    n_est = kwargs.get("n_estimators", 200)
    min_leaf = kwargs.get("min_samples_leaf", 30)
    
    X_train = df_train[feature_cols].values.astype(float)
    X_val = df_val[feature_cols].values.astype(float)
    y_train = df_train["moved_int"].values
    sw = get_sample_weights(df_train)
    
    clf = HistGradientBoostingClassifier(
        max_depth=max_depth, learning_rate=lr, max_iter=n_est,
        min_samples_leaf=min_leaf, l2_regularization=1.0,
        random_state=42,
    )
    clf.fit(X_train, y_train, sample_weight=sw)
    return clf.predict_proba(X_val)[:, 1]


def model_hgbc_ridge_blend(df_train, df_val, feature_cols, **kwargs):
    """Blend of HGBC (handles NaN) and Ridge regression probability."""
    blend_w_hgbc = kwargs.get("blend_w_hgbc", 0.5)
    
    p_hgbc = model_hgbc(df_train, df_val, feature_cols, **kwargs)
    
    # Ridge on external cols (always available)
    ext_cols = [c for c in EXT_COLS if c in feature_cols]
    if not ext_cols:
        ext_cols = EXT_COLS
    
    X_train_ext = df_train[ext_cols].values.astype(float)
    X_val_ext = df_val[ext_cols].values.astype(float)
    y_reg = df_train["log_max_move"].values
    sw = get_sample_weights(df_train)
    
    pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=90.0))])
    pipe.fit(X_train_ext, y_reg, reg__sample_weight=sw)
    sig = max(float(np.std(y_reg - pipe.predict(X_train_ext))), 0.01)
    mu_val = pipe.predict(X_val_ext)
    p_ridge = norm_sf_vec((math.log(2.0) - mu_val) / sig)
    
    return blend_w_hgbc * p_hgbc + (1 - blend_w_hgbc) * p_ridge


def model_full_ensemble(df_train, df_val, feature_cols, **kwargs):
    """The existing dual-ensemble approach (Model A + Model B)."""
    import lightgbm as lgb
    
    w_a = kwargs.get("w_a", 0.70)
    
    date_vix_na = df_train.groupby("date")["vix"].apply(lambda s: s.isna().mean())
    unmasked_dates = set(date_vix_na[date_vix_na <= 0.5].index.tolist())
    um_train = df_train[df_train["date"].isin(unmasked_dates)].reset_index(drop=True)
    
    sw_all = get_sample_weights(df_train)
    sw_um = get_sample_weights(um_train)
    
    ext_cols = [c for c in EXT_COLS if c in df_val.columns]
    all_cols = [c for c in feature_cols if c in df_val.columns]
    
    # Model B
    X_b_tr = df_train[ext_cols].values.astype(float)
    X_b_val = df_val[ext_cols].values.astype(float)
    y_bin = df_train["moved_int"].values
    y_reg = df_train["log_max_move"].values
    
    rb = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=90.0))])
    rb.fit(X_b_tr, y_reg, reg__sample_weight=sw_all)
    sig_rb = max(float(np.std(y_reg - rb.predict(X_b_tr))), 0.01)
    p_rb = norm_sf_vec((math.log(2.0) - rb.predict(X_b_val)) / sig_rb)
    
    lrb = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("clf", LogisticRegression(C=0.03, max_iter=1000))])
    lrb.fit(X_b_tr, y_bin, clf__sample_weight=sw_all)
    p_lrb = lrb.predict_proba(X_b_val)[:, 1]
    
    p_b = 0.60 * p_rb + 0.40 * p_lrb
    
    has_vix = df_val["vix"].notna().values
    
    if len(um_train) >= 30 and has_vix.any():
        X_a_tr = um_train[all_cols].values.astype(float)
        X_a_val = df_val[all_cols].values.astype(float)
        y_um_bin = um_train["moved_int"].values
        y_um_reg = um_train["log_max_move"].values
        
        ra = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=90.0))])
        ra.fit(X_a_tr, y_um_reg, reg__sample_weight=sw_um)
        sig_ra = max(float(np.std(y_um_reg - ra.predict(X_a_tr))), 0.01)
        p_ra = norm_sf_vec((math.log(2.0) - ra.predict(X_a_val)) / sig_ra)
        
        lra = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                         ("clf", LogisticRegression(C=0.03, max_iter=1000))])
        lra.fit(X_a_tr, y_um_bin, clf__sample_weight=sw_um)
        p_lra = lra.predict_proba(X_a_val)[:, 1]
        
        try:
            ga = lgb.LGBMRegressor(
                n_estimators=150, learning_rate=0.025, num_leaves=6, max_depth=3,
                min_child_samples=90, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1,
            )
            ga.fit(X_a_tr, y_um_reg, sample_weight=sw_um)
            sig_ga = max(float(np.std(y_um_reg - ga.predict(X_a_tr))), 0.01)
            p_lgb = norm_sf_vec((math.log(2.0) - ga.predict(X_a_val)) / sig_ga)
        except Exception:
            p_lgb = np.full(len(df_val), 0.5)
        
        p_a = 0.40 * p_ra + 0.30 * p_lgb + 0.30 * p_lra
        probs = np.where(has_vix, w_a * p_a + (1 - w_a) * p_b, p_b)
    else:
        probs = p_b
    
    return probs


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    df = load_data()
    all_dates = sorted(df["date"].unique().tolist())
    print(f"Loaded {len(df)} rows, {len(all_dates)} dates")
    
    # Create multiple split strategies
    strategies = {}
    
    # Strategy 1: Rolling window (min 30 train dates, 20-date val blocks, step 15)
    strategies["rolling_30_20_15"] = make_splits_rolling(all_dates, val_size=20, step=15, min_train=30)
    
    # Strategy 2: Last-block validation (most realistic for final test)
    strategies["last_block"] = make_splits_last_block(all_dates, val_sizes=[20, 25, 30])
    
    # Strategy 3: Conservative rolling (min 50 train, 15-date blocks)
    strategies["conservative_50_15"] = make_splits_rolling(all_dates, val_size=15, step=10, min_train=50)
    
    models = {
        "hgbc_all": ("HGBC on ALL_COLS", model_hgbc, ALL_COLS, {"max_depth": 3, "n_estimators": 200, "min_samples_leaf": 30}),
        "hgbc_d2": ("HGBC depth-2", model_hgbc, ALL_COLS, {"max_depth": 2, "n_estimators": 300, "min_samples_leaf": 50}),
        "hgbc_ridge": ("HGBC+Ridge blend", model_hgbc_ridge_blend, ALL_COLS, {"blend_w_hgbc": 0.5, "max_depth": 3}),
        "ensemble": ("Full ensemble (baseline)", model_full_ensemble, ALL_COLS, {}),
    }
    
    all_results = {}
    
    for model_name, (desc, model_fn, feat_cols, model_kwargs) in models.items():
        print(f"\n{'='*70}")
        print(f"Model: {model_name} ({desc})")
        print(f"{'='*70}")
        
        model_results = {}
        
        for strat_name, splits in strategies.items():
            print(f"\n  Strategy: {strat_name} ({len(splits)} folds)")
            
            all_probs = []
            all_y = []
            fold_metrics = []
            
            for train_dates, val_dates, fold_name in splits:
                df_train = df[df["date"].isin(train_dates)].reset_index(drop=True)
                df_val = df[df["date"].isin(val_dates)].reset_index(drop=True)
                y_val = df_val["moved_int"].values
                
                try:
                    probs = model_fn(df_train, df_val, feat_cols, **model_kwargs)
                    all_probs.extend(probs.tolist())
                    all_y.extend(y_val.tolist())
                    
                    # Metrics at different thresholds
                    for th in [0.50, 0.55, 0.60, 0.62, 0.65, 0.70]:
                        m = compute_metrics(y_val, (probs >= th).astype(int))
                        m["fold"] = fold_name
                        m["threshold"] = th
                        m["base_rate"] = round(y_val.mean(), 4)
                        fold_metrics.append(m)
                except Exception as e:
                    print(f"    {fold_name}: ERROR {e}")
                    continue
            
            if all_probs:
                all_probs = np.array(all_probs)
                all_y = np.array(all_y)
                
                # Pooled threshold sweep
                sweep = []
                for th in np.arange(0.35, 0.86, 0.01):
                    m = compute_metrics(all_y, (all_probs >= th).astype(int))
                    m["threshold"] = round(float(th), 3)
                    sweep.append(m)
                
                # Find best threshold with precision >= 0.68
                qual = [s for s in sweep if s["precision"] >= 0.68]
                if not qual:
                    qual = [s for s in sweep if s["precision"] >= 0.60]
                best = max(qual, key=lambda x: x["score"]) if qual else max(sweep, key=lambda x: x["score"])
                
                model_results[strat_name] = {
                    "n_folds": len(splits),
                    "pooled_base_rate": round(all_y.mean(), 4),
                    "best_th": best["threshold"],
                    "best_prec": best["precision"],
                    "best_rec": best["recall"],
                    "best_score": best["score"],
                    "best_pass": best["pass_flag"],
                    "fold_metrics": fold_metrics,
                }
                
                # Also record at fixed thresholds
                for th in [0.50, 0.55, 0.60, 0.62, 0.65, 0.70]:
                    m = compute_metrics(all_y, (all_probs >= th).astype(int))
                    model_results[strat_name][f"th_{th}"] = {
                        "precision": m["precision"], "recall": m["recall"],
                        "score": m["score"], "pass": m["pass_flag"],
                    }
                
                print(f"    Pooled: base_rate={all_y.mean():.3f}")
                print(f"    Best th={best['threshold']:.3f}: prec={best['precision']:.3f} rec={best['recall']:.3f} score={best['score']:.3f}")
                for th in [0.50, 0.55, 0.60, 0.65, 0.70]:
                    m = compute_metrics(all_y, (all_probs >= th).astype(int))
                    print(f"    @{th:.2f}: prec={m['precision']:.3f} rec={m['recall']:.3f} score={m['score']:.3f} {'✓' if m['pass_flag'] else '✗'}")
        
        all_results[model_name] = {"description": desc, "strategies": model_results}
    
    # Save
    out_path = os.path.join(ROOT, "results_v2", "focused_model_comparison.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    
    elapsed = time.time() - t0
    print(f"\n{'='*70}")
    print(f"All done in {elapsed:.1f}s. Results: {out_path}")
    
    # Print comparison table (last_block strategy, which is most realistic)
    print(f"\n{'='*90}")
    print(f"COMPARISON TABLE (last-block validation)")
    print(f"{'Model':<20} {'Strat':<15} {'Best Th':>8} {'Prec':>8} {'Recall':>8} {'Score':>8} {'Pass':>5}")
    print(f"{'='*90}")
    for model_name, mr in all_results.items():
        for strat_name, sr in mr["strategies"].items():
            if "last" in strat_name:
                print(f"{model_name:<20} {strat_name:<15} {sr['best_th']:>8.3f} "
                      f"{sr['best_prec']:>8.3f} {sr['best_rec']:>8.3f} {sr['best_score']:>8.3f} "
                      f"{'✓' if sr['best_pass'] else '✗':>5}")
    print(f"{'='*90}")


if __name__ == "__main__":
    main()
