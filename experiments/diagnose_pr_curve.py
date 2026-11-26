#!/usr/bin/env python3
"""Inspect PR curve, per-fold precision/AUC, and regime behavior on the 70 OOF dates."""
import os, sys, math
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, RandomForestClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from run_full_plan import (
    load_raw_train, apply_imputation, compute_all_features,
    make_chronological_splits, compute_metrics, norm_sf_vec
)

df_raw = load_raw_train()
all_dates = sorted(df_raw["date"].unique().tolist())
splits = make_chronological_splits(all_dates, burn_in=27, n_folds=5)
df_i2, groups = compute_all_features(apply_imputation(df_raw, "I2"))

oof_mask = df_i2["date"].isin([d for _, va in splits for d in va]).values
y_oof = df_i2.loc[oof_mask, "moved_int"].values

cols_10 = ["prob_vix", "vix_zscore_smooth", "vix_ratio_1m", "prev_range_pct",
           "mkt_med_implied_daily_vol", "yf_prob_gk5", "yf_q75_40", "yf_moved_rate20",
           "indiavix", "is_missing_vix"]

# Add extra stable external features to test
cols_14 = cols_10 + ["yf_prob_gk20", "yf_q80_60", "nsei_rv5", "mkt_yf_moved5", "yf_sys_vol", "yf_idio_vol", "log_vol_ratio"]

for label, cols, mode in [
    ("10f_linear", cols_10, "linear"),
    ("17f_linear", cols_14, "linear"),
    ("17f_hgbc", cols_14, "hgbc"),
    ("17f_blend", cols_14, "blend"),
]:
    oof_p = np.zeros(len(df_i2))
    print(f"\n=== {label} ===")
    for fi, (tr_dates, va_dates) in enumerate(splits):
        tr_idx = df_i2["date"].isin(tr_dates).values
        va_idx = df_i2["date"].isin(va_dates).values
        X_tr = df_i2.loc[tr_idx, cols].values.astype(float)
        X_va = df_i2.loc[va_idx, cols].values.astype(float)
        y_tr = df_i2.loc[tr_idx, "moved_int"].values
        y_tr_reg = df_i2.loc[tr_idx, "log_max_move"].values
        y_va = df_i2.loc[va_idx, "moved_int"].values
        sw = np.where(df_i2.loc[tr_idx, "date"] < "20260501", 0.4, 1.0)

        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(imp.fit_transform(X_tr))
        X_va_s = sc.transform(imp.transform(X_va))

        lr = LogisticRegression(C=0.05, max_iter=1000)
        lr.fit(X_tr_s, y_tr, sample_weight=sw)
        p_lr = lr.predict_proba(X_va_s)[:, 1]

        reg = Ridge(alpha=50.0)
        reg.fit(X_tr_s, y_tr_reg, sample_weight=sw)
        sig = max(float(np.std(y_tr_reg - reg.predict(X_tr_s))), 0.01)
        p_reg = norm_sf_vec((math.log(2.0) - reg.predict(X_va_s)) / sig)
        p_lin = 0.5 * p_lr + 0.5 * p_reg

        if mode in ("hgbc", "blend"):
            clf = HistGradientBoostingClassifier(
                max_depth=2, learning_rate=0.03, max_iter=180,
                min_samples_leaf=50, l2_regularization=3.0, random_state=42
            )
            clf.fit(X_tr, y_tr, sample_weight=sw)
            p_h = clf.predict_proba(X_va)[:, 1]
            p = p_h if mode == "hgbc" else 0.5 * p_lin + 0.5 * p_h
        else:
            p = p_lin

        oof_p[va_idx] = p
        print(f"  Fold {fi+1} ({va_dates[0]}..{va_dates[-1]}, base={y_va.mean():.3f}): "
              f"AUC={roc_auc_score(y_va, p):.4f} AP={average_precision_score(y_va, p):.4f} mean_p={p.mean():.3f}")

    p_sub = oof_p[oof_mask]
    print(f"  POOLED: AUC={roc_auc_score(y_oof, p_sub):.4f} AP={average_precision_score(y_oof, p_sub):.4f}")
    for q in [0.95, 0.90, 0.85, 0.80, 0.75]:
        th = np.quantile(p_sub, q)
        m = compute_metrics(y_oof, (p_sub >= th).astype(int))
        print(f"    top{100*(1-q):2.0f}% (th={th:.3f}): prec={m['precision']:.4f} rec={m['recall']:.4f} score={m['score']:.4f}")
