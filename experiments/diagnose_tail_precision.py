#!/usr/bin/env python3
"""Diagnose tail precision on 70 chronological OOF dates (May-Oct):
1. Check PR curve (top 3%, 5%, 8%, 10%, 12%, 15%) of P1, P3, and Unmasked vs Masked separately.
2. Test structural 60d + term-structure + tail-spike features + calibration/temperature scaling.
3. Check if separating Unmasked vs Masked probability calibration unlocks higher recall at prec >= 0.68!
"""
import os, sys, math
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from run_full_plan import (
    load_raw_train, apply_imputation, compute_all_features,
    make_chronological_splits, compute_metrics, norm_sf_vec, final_score
)
from run_phase3_4 import add_causal_hmm_features
from optimize_pipeline import add_engineered_features, fit_predict_dual_bundle

df_raw = load_raw_train()
all_dates = sorted(df_raw["date"].unique().tolist())
splits_wf = make_chronological_splits(all_dates, burn_in=27, n_folds=5)

df_imp = apply_imputation(df_raw, "I2")
df, _ = compute_all_features(df_imp)
df = add_causal_hmm_features(df, splits_wf)
df = add_engineered_features(df)

# Additional tail & structural features
df["vix_zscore_pos"] = np.maximum(0.0, df["vix_zscore_smooth"])
df["gk_ratio_5_60"] = df["yf_gk5"] / df["yf_gk60"].clip(lower=1e-3)
df["prob_vix_sq"] = df["prob_vix"] ** 2
df["q75_sq"] = df["yf_q75_40"] ** 2
df["consensus_tail"] = df["prob_vix"] * df["yf_q75_40"]
df["vix_term_spread"] = df["vix"] - df["vix_3m"]

a_clean = [
    "prob_vix", "vix_zscore_smooth", "vix_zscore_diff", "vix_ratio_1m", "vix_ratio_3m",
    "prev_range_pct", "mkt_med_implied_daily_vol", "vix_rel_mkt",
    "prob_consensus", "prob_min", "vix_vs_gk20", "rank_consensus",
    "yf_prob_gk5", "yf_prob_gk20", "yf_q75_40", "yf_q80_60", "yf_moved_rate20",
    "indiavix", "nsei_rv5", "mkt_yf_moved5", "log_vol_ratio",
]
a_rich = a_clean + [
    "yf_moved_rate60", "yf_gk60", "vix_1m_to_3m", "vix_diff_1m",
    "vix_zscore_pos", "gk_ratio_5_60", "consensus_tail", "vix_term_spread"
]
b_clean = [
    "yf_prob_gk5", "yf_prob_gk20", "yf_q75_40", "yf_q80_60", "yf_moved_rate20",
    "indiavix", "nsei_rv5", "mkt_yf_moved5", "log_vol_ratio",
    "prob_vix", "vix_zscore_smooth",
]
b_rich = b_clean + ["yf_moved_rate60", "yf_gk60", "gk_ratio_5_60", "consensus_tail"]

oof_mask = df["date"].isin([d for _, va in splits_wf for d in va]).values
um_mask = oof_mask & (df["is_missing_vix"] == 0).values
mk_mask = oof_mask & (df["is_missing_vix"] == 1).values

for label, ac, bc, early_wt, w_a in [
    ("P1_base (wt=0.3)", a_clean, b_clean, 0.3, 0.70),
    ("P1_rich (wt=0.3)", a_rich, b_rich, 0.3, 0.70),
    ("P1_rich (wt=0.25, wA=0.80)", a_rich, b_rich, 0.25, 0.80),
    ("P1_rich (wt=0.15, wA=0.85)", a_rich, b_rich, 0.15, 0.85),
    ("P1_rich_strongreg (alpha=250/300)", a_rich, b_rich, 0.25, 0.80),
]:
    alpha_a = 250.0 if "strongreg" in label else 150.0
    alpha_b = 300.0 if "strongreg" in label else 200.0
    oof_p = np.zeros(len(df))
    for tr_dates, va_dates in splits_wf:
        df_tr = df[df["date"].isin(tr_dates)]
        df_va = df[df["date"].isin(va_dates)]
        va_idx = df["date"].isin(va_dates).values
        oof_p[va_idx] = fit_predict_dual_bundle(
            df_tr, df_va, ac, bc, early_wt=early_wt, alpha_a=alpha_a, alpha_b=alpha_b, w_a_blend=w_a
        )

    y_all, p_all = df.loc[oof_mask, "moved_int"].values, oof_p[oof_mask]
    y_um, p_um = df.loc[um_mask, "moved_int"].values, oof_p[um_mask]
    y_mk, p_mk = df.loc[mk_mask, "moved_int"].values, oof_p[mk_mask]

    print(f"\n=== {label} ===")
    print(f"  ALL AUC={roc_auc_score(y_all, p_all):.4f} AP={average_precision_score(y_all, p_all):.4f} | "
          f"UM AUC={roc_auc_score(y_um, p_um):.4f} AP={average_precision_score(y_um, p_um):.4f} | "
          f"MK AUC={roc_auc_score(y_mk, p_mk):.4f} AP={average_precision_score(y_mk, p_mk):.4f}")
    for q in [0.97, 0.95, 0.92, 0.90, 0.85]:
        th = np.quantile(p_all, q)
        m = compute_metrics(y_all, (p_all >= th).astype(int))
        print(f"    ALL top{100*(1-q):4.1f}% (th={th:.3f}): prec={m['precision']:.4f} rec={m['recall']:.4f} score={m['score']:.4f}")
    for q in [0.95, 0.90, 0.85]:
        th = np.quantile(p_um, q)
        m = compute_metrics(y_um, (p_um >= th).astype(int))
        print(f"    UM  top{100*(1-q):4.1f}% (th={th:.3f}): prec={m['precision']:.4f} rec={m['recall']:.4f} score={m['score']:.4f}")
