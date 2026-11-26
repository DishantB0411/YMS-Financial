#!/usr/bin/env python3
"""Check why Masked dates had AUC=0.588 in Model B while yf_q75_40 had AUC=0.636 overall:
- Print single-feature AUC on Masked May-Oct dates vs Unmasked May-Oct dates
- Test parsimonious Model B (5-8 external features) + higher regularization
- Check precision/recall on Unmasked OOF separately!
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from run_full_plan import (
    load_raw_train, apply_imputation, compute_all_features,
    make_chronological_splits, compute_metrics, EXT_COLS
)
from run_phase3_4 import add_causal_hmm_features, fit_predict_linear_bundle, fit_predict_lgb_reg

df_raw = load_raw_train()
all_dates = sorted(df_raw["date"].unique().tolist())
splits = make_chronological_splits(all_dates, burn_in=27, n_folds=5)

df_i2, _ = compute_all_features(apply_imputation(df_raw, "I2"))
df_i2 = add_causal_hmm_features(df_i2, splits)

oof_mask = df_i2["date"].isin([d for _, va in splits for d in va]).values
um_mask = oof_mask & (df_i2["is_missing_vix"] == 0).values
mk_mask = oof_mask & (df_i2["is_missing_vix"] == 1).values

print(f"OOF Unmasked: {um_mask.sum()} rows, base_rate={df_i2.loc[um_mask, 'moved_int'].mean():.4f}")
print(f"OOF Masked:   {mk_mask.sum()} rows, base_rate={df_i2.loc[mk_mask, 'moved_int'].mean():.4f}")

print("\n=== Single-Feature AUC on Masked OOF (n=1209) vs Unmasked OOF (n=2291) ===")
for col in EXT_COLS + ["vix", "prob_vix", "vix_zscore_smooth", "prev_range_pct", "p_regime_high_vol"]:
    if col not in df_i2.columns:
        continue
    v_mk = df_i2.loc[mk_mask, col].fillna(0).values
    v_um = df_i2.loc[um_mask, col].fillna(0).values
    auc_mk = roc_auc_score(df_i2.loc[mk_mask, "moved_int"], v_mk)
    auc_um = roc_auc_score(df_i2.loc[um_mask, "moved_int"], v_um)
    print(f"  {col:<22} AUC_MK={auc_mk:.4f}  AUC_UM={auc_um:.4f}")

print("\n=== Testing Parsimonious Model B on Masked OOF ===")
b_cands = {
    "EXT_all_21": [c for c in EXT_COLS if c in df_i2.columns],
    "EXT_top8": ["yf_prob_gk5", "yf_prob_gk20", "yf_q75_40", "yf_moved_rate20", "indiavix", "nsei_rv5", "mkt_yf_moved5", "log_vol_ratio"],
    "EXT_top5_stock": ["yf_prob_gk5", "yf_q75_40", "yf_moved_rate20", "indiavix", "log_vol_ratio"],
    "EXT_top6_plus_i2vix": ["yf_prob_gk5", "yf_q75_40", "yf_moved_rate20", "indiavix", "log_vol_ratio", "prob_vix"],
    "EXT_top8+hmm": ["yf_prob_gk5", "yf_prob_gk20", "yf_q75_40", "yf_moved_rate20", "indiavix", "nsei_rv5", "mkt_yf_moved5", "log_vol_ratio", "p_regime_high_vol"],
}
for bname, bcols in b_cands.items():
    for alpha in [50.0, 200.0]:
        oof_b = np.zeros(len(df_i2))
        for tr_dates, va_dates in splits:
            df_tr = df_i2[df_i2["date"].isin(tr_dates)]
            df_va = df_i2[df_i2["date"].isin(va_dates)]
            va_idx = df_i2["date"].isin(va_dates).values
            p_lin, _, _, _ = fit_predict_linear_bundle(df_tr, df_va, bcols, C=0.02, alpha=alpha, early_wt=0.3)
            oof_b[va_idx] = p_lin
        y_mk = df_i2.loc[mk_mask, "moved_int"].values
        p_mk = oof_b[mk_mask]
        print(f"  {bname:<22} alpha={alpha:<5} MK_AUC={roc_auc_score(y_mk, p_mk):.4f} MK_AP={average_precision_score(y_mk, p_mk):.4f}")
