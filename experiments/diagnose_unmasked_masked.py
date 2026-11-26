#!/usr/bin/env python3
"""Check Model A (unmasked dates, fresh VIX+EXT) vs Model B (masked dates, EXT only vs I2):
- Inspect exact precision/recall at thresholds 0.50..0.70 on Unmasked, Masked, and Combined (all 70 OOF dates).
- Inspect why Fold 1-4 had lower max probabilities and how calibration / regime / threshold tuning behaves.
"""
import os, sys, math
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from run_full_plan import (
    load_raw_train, apply_imputation, compute_all_features,
    make_chronological_splits, compute_metrics, EXT_COLS
)
from run_phase3_4 import add_causal_hmm_features, fit_predict_linear_bundle, fit_predict_lgb_reg, fit_predict_et

df_raw = load_raw_train()
all_dates = sorted(df_raw["date"].unique().tolist())
splits = make_chronological_splits(all_dates, burn_in=27, n_folds=5)

# Keep raw I0 for unmasked check, and I2 for carry-forward
df_i0, _ = compute_all_features(apply_imputation(df_raw, "I0"))
df_i2, _ = compute_all_features(apply_imputation(df_raw, "I2"))
df_i2 = add_causal_hmm_features(df_i2, splits)

# Add consensus features to df_i2
for dfx in (df_i0, df_i2):
    dfx["vix_rel_mkt"] = dfx["implied_daily_vol"] / dfx["mkt_med_implied_daily_vol"].clip(lower=1e-6)
    dfx["prob_consensus"] = 0.5 * dfx["prob_vix"] + 0.5 * dfx["yf_prob_gk5"]
    dfx["prob_min"] = np.minimum(dfx["prob_vix"], dfx["yf_prob_gk5"])
    dfx["vix_vs_gk20"] = dfx["vix"] / dfx["yf_gk20"].clip(lower=1e-3)
    dfx["rank_vix"] = dfx.groupby("date")["vix"].rank(pct=True)
    dfx["rank_q75"] = dfx.groupby("date")["yf_q75_40"].rank(pct=True)
    dfx["rank_consensus"] = 0.5 * dfx["rank_vix"] + 0.5 * dfx["rank_q75"]

cols_a = [
    "prob_vix", "vix_zscore_smooth", "vix_ratio_1m", "prev_range_pct",
    "mkt_med_implied_daily_vol", "vix_rel_mkt", "prob_consensus", "prob_min",
    "vix_vs_gk20", "rank_consensus",
    "yf_prob_gk5", "yf_prob_gk20", "yf_q75_40", "yf_q80_60",
    "yf_moved_rate20", "indiavix", "nsei_rv5", "mkt_yf_moved5",
    "p_regime_high_vol", "regime_expected_vol_scale"
]
cols_a_nohmm = [c for c in cols_a if c not in ("p_regime_high_vol", "regime_expected_vol_scale")]
cols_b_ext = [c for c in EXT_COLS if c in df_i2.columns]
cols_b_ext_hmm = cols_b_ext + ["p_regime_high_vol", "regime_expected_vol_scale"]

oof_mask = df_i2["date"].isin([d for _, va in splits for d in va]).values
um_mask = oof_mask & (df_i2["is_missing_vix"] == 0).values
mk_mask = oof_mask & (df_i2["is_missing_vix"] == 1).values

for label, a_cols, b_cols, use_i2_in_b in [
    ("Dual_A(nohmm)_B(EXT)", cols_a_nohmm, cols_b_ext, False),
    ("Dual_A(hmm)_B(EXT+hmm)", cols_a, cols_b_ext_hmm, False),
    ("Dual_A(hmm)_B(I2_10+EXT)", cols_a, cols_b_ext + ["prob_vix", "vix_zscore_smooth", "p_regime_high_vol"], True),
]:
    oof_p = np.zeros(len(df_i2))
    for tr_dates, va_dates in splits:
        df_tr = df_i2[df_i2["date"].isin(tr_dates)]
        df_va = df_i2[df_i2["date"].isin(va_dates)]
        va_idx = df_i2["date"].isin(va_dates).values

        df_tr_um = df_tr[df_tr["is_missing_vix"] == 0]
        p_a_lin, _, _, _ = fit_predict_linear_bundle(df_tr_um, df_va, a_cols, early_wt=0.3)
        p_a_lgb, _ = fit_predict_lgb_reg(df_tr_um, df_va, a_cols, early_wt=0.3)
        p_a = 0.65 * p_a_lin + 0.35 * p_a_lgb

        p_b_lin, _, _, _ = fit_predict_linear_bundle(df_tr, df_va, b_cols, early_wt=0.3)
        p_b_lgb, _ = fit_predict_lgb_reg(df_tr, df_va, b_cols, early_wt=0.3)
        p_b = 0.65 * p_b_lin + 0.35 * p_b_lgb

        is_um_va = (df_va["is_missing_vix"] == 0).values
        oof_p[va_idx] = np.where(is_um_va, 0.70 * p_a + 0.30 * p_b, p_b)

    y_all = df_i2.loc[oof_mask, "moved_int"].values
    p_all = oof_p[oof_mask]
    y_um = df_i2.loc[um_mask, "moved_int"].values
    p_um = oof_p[um_mask]
    y_mk = df_i2.loc[mk_mask, "moved_int"].values
    p_mk = oof_p[mk_mask]

    print(f"\n=== {label} ===")
    print(f"  ALL(n={len(y_all)}): AUC={roc_auc_score(y_all, p_all):.4f} AP={average_precision_score(y_all, p_all):.4f}")
    print(f"  UM (n={len(y_um)}):  AUC={roc_auc_score(y_um, p_um):.4f} AP={average_precision_score(y_um, p_um):.4f}")
    print(f"  MK (n={len(y_mk)}):  AUC={roc_auc_score(y_mk, p_mk):.4f} AP={average_precision_score(y_mk, p_mk):.4f}")
    for th in [0.55, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70]:
        m = compute_metrics(y_all, (p_all >= th).astype(int))
        print(f"    th={th:.2f}: prec={m['precision']:.4f} rec={m['recall']:.4f} score={m['score']:.4f} tp={m['tp']} fp={m['fp']}")
