#!/usr/bin/env python3
"""Diagnostic & targeted improvement check:
1. Inspect fold-by-fold stats from phase3_4_results.json
2. Check unmasked vs masked date performance separately on the 70 OOF dates
3. Test:
   - Adding vix_rel_mkt + consensus/interaction features (prob_vix * yf_prob_gk5, rank_vix, etc.)
   - 3-state causal HMM vs 2-state causal HMM
   - Dual unmasked/masked routing (Model A on unmasked dates with fresh VIX+EXT, Model B on masked dates with I2+EXT)
   - Sample weighting variations (e.g. downweighting Mar-Apr 0.2x vs 0.4x vs 0.6x)
"""
import json, os, sys, math, time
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
    make_chronological_splits, compute_metrics, norm_sf_vec
)
from run_phase3_4 import (
    add_causal_hmm_features, fit_predict_linear_bundle, fit_predict_lgb_reg, fit_predict_et, evaluate_predictions
)

# 1. Print fold stats of top models from phase3_4_results.json
with open(os.path.join(ROOT, "results_v2", "phase3_4_results.json")) as f:
    p34 = json.load(f)

print("=== Fold-by-Fold Breakdown of Key Phase 3-4 Models ===")
for k in ["EXP-M1_core10_linblend", "EXP-M5_core10_ridge_lr_lgb", "EXP-R1_core10_lin", "EXP-R1_core10_blend", "EXP-R3_shift_0.12"]:
    r = p34[k]
    ref = r["best_ge68"] or r["best_ge65"]
    print(f"\n{k} (best>=0.68: {r['best_ge68']}, top10%: p={r['top10']['precision']} r={r['top10']['recall']})")
    for fs in r["fold_stats"]:
        print(f"  Fold {fs['fold']} [{fs['val_range']}] base={fs['base_rate']:.3f} AUC={fs['auc']:.3f} AP={fs['ap']:.3f} "
              f"prec={fs['prec']:.3f} rec={fs['rec']:.3f} pos={fs['pos_rate']:.3f}")

# 2. Load data and test unmasked vs masked + richer physics features + 3-state HMM
df_raw = load_raw_train()
all_dates = sorted(df_raw["date"].unique().tolist())
splits = make_chronological_splits(all_dates, burn_in=27, n_folds=5)

df_imp = apply_imputation(df_raw, "I2")
df, groups = compute_all_features(df_imp)
df = add_causal_hmm_features(df, splits)

# Add rich physics & cross-sectional consensus features
df["vix_rel_mkt"] = df["implied_daily_vol"] / df["mkt_med_implied_daily_vol"].clip(lower=1e-6)
df["prob_consensus"] = 0.5 * df["prob_vix"] + 0.5 * df["yf_prob_gk5"]
df["prob_min"] = np.minimum(df["prob_vix"], df["yf_prob_gk5"])
df["prob_prod"] = df["prob_vix"] * df["yf_prob_gk5"]
df["vix_vs_gk20"] = df["vix"] / df["yf_gk20"].clip(lower=1e-3)
df["rank_vix"] = df.groupby("date")["vix"].rank(pct=True)
df["rank_q75"] = df.groupby("date")["yf_q75_40"].rank(pct=True)
df["rank_consensus"] = 0.5 * df["rank_vix"] + 0.5 * df["rank_q75"]

core_10 = [
    "prob_vix", "vix_zscore_smooth", "vix_ratio_1m", "prev_range_pct",
    "mkt_med_implied_daily_vol", "yf_prob_gk5", "yf_q75_40", "yf_moved_rate20",
    "indiavix", "is_missing_vix"
]
core_plus = core_10 + [
    "vix_rel_mkt", "prob_consensus", "prob_min", "vix_vs_gk20",
    "rank_consensus", "yf_prob_gk20", "nsei_rv5", "mkt_yf_moved5"
]
regime_cols = ["p_regime_high_vol", "p_regime_next_high_vol", "regime_expected_vol_scale"]

oof_mask = df["date"].isin([d for _, va in splits for d in va]).values
unmasked_oof = oof_mask & (df["is_missing_vix"] == 0).values
masked_oof = oof_mask & (df["is_missing_vix"] == 1).values

print("\n=== Testing Feature Upgrades + Early Weighting + Dual Unmasked/Masked Routing ===")
for name, cols, early_wt, use_dual, use_hmm in [
    ("core10+hmm_wt0.4", core_10 + regime_cols, 0.4, False, True),
    ("core10+hmm_wt0.2", core_10 + regime_cols, 0.2, False, True),
    ("core10+hmm_wt0.1", core_10 + regime_cols, 0.1, False, True),
    ("coreplus+hmm_wt0.4", core_plus + regime_cols, 0.4, False, True),
    ("coreplus+hmm_wt0.2", core_plus + regime_cols, 0.2, False, True),
    ("coreplus_nohmm_wt0.2", core_plus, 0.2, False, False),
    ("dual_coreplus+hmm_wt0.2", core_plus + regime_cols, 0.2, True, True),
    ("dual_core10+hmm_wt0.2", core_10 + regime_cols, 0.2, True, True),
]:
    oof_p = np.zeros(len(df))
    for tr_dates, va_dates in splits:
        df_tr = df[df["date"].isin(tr_dates)]
        df_va = df[df["date"].isin(va_dates)]
        va_idx = df["date"].isin(va_dates).values

        if not use_dual:
            p_lin, _, _, _ = fit_predict_linear_bundle(df_tr, df_va, cols, early_wt=early_wt)
            p_lgb, _ = fit_predict_lgb_reg(df_tr, df_va, cols, early_wt=early_wt)
            oof_p[va_idx] = 0.65 * p_lin + 0.35 * p_lgb
        else:
            # Model A: trained only on unmasked dates (is_missing_vix == 0)
            df_tr_um = df_tr[df_tr["is_missing_vix"] == 0]
            p_a_lin, _, _, _ = fit_predict_linear_bundle(df_tr_um, df_va, cols, early_wt=early_wt)
            p_a_lgb, _ = fit_predict_lgb_reg(df_tr_um, df_va, cols, early_wt=early_wt)
            p_a = 0.65 * p_a_lin + 0.35 * p_a_lgb

            # Model B: trained on ALL dates (with I2 + EXT)
            p_b_lin, _, _, _ = fit_predict_linear_bundle(df_tr, df_va, cols, early_wt=early_wt)
            p_b_lgb, _ = fit_predict_lgb_reg(df_tr, df_va, cols, early_wt=early_wt)
            p_b = 0.65 * p_b_lin + 0.35 * p_b_lgb

            is_um_va = (df_va["is_missing_vix"] == 0).values
            oof_p[va_idx] = np.where(is_um_va, 0.7 * p_a + 0.3 * p_b, p_b)

    res = evaluate_predictions(df, splits, oof_p, name)
    auc_um = roc_auc_score(df.loc[unmasked_oof, "moved_int"], oof_p[unmasked_oof])
    auc_mk = roc_auc_score(df.loc[masked_oof, "moved_int"], oof_p[masked_oof])
    print(f"    -> Unmasked AUC={auc_um:.4f} (n={unmasked_oof.sum()}), Masked AUC={auc_mk:.4f} (n={masked_oof.sum()})")
