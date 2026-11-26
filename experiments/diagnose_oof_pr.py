#!/usr/bin/env python3
"""Quick diagnostic on the 70 chronological OOF dates (May-Oct):
1. Check PR curve of simple physics baselines (prob_vix, vix_zscore_smooth, yf_q75_40)
2. Check small regularized models (3-10 features, strong L2) vs large feature sets
3. Check why recall was low at prec>=0.65 in phase1_2_results
"""
import os, sys, math
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from run_full_plan import (
    load_raw_train, apply_imputation, compute_all_features,
    make_chronological_splits, compute_metrics, norm_sf_vec
)

df_raw = load_raw_train()
all_dates = sorted(df_raw["date"].unique().tolist())
splits = make_chronological_splits(all_dates, burn_in=27, n_folds=5)

df_i1, groups = compute_all_features(apply_imputation(df_raw, "I1"))
df_i2, _ = compute_all_features(apply_imputation(df_raw, "I2"))

oof_mask = df_i1["date"].isin([d for _, va in splits for d in va]).values
y_oof = df_i1.loc[oof_mask, "moved_int"].values
print(f"70 OOF dates: {len(y_oof)} rows, base_rate={y_oof.mean():.4f}")

print("\n=== Single-Feature Ranking on 70 OOF dates (I1 vs I2) ===")
for name, dfx in [("I1", df_i1), ("I2", df_i2)]:
    for col in ["vix", "prob_vix", "vix_zscore_smooth", "prev_range_pct", "yf_q75_40", "yf_prob_gk5", "yf_gk5"]:
        vals = dfx.loc[oof_mask, col].fillna(dfx.loc[oof_mask, col].median()).values
        auc = roc_auc_score(y_oof, vals)
        ap = average_precision_score(y_oof, vals)
        # Check precision at top 5%, 10%, 15%, 20%
        top_str = []
        for q in [0.95, 0.90, 0.85, 0.80]:
            th = np.quantile(vals, q)
            m = compute_metrics(y_oof, (vals >= th).astype(int))
            top_str.append(f"top{int(100*(1-q))}%:p={m['precision']:.3f}/r={m['recall']:.3f}/s={m['score']:.3f}")
        print(f"  {name} {col:<18} AUC={auc:.4f} AP={ap:.4f} | {' | '.join(top_str)}")

print("\n=== Parsimonious Walk-Forward Models (Ridge + LogReg) on I1 & I2 ===")
cand_sets = {
    "core_4_int": ["prob_vix", "vix_zscore_smooth", "prev_range_pct", "is_missing_vix"],
    "core_6_int": ["prob_vix", "vix_zscore_smooth", "vix_zscore_diff", "vix_ratio_1m", "prev_range_pct", "is_missing_vix"],
    "core_8_int_mkt": ["prob_vix", "vix_zscore_smooth", "vix_ratio_1m", "prev_range_pct", "mkt_med_implied_daily_vol", "stock_vol_minus_mkt_med", "log_vol_ratio", "is_missing_vix"],
    "core_10_int_ext": ["prob_vix", "vix_zscore_smooth", "vix_ratio_1m", "prev_range_pct", "mkt_med_implied_daily_vol", "yf_prob_gk5", "yf_q75_40", "yf_moved_rate20", "indiavix", "is_missing_vix"],
    "core_6_ext_stable": ["prob_vix", "vix_zscore_smooth", "prev_range_pct", "yf_q75_40", "yf_prob_gk20", "is_missing_vix"],
}

for imp_name, dfx in [("I1", df_i1), ("I2", df_i2)]:
    for cname, cols in cand_sets.items():
        for early_wt in [0.4, 0.25]:
            oof_p = np.zeros(len(dfx))
            for tr_dates, va_dates in splits:
                tr_idx = dfx["date"].isin(tr_dates).values
                va_idx = dfx["date"].isin(va_dates).values
                X_tr = dfx.loc[tr_idx, cols].values.astype(float)
                X_va = dfx.loc[va_idx, cols].values.astype(float)
                y_tr = dfx.loc[tr_idx, "moved_int"].values
                y_tr_reg = dfx.loc[tr_idx, "log_max_move"].values
                sw = np.where(dfx.loc[tr_idx, "date"] < "20260501", early_wt, 1.0)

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

                oof_p[va_idx] = 0.5 * p_lr + 0.5 * p_reg

            p_sub = oof_p[oof_mask]
            auc = roc_auc_score(y_oof, p_sub)
            ap = average_precision_score(y_oof, p_sub)
            best68 = None
            best65 = None
            for th in np.arange(0.35, 0.86, 0.01):
                m = compute_metrics(y_oof, (p_sub >= th).astype(int))
                m["th"] = round(float(th), 2)
                if m["precision"] >= 0.68 and (best68 is None or m["score"] > best68["score"]):
                    best68 = m
                if m["precision"] >= 0.65 and (best65 is None or m["score"] > best65["score"]):
                    best65 = m
            b68_s = f"th={best68['th']:.2f}:p={best68['precision']:.3f}/r={best68['recall']:.3f}/s={best68['score']:.3f}" if best68 else "NONE"
            b65_s = f"th={best65['th']:.2f}:p={best65['precision']:.3f}/r={best65['recall']:.3f}/s={best65['score']:.3f}" if best65 else "NONE"
            print(f"  {imp_name} {cname:<18} wt={early_wt:<4} AUC={auc:.4f} AP={ap:.4f} | >=0.68[{b68_s}] | >=0.65[{b65_s}]")
