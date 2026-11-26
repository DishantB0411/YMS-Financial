#!/usr/bin/env python3
"""Test targeted refinements on P1_CleanDual across:
1. Chronological WF (70d May-Oct) + Folds 2-5 (56d Jun-Oct) + Last 25d
2. 5-fold StratifiedGroupKFold (All 97d + May-Oct 69d + 1000 Monte Carlo 25-date calm draws)
Tests:
- P1_base (Ridge + LogReg + LGB)
- P1_no_lgb (Ridge + LogReg only)
- P1_ultra_clean (14 features A / 9 features B)
- P1_plus_orig (P1 + usvix, mkt_vix_p80, yf_sys_vol, yf_idio_vol)
- P1 + EXP-M4 (Platt calibration)
- P1 + EXP-R3 (causal HMM regime-aware probability shift)
"""
import json, math, os, sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from run_full_plan import (
    load_raw_train, apply_imputation, compute_all_features,
    make_chronological_splits, compute_metrics, final_score
)
from run_phase3_4 import add_causal_hmm_features
from optimize_pipeline import add_engineered_features, fit_predict_dual_bundle


def mc_calm_eval(dates_arr, y_arr, p_arr, th, n_draws=1000, draw_dates=25, max_br=0.36):
    rng = np.random.default_rng(42)
    uniq = np.unique(dates_arr)
    date_idx = [np.where(dates_arr == d)[0] for d in uniq]
    precs, recs, scores = [], [], []
    for _ in range(n_draws * 4):
        pick = rng.choice(len(uniq), size=draw_dates, replace=False)
        idx = np.concatenate([date_idx[i] for i in pick])
        yt = y_arr[idx]
        if yt.mean() > max_br:
            continue
        yp = (p_arr[idx] >= th).astype(int)
        m = compute_metrics(yt, yp)
        precs.append(m["precision"])
        recs.append(m["recall"])
        scores.append(m["score"])
        if len(precs) >= n_draws:
            break
    if not precs:
        return {}
    precs = np.array(precs)
    return {
        "n_draws": len(precs),
        "pass_rate": round(float((precs > 0.60).mean()), 4),
        "mean_prec": round(float(precs.mean()), 4),
        "p10_prec": round(float(np.percentile(precs, 10)), 4),
        "mean_rec": round(float(np.mean(recs)), 4),
        "mean_score": round(float(np.mean(scores)), 4),
    }


def main():
    t0 = time.time()
    df_raw = load_raw_train()
    all_dates = sorted(df_raw["date"].unique().tolist())
    splits_wf = make_chronological_splits(all_dates, burn_in=27, n_folds=5)

    df_imp = apply_imputation(df_raw, "I2")
    df, _ = compute_all_features(df_imp)
    df = add_causal_hmm_features(df, splits_wf)
    df = add_engineered_features(df)

    # Feature sets
    a_base = [
        "prob_vix", "vix_zscore_smooth", "vix_zscore_diff", "vix_ratio_1m", "vix_ratio_3m",
        "prev_range_pct", "mkt_med_implied_daily_vol", "vix_rel_mkt",
        "prob_consensus", "prob_min", "vix_vs_gk20", "rank_consensus",
        "yf_prob_gk5", "yf_prob_gk20", "yf_q75_40", "yf_q80_60", "yf_moved_rate20",
        "indiavix", "nsei_rv5", "mkt_yf_moved5", "log_vol_ratio",
    ]
    b_base = [
        "yf_prob_gk5", "yf_prob_gk20", "yf_q75_40", "yf_q80_60", "yf_moved_rate20",
        "indiavix", "nsei_rv5", "mkt_yf_moved5", "log_vol_ratio",
        "prob_vix", "vix_zscore_smooth",
    ]

    a_ultra = [
        "prob_vix", "vix_zscore_smooth", "vix_ratio_1m", "prev_range_pct",
        "mkt_med_implied_daily_vol", "vix_rel_mkt", "prob_consensus", "rank_consensus",
        "yf_prob_gk5", "yf_prob_gk20", "yf_q75_40", "yf_moved_rate20",
        "indiavix", "log_vol_ratio",
    ]
    b_ultra = [
        "yf_prob_gk5", "yf_prob_gk20", "yf_q75_40", "yf_moved_rate20",
        "indiavix", "log_vol_ratio", "prob_vix", "vix_zscore_smooth",
    ]

    a_plus_orig = a_base + ["usvix", "yf_sys_vol", "yf_idio_vol", "indiavix_ma5_rat", "ixic_abs_ret1"]
    b_plus_orig = b_base + ["usvix", "yf_sys_vol", "yf_idio_vol", "indiavix_ma5_rat", "ixic_abs_ret1"]

    variants = [
        ("V1_P1_base", a_base, b_base, {"early_wt": 0.3, "use_lgb": True}, 0.0, False),
        ("V2_P1_nolgb", a_base, b_base, {"early_wt": 0.3, "use_lgb": False}, 0.0, False),
        ("V3_P1_ultra", a_ultra, b_ultra, {"early_wt": 0.3, "use_lgb": True}, 0.0, False),
        ("V4_P1_ultra_nolgb", a_ultra, b_ultra, {"early_wt": 0.3, "use_lgb": False}, 0.0, False),
        ("V5_P1_plus_orig", a_plus_orig, b_plus_orig, {"early_wt": 0.3, "use_lgb": True}, 0.0, False),
        ("V6_P1_base_R3_0.04", a_base, b_base, {"early_wt": 0.3, "use_lgb": True}, 0.04, False),
        ("V7_P1_base_R3_0.07", a_base, b_base, {"early_wt": 0.3, "use_lgb": True}, 0.07, False),
        ("V8_P1_ultra_R3_0.04", a_ultra, b_ultra, {"early_wt": 0.3, "use_lgb": True}, 0.04, False),
        ("V9_P1_base_Platt", a_base, b_base, {"early_wt": 0.3, "use_lgb": True}, 0.0, True),
    ]

    oof_mask = df["date"].isin([d for _, va in splits_wf for d in va]).values
    f25_mask = df["date"].isin([d for _, va in splits_wf[1:] for d in va]).values
    l25_dates = sorted(df["date"].unique())[-25:]
    l25_mask = df["date"].isin(l25_dates).values
    calm_cv_mask = (df["date"] >= "20260501").values

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=False)
    sgkf_splits = list(sgkf.split(df, df["moved_int"].values, df["date"].values))

    results = {}
    for vname, ac, bc, cfg, r3_gamma, use_platt in variants:
        oof_wf = np.zeros(len(df))
        for tr_dates, va_dates in splits_wf:
            df_tr = df[df["date"].isin(tr_dates)]
            df_va = df[df["date"].isin(va_dates)]
            va_idx = df["date"].isin(va_dates).values
            p_va = fit_predict_dual_bundle(df_tr, df_va, ac, bc, **cfg)
            if use_platt:
                tr_s = sorted(tr_dates)
                cut = max(15, int(len(tr_s) * 0.65))
                p_cal = fit_predict_dual_bundle(df_tr[df_tr["date"].isin(tr_s[:cut])], df_tr[df_tr["date"].isin(tr_s[cut:])], ac, bc, **cfg)
                y_cal = df_tr[df_tr["date"].isin(tr_s[cut:])]["moved_int"].values
                pl = LogisticRegression(C=1.0).fit(p_cal.reshape(-1, 1), y_cal)
                p_va = pl.predict_proba(p_va.reshape(-1, 1))[:, 1]
            oof_wf[va_idx] = p_va

        oof_cv = np.zeros(len(df))
        for tr_idx, va_idx in sgkf_splits:
            p_va = fit_predict_dual_bundle(df.iloc[tr_idx], df.iloc[va_idx], ac, bc, **cfg)
            if use_platt:
                # Temporal subset calibration inside fold
                df_tr = df.iloc[tr_idx]
                tr_s = sorted(df_tr["date"].unique())
                cut = max(15, int(len(tr_s) * 0.65))
                p_cal = fit_predict_dual_bundle(df_tr[df_tr["date"].isin(tr_s[:cut])], df_tr[df_tr["date"].isin(tr_s[cut:])], ac, bc, **cfg)
                y_cal = df_tr[df_tr["date"].isin(tr_s[cut:])]["moved_int"].values
                pl = LogisticRegression(C=1.0).fit(p_cal.reshape(-1, 1), y_cal)
                p_va = pl.predict_proba(p_va.reshape(-1, 1))[:, 1]
            oof_cv[va_idx] = p_va

        if r3_gamma > 0:
            shift = r3_gamma * (1.0 - df["p_regime_high_vol"].values)
            oof_wf = np.clip(oof_wf - shift, 0.0, 1.0)
            oof_cv = np.clip(oof_cv - shift, 0.0, 1.0)

        auc_wf = roc_auc_score(df.loc[oof_mask, "moved_int"], oof_wf[oof_mask])
        ap_wf = average_precision_score(df.loc[oof_mask, "moved_int"], oof_wf[oof_mask])
        auc_f25 = roc_auc_score(df.loc[f25_mask, "moved_int"], oof_wf[f25_mask])
        auc_cv = roc_auc_score(df["moved_int"], oof_cv)
        auc_cv_calm = roc_auc_score(df.loc[calm_cv_mask, "moved_int"], oof_cv[calm_cv_mask])

        print(f"\n=== {vname} | WF_AUC={auc_wf:.4f} WF_AP={ap_wf:.4f} F25_AUC={auc_f25:.4f} CV_All_AUC={auc_cv:.4f} CV_Calm_AUC={auc_cv_calm:.4f} ===")
        th_table = {}
        for th in [0.56, 0.58, 0.60, 0.62, 0.64, 0.66]:
            m_wf = compute_metrics(df.loc[oof_mask, "moved_int"].values, (oof_wf[oof_mask] >= th).astype(int))
            m_f25 = compute_metrics(df.loc[f25_mask, "moved_int"].values, (oof_wf[f25_mask] >= th).astype(int))
            m_l25 = compute_metrics(df.loc[l25_mask, "moved_int"].values, (oof_wf[l25_mask] >= th).astype(int))
            m_cv = compute_metrics(df["moved_int"].values, (oof_cv >= th).astype(int))
            m_cvc = compute_metrics(df.loc[calm_cv_mask, "moved_int"].values, (oof_cv[calm_cv_mask] >= th).astype(int))
            mc = mc_calm_eval(df["date"].values, df["moved_int"].values, oof_cv, th, n_draws=600)
            th_table[f"{th:.2f}"] = {"wf": m_wf, "f25": m_f25, "l25": m_l25, "cv": m_cv, "cvc": m_cvc, "mc": mc}
            print(f"  th={th:.2f} | WF:p={m_wf['precision']:.3f}/r={m_wf['recall']:.3f}/s={m_wf['score']:.3f} "
                  f"| F25:p={m_f25['precision']:.3f}/r={m_f25['recall']:.3f} "
                  f"| L25:p={m_l25['precision']:.3f}/r={m_l25['recall']:.3f} "
                  f"| CV_All:p={m_cv['precision']:.3f}/r={m_cv['recall']:.3f}/s={m_cv['score']:.3f} "
                  f"| MC_calm(pass={mc.get('pass_rate',0):.2f}, p={mc.get('mean_prec',0):.3f}, r={mc.get('mean_rec',0):.3f})")

        results[vname] = {
            "wf_auc": round(float(auc_wf), 4),
            "wf_ap": round(float(ap_wf), 4),
            "f25_auc": round(float(auc_f25), 4),
            "cv_all_auc": round(float(auc_cv), 4),
            "cv_calm_auc": round(float(auc_cv_calm), 4),
            "th_table": th_table,
        }

    out_path = os.path.join(ROOT, "results_v2", "p1_variants.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
