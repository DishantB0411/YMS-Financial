#!/usr/bin/env python3
"""Phase 5: Fine-grained ablation & precision-constrained threshold tuning
on our top candidate pipelines (V3_P1_ultra, V4_P1_ultra_nolgb, V8_P1_ultra_R3).

Evaluates:
- Full 5-fold chronological walk-forward (70 OOF dates, May-Oct) + per-fold breakdown
- Final held-out chronological block (last 25 training dates)
- 5-fold StratifiedGroupKFold (All 97 dates + May-Oct 69 dates)
- 1,000 Monte Carlo 25-date calm subsamples (move_rate <= 0.36)
- Threshold sweep tau in [0.35, 0.85] filtering for precision >= 0.68 on WF and MC_calm
"""
import json, math, os, sys, time, warnings
import numpy as np
import pandas as pd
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
from test_p1_variants import mc_calm_eval


def main():
    t0 = time.time()
    df_raw = load_raw_train()
    all_dates = sorted(df_raw["date"].unique().tolist())
    splits_wf = make_chronological_splits(all_dates, burn_in=27, n_folds=5)

    df_imp = apply_imputation(df_raw, "I2")
    df, _ = compute_all_features(df_imp)
    df = add_causal_hmm_features(df, splits_wf)
    df = add_engineered_features(df)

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
    a_ultra_plus = a_ultra + ["yf_q80_60", "nsei_rv5", "mkt_yf_moved5"]
    b_ultra_plus = b_ultra + ["yf_q80_60", "nsei_rv5", "mkt_yf_moved5"]

    candidates = [
        ("C1_ultra_nolgb_R3_0.00", a_ultra, b_ultra, {"early_wt": 0.3, "use_lgb": False}, 0.00),
        ("C2_ultra_nolgb_R3_0.02", a_ultra, b_ultra, {"early_wt": 0.3, "use_lgb": False}, 0.02),
        ("C3_ultra_nolgb_R3_0.03", a_ultra, b_ultra, {"early_wt": 0.3, "use_lgb": False}, 0.03),
        ("C4_ultra_nolgb_R3_0.04", a_ultra, b_ultra, {"early_wt": 0.3, "use_lgb": False}, 0.04),
        ("C5_ultra_lgb_R3_0.02",   a_ultra, b_ultra, {"early_wt": 0.3, "use_lgb": True},  0.02),
        ("C6_ultra_lgb_R3_0.04",   a_ultra, b_ultra, {"early_wt": 0.3, "use_lgb": True},  0.04),
        ("C7_ultraplus_nolgb_R3_0.03", a_ultra_plus, b_ultra_plus, {"early_wt": 0.3, "use_lgb": False}, 0.03),
        ("C8_ultraplus_lgb_R3_0.03",   a_ultra_plus, b_ultra_plus, {"early_wt": 0.3, "use_lgb": True},  0.03),
    ]

    oof_mask = df["date"].isin([d for _, va in splits_wf for d in va]).values
    l25_dates = sorted(df["date"].unique())[-25:]
    l25_mask = df["date"].isin(l25_dates).values
    calm_cv_mask = (df["date"] >= "20260501").values
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=False)
    sgkf_splits = list(sgkf.split(df, df["moved_int"].values, df["date"].values))

    summary = {}
    for cname, ac, bc, cfg, r3_gamma in candidates:
        oof_wf = np.zeros(len(df))
        for tr_dates, va_dates in splits_wf:
            va_idx = df["date"].isin(va_dates).values
            oof_wf[va_idx] = fit_predict_dual_bundle(df[df["date"].isin(tr_dates)], df[df["date"].isin(va_dates)], ac, bc, **cfg)

        oof_cv = np.zeros(len(df))
        for tr_idx, va_idx in sgkf_splits:
            oof_cv[va_idx] = fit_predict_dual_bundle(df.iloc[tr_idx], df.iloc[va_idx], ac, bc, **cfg)

        if r3_gamma > 0:
            shift = r3_gamma * (1.0 - df["p_regime_high_vol"].values)
            oof_wf = np.clip(oof_wf - shift, 0.0, 1.0)
            oof_cv = np.clip(oof_cv - shift, 0.0, 1.0)

        y_wf = df.loc[oof_mask, "moved_int"].values
        p_wf = oof_wf[oof_mask]
        auc_wf = roc_auc_score(y_wf, p_wf)
        ap_wf = average_precision_score(y_wf, p_wf)

        # Threshold sweep on WF in [0.35, 0.85]
        sweep = []
        for th in np.arange(0.35, 0.86, 0.01):
            m = compute_metrics(y_wf, (p_wf >= th).astype(int))
            m["threshold"] = round(float(th), 2)
            sweep.append(m)

        best_ge68 = max([s for s in sweep if s["precision"] >= 0.68], key=lambda x: x["score"], default=None)
        best_ge65 = max([s for s in sweep if s["precision"] >= 0.65], key=lambda x: x["score"], default=None)

        print(f"\n=== {cname} | WF_AUC={auc_wf:.4f} WF_AP={ap_wf:.4f} | "
              f"WF>=0.68:{best_ge68['threshold'] if best_ge68 else 'N/A'}(p={best_ge68['precision'] if best_ge68 else 0:.3f},r={best_ge68['recall'] if best_ge68 else 0:.3f},s={best_ge68['score'] if best_ge68 else 0:.3f}) "
              f"| WF>=0.65:{best_ge65['threshold'] if best_ge65 else 'N/A'}(p={best_ge65['precision'] if best_ge65 else 0:.3f},r={best_ge65['recall'] if best_ge65 else 0:.3f},s={best_ge65['score'] if best_ge65 else 0:.3f}) ===")

        th_rows = {}
        for th in [0.59, 0.60, 0.61, 0.62, 0.63, 0.64]:
            m_wf = compute_metrics(y_wf, (p_wf >= th).astype(int))
            m_l25 = compute_metrics(df.loc[l25_mask, "moved_int"].values, (oof_wf[l25_mask] >= th).astype(int))
            m_cv = compute_metrics(df["moved_int"].values, (oof_cv >= th).astype(int))
            m_cvc = compute_metrics(df.loc[calm_cv_mask, "moved_int"].values, (oof_cv[calm_cv_mask] >= th).astype(int))
            mc = mc_calm_eval(df["date"].values, df["moved_int"].values, oof_cv, th, n_draws=1000)
            th_rows[f"{th:.2f}"] = {"wf": m_wf, "l25": m_l25, "cv_all": m_cv, "cv_calm": m_cvc, "mc_calm": mc}
            print(f"  th={th:.2f} | WF:p={m_wf['precision']:.3f}/r={m_wf['recall']:.3f}/s={m_wf['score']:.3f} "
                  f"| L25:p={m_l25['precision']:.3f}/r={m_l25['recall']:.3f} "
                  f"| CV_Calm:p={m_cvc['precision']:.3f}/r={m_cvc['recall']:.3f} "
                  f"| CV_All:p={m_cv['precision']:.3f}/r={m_cv['recall']:.3f}/s={m_cv['score']:.3f} "
                  f"| MC(pass={mc.get('pass_rate',0):.3f}, p={mc.get('mean_prec',0):.3f}, p10={mc.get('p10_prec',0):.3f}, r={mc.get('mean_rec',0):.3f}, s={mc.get('mean_score',0):.3f})")

        # Per-fold WF breakdown at best_ge65 threshold (or 0.62)
        chk_th = best_ge68["threshold"] if best_ge68 and best_ge68["recall"] >= 0.04 else (best_ge65["threshold"] if best_ge65 else 0.62)
        fold_stats = []
        for fi, (_, va_dates) in enumerate(splits_wf):
            va_idx = df["date"].isin(va_dates).values
            mf = compute_metrics(df.loc[va_idx, "moved_int"].values, (oof_wf[va_idx] >= chk_th).astype(int))
            fold_stats.append({
                "fold": fi + 1, "val_range": f"{va_dates[0]}..{va_dates[-1]}",
                "base_rate": mf["base_rate"], "prec": mf["precision"], "rec": mf["recall"],
                "score": mf["score"], "tp": mf["tp"], "fp": mf["fp"], "pos_rate": mf["pos_rate"],
            })

        summary[cname] = {
            "wf_auc": round(float(auc_wf), 4),
            "wf_ap": round(float(ap_wf), 4),
            "wf_best_ge68": best_ge68,
            "wf_best_ge65": best_ge65,
            "chk_th": chk_th,
            "fold_stats": fold_stats,
            "th_rows": th_rows,
        }

    out_path = os.path.join(ROOT, "results_v2", "phase5_threshold_tuning.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
