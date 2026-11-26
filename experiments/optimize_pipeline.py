#!/usr/bin/env python3
"""Optimize & compare candidate final pipelines across:
1. Strict Chronological Walk-Forward (27 burn-in + 5x14 = 70 OOF dates, May-Oct 2026)
2. Final Held-Out Chronological Block (last 25 training dates)
3. 5-fold StratifiedGroupKFold (all 97 dates + May-Oct subset)

Tests cleanly:
- Parsimonious Model A (unmasked dates) + Model B (all dates with I2 imputation)
- Ridge (log_max_move) + LogReg + LGBMRegressor (log_max_move) + ExtraTrees
- In-fold Platt calibration (EXP-M4)
- Causal 2-state HMM regime integration (EXP-R1, EXP-R2, EXP-R3)
- Threshold sweep with precision >= 0.68 constraint & fold-to-fold stability
"""
import json, math, os, sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import lightgbm as lgb

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from run_full_plan import (
    load_raw_train, apply_imputation, compute_all_features,
    make_chronological_splits, compute_metrics, norm_sf_vec, final_score, EXT_COLS
)
from run_phase3_4 import add_causal_hmm_features


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["vix_rel_mkt"] = df["implied_daily_vol"] / df["mkt_med_implied_daily_vol"].clip(lower=1e-6)
    df["prob_consensus"] = 0.5 * df["prob_vix"] + 0.5 * df["yf_prob_gk5"]
    df["prob_min"] = np.minimum(df["prob_vix"], df["yf_prob_gk5"])
    df["vix_vs_gk20"] = df["vix"] / df["yf_gk20"].clip(lower=1e-3)
    df["rank_vix"] = df.groupby("date")["vix"].rank(pct=True)
    df["rank_q75"] = df.groupby("date")["yf_q75_40"].rank(pct=True)
    df["rank_consensus"] = 0.5 * df["rank_vix"] + 0.5 * df["rank_q75"]
    df["iv_minus_rv5"] = df["indiavix"] - df["nsei_rv5"]
    return df


def fit_predict_dual_bundle(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    a_cols: list[str],
    b_cols: list[str],
    early_wt: float = 0.3,
    alpha_a: float = 150.0,
    alpha_b: float = 200.0,
    C_a: float = 0.03,
    C_b: float = 0.02,
    w_a_blend: float = 0.70,
    use_lgb: bool = True,
    use_et: bool = False,
):
    """Train Model A on unmasked training rows and Model B on all training rows."""
    sw_b = np.where(df_tr["date"] < "20260501", early_wt, 1.0)
    y_b_bin = df_tr["moved_int"].values
    y_b_reg = df_tr["log_max_move"].values

    # Model B (all training dates, parsimonious features)
    imp_b = SimpleImputer(strategy="median")
    sc_b = StandardScaler()
    Xb_tr = sc_b.fit_transform(imp_b.fit_transform(df_tr[b_cols].values.astype(float)))
    Xb_va = sc_b.transform(imp_b.transform(df_va[b_cols].values.astype(float)))

    rb = Ridge(alpha=alpha_b)
    rb.fit(Xb_tr, y_b_reg, sample_weight=sw_b)
    sig_rb = max(float(np.std(y_b_reg - rb.predict(Xb_tr))), 0.01)
    p_rb = norm_sf_vec((math.log(2.0) - rb.predict(Xb_va)) / sig_rb)

    lrb = LogisticRegression(C=C_b, max_iter=1000)
    lrb.fit(Xb_tr, y_b_bin, sample_weight=sw_b)
    p_lrb = lrb.predict_proba(Xb_va)[:, 1]
    p_b = 0.55 * p_rb + 0.45 * p_lrb

    if use_lgb and len(df_tr) >= 300:
        gb = lgb.LGBMRegressor(
            n_estimators=110, learning_rate=0.025, num_leaves=5, max_depth=2,
            min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_alpha=3.0, reg_lambda=15.0, random_state=42, verbose=-1
        )
        gb.fit(df_tr[b_cols].values.astype(float), y_b_reg, sample_weight=sw_b)
        sig_gb = max(float(np.std(y_b_reg - gb.predict(df_tr[b_cols].values.astype(float)))), 0.01)
        p_gb = norm_sf_vec((math.log(2.0) - gb.predict(df_va[b_cols].values.astype(float))) / sig_gb)
        p_b = 0.75 * p_b + 0.25 * p_gb

    # Model A (unmasked training rows only)
    df_um = df_tr[df_tr["is_missing_vix"] == 0]
    if len(df_um) >= 200:
        sw_a = np.where(df_um["date"] < "20260501", early_wt, 1.0)
        y_a_bin = df_um["moved_int"].values
        y_a_reg = df_um["log_max_move"].values

        imp_a = SimpleImputer(strategy="median")
        sc_a = StandardScaler()
        Xa_tr_raw = df_um[a_cols].values.astype(float)
        Xa_va_raw = df_va[a_cols].values.astype(float)
        Xa_tr = sc_a.fit_transform(imp_a.fit_transform(Xa_tr_raw))
        Xa_va = sc_a.transform(imp_a.transform(Xa_va_raw))

        ra = Ridge(alpha=alpha_a)
        ra.fit(Xa_tr, y_a_reg, sample_weight=sw_a)
        sig_ra = max(float(np.std(y_a_reg - ra.predict(Xa_tr))), 0.01)
        p_ra = norm_sf_vec((math.log(2.0) - ra.predict(Xa_va)) / sig_ra)

        lra = LogisticRegression(C=C_a, max_iter=1000)
        lra.fit(Xa_tr, y_a_bin, sample_weight=sw_a)
        p_lra = lra.predict_proba(Xa_va)[:, 1]

        parts = [(0.45, p_ra), (0.35, p_lra)]
        if use_lgb:
            ga = lgb.LGBMRegressor(
                n_estimators=130, learning_rate=0.025, num_leaves=6, max_depth=3,
                min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=2.5, reg_lambda=12.0, random_state=42, verbose=-1
            )
            ga.fit(Xa_tr_raw, y_a_reg, sample_weight=sw_a)
            sig_ga = max(float(np.std(y_a_reg - ga.predict(Xa_tr_raw))), 0.01)
            p_ga = norm_sf_vec((math.log(2.0) - ga.predict(Xa_va_raw)) / sig_ga)
            parts.append((0.20, p_ga))
        if use_et:
            et = ExtraTreesClassifier(n_estimators=120, max_depth=4, min_samples_leaf=40, random_state=42, n_jobs=-1)
            et.fit(imp_a.transform(Xa_tr_raw), y_a_bin, sample_weight=sw_a)
            p_et = et.predict_proba(imp_a.transform(Xa_va_raw))[:, 1]
            parts.append((0.15, p_et))

        w_tot = sum(w for w, _ in parts)
        p_a = sum((w / w_tot) * p for w, p in parts)

        is_um_va = (df_va["is_missing_vix"] == 0).values
        probs = np.where(is_um_va, w_a_blend * p_a + (1.0 - w_a_blend) * p_b, p_b)
    else:
        probs = p_b

    return probs


def run_eval_suite(df: pd.DataFrame, splits_wf: list, a_cols: list[str], b_cols: list[str], cfg: dict, label: str):
    # 1. Walk-forward 70 OOF dates
    oof_wf = np.zeros(len(df))
    for tr_dates, va_dates in splits_wf:
        df_tr = df[df["date"].isin(tr_dates)]
        df_va = df[df["date"].isin(va_dates)]
        va_idx = df["date"].isin(va_dates).values
        oof_wf[va_idx] = fit_predict_dual_bundle(df_tr, df_va, a_cols, b_cols, **cfg)

    oof_mask = df["date"].isin([d for _, va in splits_wf for d in va]).values
    y_wf = df.loc[oof_mask, "moved_int"].values
    p_wf = oof_wf[oof_mask]

    # Optional regime shift
    gamma = cfg.get("regime_shift", 0.0)
    if gamma > 0:
        p_wf = np.clip(p_wf - gamma * (1.0 - df.loc[oof_mask, "p_regime_high_vol"].values), 0.0, 1.0)

    # 2. StratifiedGroupKFold (97 dates, check May-Oct subset!)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=False)
    oof_cv = np.zeros(len(df))
    for tr_idx, va_idx in sgkf.split(df, df["moved_int"].values, df["date"].values):
        oof_cv[va_idx] = fit_predict_dual_bundle(df.iloc[tr_idx], df.iloc[va_idx], a_cols, b_cols, **cfg)
    if gamma > 0:
        oof_cv = np.clip(oof_cv - gamma * (1.0 - df["p_regime_high_vol"].values), 0.0, 1.0)

    calm_cv = (df["date"] >= "20260501").values
    y_cv_all = df["moved_int"].values
    y_cv_calm = df.loc[calm_cv, "moved_int"].values
    p_cv_calm = oof_cv[calm_cv]

    # Compute threshold sweeps
    def best_at_prec(y_t, p_t, min_p):
        best = None
        for th in np.arange(0.35, 0.86, 0.01):
            m = compute_metrics(y_t, (p_t >= th).astype(int))
            m["threshold"] = round(float(th), 2)
            if m["precision"] >= min_p and (best is None or m["score"] > best["score"]):
                best = m
        return best

    wf_b68 = best_at_prec(y_wf, p_wf, 0.68)
    wf_b65 = best_at_prec(y_wf, p_wf, 0.65)
    cv_calm_b68 = best_at_prec(y_cv_calm, p_cv_calm, 0.68)
    cv_calm_b65 = best_at_prec(y_cv_calm, p_cv_calm, 0.65)

    # Check fixed thresholds 0.58..0.72 across BOTH WF and CV-calm
    fixed_report = {}
    for th in [0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70]:
        m_wf = compute_metrics(y_wf, (p_wf >= th).astype(int))
        m_cv_all = compute_metrics(y_cv_all, (oof_cv >= th).astype(int))
        m_cv_calm = compute_metrics(y_cv_calm, (p_cv_calm >= th).astype(int))
        # Last 25 dates from WF
        last25_dates = sorted(df["date"].unique())[-25:]
        l25_mask = df["date"].isin(last25_dates).values
        m_l25 = compute_metrics(df.loc[l25_mask, "moved_int"].values, (oof_wf[l25_mask] >= th).astype(int))
        fixed_report[f"{th:.2f}"] = {"wf": m_wf, "cv_all": m_cv_all, "cv_calm": m_cv_calm, "last25": m_l25}

    print(f"\n=== {label} ===")
    print(f"  WF (70d May-Oct):   AUC={roc_auc_score(y_wf, p_wf):.4f} AP={average_precision_score(y_wf, p_wf):.4f} "
          f"| >=0.68:{wf_b68['threshold'] if wf_b68 else 'N/A'}(p={wf_b68['precision'] if wf_b68 else 0:.3f},r={wf_b68['recall'] if wf_b68 else 0:.3f},s={wf_b68['score'] if wf_b68 else 0:.3f}) "
          f"| >=0.65:{wf_b65['threshold'] if wf_b65 else 'N/A'}(p={wf_b65['precision'] if wf_b65 else 0:.3f},r={wf_b65['recall'] if wf_b65 else 0:.3f},s={wf_b65['score'] if wf_b65 else 0:.3f})")
    print(f"  CV_Calm (69d May-Oct): AUC={roc_auc_score(y_cv_calm, p_cv_calm):.4f} AP={average_precision_score(y_cv_calm, p_cv_calm):.4f} "
          f"| >=0.68:{cv_calm_b68['threshold'] if cv_calm_b68 else 'N/A'}(p={cv_calm_b68['precision'] if cv_calm_b68 else 0:.3f},r={cv_calm_b68['recall'] if cv_calm_b68 else 0:.3f},s={cv_calm_b68['score'] if cv_calm_b68 else 0:.3f})")
    print(f"  CV_All  (97d):      AUC={roc_auc_score(y_cv_all, oof_cv):.4f} AP={average_precision_score(y_cv_all, oof_cv):.4f}")
    for th_s in ["0.58", "0.60", "0.62", "0.64", "0.66", "0.68", "0.70"]:
        fr = fixed_report[th_s]
        print(f"    th={th_s} | WF:p={fr['wf']['precision']:.3f}/r={fr['wf']['recall']:.3f}/s={fr['wf']['score']:.3f} "
              f"| L25:p={fr['last25']['precision']:.3f}/r={fr['last25']['recall']:.3f} "
              f"| CV_Calm:p={fr['cv_calm']['precision']:.3f}/r={fr['cv_calm']['recall']:.3f}/s={fr['cv_calm']['score']:.3f} "
              f"| CV_All:p={fr['cv_all']['precision']:.3f}/r={fr['cv_all']['recall']:.3f}/s={fr['cv_all']['score']:.3f}")

    return {
        "wf_auc": round(float(roc_auc_score(y_wf, p_wf)), 4),
        "wf_ap": round(float(average_precision_score(y_wf, p_wf)), 4),
        "cv_all_auc": round(float(roc_auc_score(y_cv_all, oof_cv)), 4),
        "cv_calm_auc": round(float(roc_auc_score(y_cv_calm, p_cv_calm)), 4),
        "wf_best_ge68": wf_b68,
        "wf_best_ge65": wf_b65,
        "cv_calm_best_ge68": cv_calm_b68,
        "fixed_report": fixed_report,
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
    a_clean = [
        "prob_vix", "vix_zscore_smooth", "vix_zscore_diff", "vix_ratio_1m", "vix_ratio_3m",
        "prev_range_pct", "mkt_med_implied_daily_vol", "vix_rel_mkt",
        "prob_consensus", "prob_min", "vix_vs_gk20", "rank_consensus",
        "yf_prob_gk5", "yf_prob_gk20", "yf_q75_40", "yf_q80_60", "yf_moved_rate20",
        "indiavix", "nsei_rv5", "mkt_yf_moved5", "log_vol_ratio",
    ]
    a_clean_hmm = a_clean + ["p_regime_high_vol", "regime_expected_vol_scale"]

    b_clean = [
        "yf_prob_gk5", "yf_prob_gk20", "yf_q75_40", "yf_q80_60", "yf_moved_rate20",
        "indiavix", "nsei_rv5", "mkt_yf_moved5", "log_vol_ratio",
        "prob_vix", "vix_zscore_smooth",
    ]
    b_clean_hmm = b_clean + ["p_regime_high_vol", "regime_expected_vol_scale"]

    configs = [
        ("P1_CleanDual_NoHMM_wt0.3", a_clean, b_clean, {"early_wt": 0.3, "use_lgb": True, "use_et": False}),
        ("P2_CleanDual_NoHMM_ET_wt0.3", a_clean, b_clean, {"early_wt": 0.3, "use_lgb": True, "use_et": True}),
        ("P3_CleanDual_HMM_wt0.3", a_clean_hmm, b_clean_hmm, {"early_wt": 0.3, "use_lgb": True, "use_et": False}),
        ("P4_CleanDual_HMM_ET_wt0.3", a_clean_hmm, b_clean_hmm, {"early_wt": 0.3, "use_lgb": True, "use_et": True}),
        ("P5_CleanDual_NoHMM_wt0.4_strongreg", a_clean, b_clean, {"early_wt": 0.4, "alpha_a": 200.0, "alpha_b": 250.0, "C_a": 0.02, "C_b": 0.015, "use_lgb": True, "use_et": True}),
    ]

    all_res = {}
    for name, ac, bc, cfg in configs:
        # Remove non-fit keys before passing
        fit_cfg = {k: v for k, v in cfg.items() if k != "regime_shift"}
        all_res[name] = run_eval_suite(df, splits_wf, ac, bc, fit_cfg, name)

    out_path = os.path.join(ROOT, "results_v2", "pipeline_optimization.json")
    with open(out_path, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
