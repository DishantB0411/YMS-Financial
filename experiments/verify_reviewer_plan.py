#!/usr/bin/env python3
"""Verify Reviewer's Revised Plan strictly on the 97 training dates (70 OOF chronological WF):
1. Clean exit-0 diagnostics (daily moved fraction variance & train missingness)
2. Add-one ablations on lean_8 (+usvix, +ixic_abs_ret1, +yf_gap1, +vix_rel_mkt)
3. 2-Stage HAR-X Linear Model (Day-level 4-feature logit + Stock-level cross-sectional model)
4. Matched flag-rate comparison (top 5%, 8%, 10%, 12%) with 2,000-rep day-block bootstrap 95% CIs
   comparing: C5 (current deployed), lean_8, and 2-Stage HAR-X Linear.
"""
import glob, math, os, sys, warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from features import A_COLS, B_COLS, HMM_COLS, build_causal_features, fit_causal_hmm_2state, forward_filter_hmm


def score_fn(p, r):
    return math.sqrt(1.0 / (0.75 / p + 0.25 / r)) if p > 0 and r > 0 else 0.0


def metrics(yt, yp):
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    return {"precision": p, "recall": r, "score": score_fn(p, r), "tp": tp, "fp": fp}


def norm_sf(z):
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    return np.array([0.5 * math.erfc(float(v) * inv_sqrt2) for v in z], dtype=float)


def day_block_bootstrap(dates_arr, y_true, probs_dict, flag_rate, n_boot=2000, seed=42):
    """Day-block bootstrap (resampling the 70 OOF dates with replacement) at matched flag rate."""
    rng = np.random.default_rng(seed)
    uniq_dates = np.unique(dates_arr)
    date_indices = [np.where(dates_arr == d)[0] for d in uniq_dates]
    n_d = len(uniq_dates)

    # Pre-threshold each model at exact matched flag_rate on the 70 OOF dates
    preds_dict = {}
    point_stats = {}
    for mname, p in probs_dict.items():
        th = np.quantile(p, 1.0 - flag_rate)
        yp = (p >= th).astype(int)
        preds_dict[mname] = yp
        point_stats[mname] = metrics(y_true, yp)

    boot_samples = {m: {"prec": [], "rec": [], "score": []} for m in probs_dict}
    diff_samples = {m: {"d_prec": [], "d_score": [], "d_auc": []} for m in probs_dict if m != "C5"}

    for _ in range(n_boot):
        pick = rng.integers(0, n_d, size=n_d)
        idx = np.concatenate([date_indices[i] for i in pick])
        yt = y_true[idx]
        for mname in probs_dict:
            m = metrics(yt, preds_dict[mname][idx])
            boot_samples[mname]["prec"].append(m["precision"])
            boot_samples[mname]["rec"].append(m["recall"])
            boot_samples[mname]["score"].append(m["score"])
        # Paired differences vs C5
        c5_m = metrics(yt, preds_dict["C5"][idx])
        c5_auc = roc_auc_score(yt, probs_dict["C5"][idx])
        for mname in diff_samples:
            mm = metrics(yt, preds_dict[mname][idx])
            m_auc = roc_auc_score(yt, probs_dict[mname][idx])
            diff_samples[mname]["d_prec"].append(mm["precision"] - c5_m["precision"])
            diff_samples[mname]["d_score"].append(mm["score"] - c5_m["score"])
            diff_samples[mname]["d_auc"].append(m_auc - c5_auc)

    out = {}
    for mname in probs_dict:
        ps = point_stats[mname]
        pr_ci = np.percentile(boot_samples[mname]["prec"], [2.5, 97.5])
        sc_ci = np.percentile(boot_samples[mname]["score"], [2.5, 97.5])
        out[mname] = {
            "prec": round(ps["precision"], 4),
            "prec_ci": [round(float(pr_ci[0]), 4), round(float(pr_ci[1]), 4)],
            "rec": round(ps["recall"], 4),
            "score": round(ps["score"], 4),
            "score_ci": [round(float(sc_ci[0]), 4), round(float(sc_ci[1]), 4)],
        }
        if mname in diff_samples:
            dp_ci = np.percentile(diff_samples[mname]["d_prec"], [2.5, 97.5])
            ds_ci = np.percentile(diff_samples[mname]["d_score"], [2.5, 97.5])
            da_ci = np.percentile(diff_samples[mname]["d_auc"], [2.5, 97.5])
            out[mname]["diff_vs_C5_prec_ci"] = [round(float(dp_ci[0]), 4), round(float(dp_ci[1]), 4)]
            out[mname]["diff_vs_C5_score_ci"] = [round(float(ds_ci[0]), 4), round(float(ds_ci[1]), 4)]
            out[mname]["diff_vs_C5_auc_ci"] = [round(float(da_ci[0]), 4), round(float(da_ci[1]), 4)]
    return out


def fit_predict_c5(df_tr, df_va, hmm_spec, p_high_map):
    early_wt = 0.3
    sw_b = np.where(df_tr["date"] < "20260501", early_wt, 1.0)
    yb_b = df_tr["moved_int"].values
    yb_r = df_tr["log_max_move"].values

    imp_b = SimpleImputer(strategy="median"); sc_b = StandardScaler()
    Xb_tr = sc_b.fit_transform(imp_b.fit_transform(df_tr[B_COLS].values.astype(float)))
    Xb_va = sc_b.transform(imp_b.transform(df_va[B_COLS].values.astype(float)))
    rb = Ridge(alpha=200.0).fit(Xb_tr, yb_r, sample_weight=sw_b)
    sig_rb = max(float(np.std(yb_r - rb.predict(Xb_tr))), 0.01)
    p_rb = norm_sf((math.log(2.0) - rb.predict(Xb_va)) / sig_rb)
    lrb = LogisticRegression(C=0.02, max_iter=1000).fit(Xb_tr, yb_b, sample_weight=sw_b)
    p_lrb = lrb.predict_proba(Xb_va)[:, 1]
    gb = lgb.LGBMRegressor(
        n_estimators=110, learning_rate=0.025, num_leaves=5, max_depth=2,
        min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_alpha=3.0, reg_lambda=15.0, random_state=42, verbose=-1
    ).fit(df_tr[B_COLS].values.astype(float), yb_r, sample_weight=sw_b)
    sig_gb = max(float(np.std(yb_r - gb.predict(df_tr[B_COLS].values.astype(float)))), 0.01)
    p_gb = norm_sf((math.log(2.0) - gb.predict(df_va[B_COLS].values.astype(float))) / sig_gb)
    p_b = 0.4125 * p_rb + 0.3375 * p_lrb + 0.25 * p_gb

    df_um = df_tr[df_tr["is_missing_vix"] == 0]
    sw_a = np.where(df_um["date"] < "20260501", early_wt, 1.0)
    ya_b = df_um["moved_int"].values; ya_r = df_um["log_max_move"].values
    imp_a = SimpleImputer(strategy="median"); sc_a = StandardScaler()
    Xa_tr = sc_a.fit_transform(imp_a.fit_transform(df_um[A_COLS].values.astype(float)))
    Xa_va = sc_a.transform(imp_a.transform(df_va[A_COLS].values.astype(float)))
    ra = Ridge(alpha=150.0).fit(Xa_tr, ya_r, sample_weight=sw_a)
    sig_ra = max(float(np.std(ya_r - ra.predict(Xa_tr))), 0.01)
    p_ra = norm_sf((math.log(2.0) - ra.predict(Xa_va)) / sig_ra)
    lra = LogisticRegression(C=0.03, max_iter=1000).fit(Xa_tr, ya_b, sample_weight=sw_a)
    p_lra = lra.predict_proba(Xa_va)[:, 1]
    ga = lgb.LGBMRegressor(
        n_estimators=130, learning_rate=0.025, num_leaves=6, max_depth=3,
        min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_alpha=2.5, reg_lambda=12.0, random_state=42, verbose=-1
    ).fit(df_um[A_COLS].values.astype(float), ya_r, sample_weight=sw_a)
    sig_ga = max(float(np.std(ya_r - ga.predict(df_um[A_COLS].values.astype(float)))), 0.01)
    p_ga = norm_sf((math.log(2.0) - ga.predict(df_va[A_COLS].values.astype(float))) / sig_ga)
    p_a = 0.45 * p_ra + 0.35 * p_lra + 0.20 * p_ga

    is_um = (df_va["is_missing_vix"] == 0).values
    probs = np.where(is_um, 0.70 * p_a + 0.30 * p_b, p_b)
    p_hi = df_va["date"].map(p_high_map).values
    return np.clip(probs - 0.02 * (1.0 - p_hi), 0.0, 1.0)


def fit_predict_linear(df_tr, df_va, cols, early_wt=0.3, C=0.03, alpha=150.0):
    imp = SimpleImputer(strategy="median"); sc = StandardScaler()
    Xtr = sc.fit_transform(imp.fit_transform(df_tr[cols].values.astype(float)))
    Xva = sc.transform(imp.transform(df_va[cols].values.astype(float)))
    sw = np.where(df_tr["date"] < "20260501", early_wt, 1.0)
    yb = df_tr["moved_int"].values; yr = df_tr["log_max_move"].values
    lr = LogisticRegression(C=C, max_iter=1000).fit(Xtr, yb, sample_weight=sw)
    rg = Ridge(alpha=alpha).fit(Xtr, yr, sample_weight=sw)
    sig = max(float(np.std(yr - rg.predict(Xtr))), 0.01)
    p_rg = norm_sf((math.log(2.0) - rg.predict(Xva)) / sig)
    return 0.5 * lr.predict_proba(Xva)[:, 1] + 0.5 * p_rg


def fit_predict_two_stage_harx(df_tr, df_va, day_cols, stock_cols, day_alpha=10.0, stock_C=0.05):
    """2-Stage HAR-X Linear Model:
    Stage 1 (Day-level, 1 row per date): Ridge on logit(daily_moved_frac) using 4 market features.
    Stage 2 (Stock-level): LogisticRegression using Stage-1 day_logit + stock-level features.
    """
    # Stage 1: fit on daily rows of df_tr
    daily_tr = df_tr.groupby("date").agg(
        moved_frac=("moved_int", "mean"),
        **{c: (c, "first") for c in day_cols},
    ).sort_index()
    y_day_logit = np.log(np.clip(daily_tr["moved_frac"].values, 0.04, 0.96) / (1.0 - np.clip(daily_tr["moved_frac"].values, 0.04, 0.96)))
    imp_d = SimpleImputer(strategy="median"); sc_d = StandardScaler()
    Xd_tr = sc_d.fit_transform(imp_d.fit_transform(daily_tr[day_cols].values.astype(float)))
    day_reg = Ridge(alpha=day_alpha).fit(Xd_tr, y_day_logit)

    # Predict day_logit for all train & val rows
    daily_va = df_va.groupby("date")[day_cols].first().sort_index()
    Xd_va = sc_d.transform(imp_d.transform(daily_va[day_cols].values.astype(float)))
    day_logit_map = dict(zip(daily_tr.index, day_reg.predict(Xd_tr)))
    day_logit_map.update(dict(zip(daily_va.index, day_reg.predict(Xd_va))))

    df_tr = df_tr.copy(); df_va = df_va.copy()
    df_tr["day_logit_pred"] = df_tr["date"].map(day_logit_map)
    df_va["day_logit_pred"] = df_va["date"].map(day_logit_map)

    s_cols = ["day_logit_pred"] + stock_cols
    imp_s = SimpleImputer(strategy="median"); sc_s = StandardScaler()
    Xs_tr = sc_s.fit_transform(imp_s.fit_transform(df_tr[s_cols].values.astype(float)))
    Xs_va = sc_s.transform(imp_s.transform(df_va[s_cols].values.astype(float)))

    lr = LogisticRegression(C=stock_C, max_iter=1000).fit(Xs_tr, df_tr["moved_int"].values)
    rg = Ridge(alpha=150.0).fit(Xs_tr, df_tr["log_max_move"].values)
    sig = max(float(np.std(df_tr["log_max_move"].values - rg.predict(Xs_tr))), 0.01)
    p_rg = norm_sf((math.log(2.0) - rg.predict(Xs_va)) / sig)
    return 0.5 * lr.predict_proba(Xs_va)[:, 1] + 0.5 * p_rg


def main():
    labels = pd.read_csv(os.path.join(ROOT, "data", "train_labels.csv"), dtype={"date": str})
    labels["moved_int"] = labels["moved"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    labels["log_max_move"] = np.log(np.clip(labels["max_move_pct"].values, 0.05, 25.0))
    info = pd.concat(
        [pd.read_csv(p, dtype={"date": str, "vix_asof": str}) for p in sorted(glob.glob(os.path.join(ROOT, "data", "historical_info", "*_n50.info.csv")))],
        ignore_index=True,
    )
    user_df = pd.read_csv(os.path.join(ROOT, "user_historical_info.csv"), dtype={"date": str})

    # 1. Clean diagnostics on train only
    daily_m = labels.groupby("date")["moved_int"].mean().sort_index()
    print("=== 1. Clean Exit-0 Diagnostics (97 Train Dates) ===")
    print(f"Daily moved fraction: mean={daily_m.mean():.4f} std={daily_m.std():.4f} min={daily_m.min():.4f} max={daily_m.max():.4f} lag1_autocorr={daily_m.autocorr(1):.4f}")

    feat_df = build_causal_features(info, user_df)
    df = labels.merge(feat_df, on=["date", "name"], how="inner").sort_values(["date", "name"]).reset_index(drop=True)

    all_dates = sorted(df["date"].unique().tolist())
    rem = len(all_dates) - 27
    block = rem // 5
    splits = [(all_dates[:27 + i * block], all_dates[27 + i * block : (len(all_dates) if i == 4 else 27 + (i + 1) * block)]) for i in range(5)]
    oof_mask = df["date"].isin([d for _, va in splits for d in va]).values
    y_wf = df.loc[oof_mask, "moved_int"].values
    dates_wf = df.loc[oof_mask, "date"].values

    # 2. Add-one ablations on lean_8
    lean_8 = ["prob_vix", "vix_zscore_smooth", "vix_ratio_1m", "prev_range_pct", "yf_q75_40", "yf_prob_gk5", "indiavix", "log_vol_ratio"]
    print("\n=== 2. Add-One Ablations on lean_8 (70-Date Chronological WF) ===")
    ablation_probs = {}
    for label, cols in [
        ("lean_8 (base)", lean_8),
        ("+ usvix", lean_8 + ["usvix"]),
        ("+ ixic_abs_ret1", lean_8 + ["ixic_abs_ret1"]),
        ("+ yf_gap1", lean_8 + ["yf_gap1"]),
        ("+ vix_rel_mkt", lean_8 + ["vix_rel_mkt"]),
        ("+ yf_prob_gk20", lean_8 + ["yf_prob_gk20"]),
        ("+ yf_moved_rate20", lean_8 + ["yf_moved_rate20"]),
    ]:
        oof_p = np.zeros(len(df))
        for tr_d, va_d in splits:
            va_i = df["date"].isin(va_d).values
            oof_p[va_i] = fit_predict_linear(df[df["date"].isin(tr_d)], df[df["date"].isin(va_d)], cols)
        p_wf = oof_p[oof_mask]
        ablation_probs[label] = p_wf
        auc = roc_auc_score(y_wf, p_wf)
        ap = average_precision_score(y_wf, p_wf)
        m8 = metrics(y_wf, (p_wf >= np.quantile(p_wf, 0.92)).astype(int))
        print(f"  {label:<20} AUC={auc:.4f} AP={ap:.4f} top8%(prec={m8['precision']:.4f}, rec={m8['recall']:.4f}, score={m8['score']:.4f})")

    # 3. 2-Stage HAR-X Linear vs C5 vs lean_8
    # Fit causal HMM for C5 per fold
    oof_c5 = np.zeros(len(df))
    oof_2stage_a = np.zeros(len(df))
    oof_2stage_b = np.zeros(len(df))

    day_cols_4 = ["indiavix", "mkt_med_implied_daily_vol", "nsei_rv5", "mkt_yf_moved5"]
    stock_cols_7 = ["vix_rel_mkt", "prob_vix", "vix_zscore_smooth", "vix_ratio_1m", "prev_range_pct", "yf_q75_40", "yf_prob_gk5", "log_vol_ratio"]
    stock_cols_rel = ["vix_rel_mkt", "vix_zscore_smooth", "vix_ratio_1m", "prev_range_pct", "yf_q75_40", "yf_prob_gk5", "log_vol_ratio"]

    daily_hmm_df = df.groupby("date")[HMM_COLS].first().sort_index()
    for tr_d, va_d in splits:
        tr_i = df["date"].isin(tr_d).values
        va_i = df["date"].isin(va_d).values
        df_tr = df[tr_i]
        df_va = df[va_i]

        # Causal HMM fitted on tr_d and forward-filtered up to each date in va_d
        hmm_spec = fit_causal_hmm_2state(daily_hmm_df.loc[tr_d].values.astype(float))
        seq_dates = sorted(set(tr_d) | set(va_d))
        p_hi_seq = forward_filter_hmm(hmm_spec, daily_hmm_df.loc[seq_dates].values.astype(float))
        p_hi_map = dict(zip(seq_dates, p_hi_seq))

        oof_c5[va_i] = fit_predict_c5(df_tr, df_va, hmm_spec, p_hi_map)
        oof_2stage_a[va_i] = fit_predict_two_stage_harx(df_tr, df_va, day_cols_4, stock_cols_7, day_alpha=15.0, stock_C=0.05)
        oof_2stage_b[va_i] = fit_predict_two_stage_harx(df_tr, df_va, day_cols_4, stock_cols_rel, day_alpha=15.0, stock_C=0.05)

    probs_comp = {
        "C5": oof_c5[oof_mask],
        "lean_8": ablation_probs["lean_8 (base)"],
        "HARX_2stage": oof_2stage_a[oof_mask],
        "HARX_rel": oof_2stage_b[oof_mask],
    }

    print("\n=== 3. Overall Ranking Comparison (70 OOF Dates) ===")
    for mname, p in probs_comp.items():
        print(f"  {mname:<14} AUC={roc_auc_score(y_wf, p):.4f} AP={average_precision_score(y_wf, p):.4f}")

    out_json = {"daily_moved_frac": {"mean": round(float(daily_m.mean()), 4), "std": round(float(daily_m.std()), 4), "min": round(float(daily_m.min()), 4), "max": round(float(daily_m.max()), 4), "lag1_autocorr": round(float(daily_m.autocorr(1)), 4)}, "ablation": {}, "ranking": {}, "bootstrap": {}}
    for k, p in ablation_probs.items():
        m8 = metrics(y_wf, (p >= np.quantile(p, 0.92)).astype(int))
        out_json["ablation"][k] = {"auc": round(float(roc_auc_score(y_wf, p)), 4), "ap": round(float(average_precision_score(y_wf, p)), 4), "top8_prec": round(m8["precision"], 4), "top8_rec": round(m8["recall"], 4), "top8_score": round(m8["score"], 4)}
    for mname, p in probs_comp.items():
        out_json["ranking"][mname] = {"auc": round(float(roc_auc_score(y_wf, p)), 4), "ap": round(float(average_precision_score(y_wf, p)), 4)}

    print("\n=== 4. Matched Flag-Rate Comparison with 2,000-Rep Day-Block Bootstrap 95% CIs ===")
    for rate in [0.05, 0.08, 0.10, 0.12]:
        res = day_block_bootstrap(dates_wf, y_wf, probs_comp, flag_rate=rate, n_boot=2000)
        out_json["bootstrap"][f"{int(rate*100)}pct"] = res
        print(f"\n  Flag rate = {int(rate*100)}% ({int(round(rate*3500))} rows):")
        for mname, r in res.items():
            diff_str = ""
            if "diff_vs_C5_prec_ci" in r:
                diff_str = f" | dPrec_vs_C5={r['diff_vs_C5_prec_ci']} dScore={r['diff_vs_C5_score_ci']} dAUC={r['diff_vs_C5_auc_ci']}"
            print(f"    {mname:<14} prec={r['prec']:.4f} {r['prec_ci']} | rec={r['rec']:.4f} | score={r['score']:.4f} {r['score_ci']}{diff_str}")

    import json
    with open(os.path.join(ROOT, "results_v2", "reviewer_ablation_bootstrap.json"), "w") as f:
        json.dump(out_json, f, indent=2)


if __name__ == "__main__":
    main()
