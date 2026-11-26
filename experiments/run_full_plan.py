#!/usr/bin/env python3
"""Strict Chronological Walk-Forward Experiment Runner (Phases 1 & 2 of EXPERIMENTAL_PLAN.md).

- Strictly chronological expanding-window walk-forward validation on the 97 training dates:
  - Burn-in: first 27 dates (20260304..20260429)
  - 5 chronological validation blocks of 14 dates each (70 OOF dates, 3,500 rows, May-Oct 2026)
  - Also reports Fold 5 / Last-20 dates stability and pooled OOF threshold sweep.
- Zero test leakage: never reads evaluator/data/.
- Evaluates Phase 1 (EXP-I0, EXP-I1, EXP-I2) and Phase 2 (EXP-F1..EXP-F6).
"""
import glob
import json
import math
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from features import EXT_COLS

SECTOR_MAP = {
    "ADANIENT": "Conglomerate", "ADANIPORTS": "Infra", "APOLLOHOSP": "Healthcare",
    "ASIANPAINT": "Consumer", "AXISBANK": "Banking", "BAJAJ-AUTO": "Auto",
    "BAJAJFINSV": "Financial", "BAJFINANCE": "Financial", "BEL": "Industrials",
    "BHARTIARTL": "Telecom", "CIPLA": "Pharma", "COALINDIA": "Energy",
    "DRREDDY": "Pharma", "EICHERMOT": "Auto", "ETERNAL": "Consumer",
    "GRASIM": "Materials", "HCLTECH": "IT", "HDFCBANK": "Banking",
    "HDFCLIFE": "Insurance", "HINDALCO": "Metals", "HINDUNILVR": "FMCG",
    "ICICIBANK": "Banking", "INDIGO": "Transport", "INFY": "IT",
    "ITC": "FMCG", "JIOFIN": "Financial", "JSWSTEEL": "Metals",
    "KOTAKBANK": "Banking", "LT": "Infra", "M&M": "Auto",
    "MARUTI": "Auto", "MAXHEALTH": "Healthcare", "NESTLEIND": "FMCG",
    "NTPC": "Energy", "ONGC": "Energy", "POWERGRID": "Energy",
    "RELIANCE": "Energy", "SBILIFE": "Insurance", "SBIN": "Banking",
    "SHRIRAMFIN": "Financial", "SUNPHARMA": "Pharma", "TATACONSUM": "FMCG",
    "TATASTEEL": "Metals", "TCS": "IT", "TECHM": "IT",
    "TITAN": "Consumer", "TMPV": "Auto", "TRENT": "Consumer",
    "ULTRACEMCO": "Materials", "WIPRO": "IT",
}


def final_score(prec: float, rec: float) -> float:
    if prec <= 0 or rec <= 0:
        return 0.0
    return math.sqrt(1.0 / (0.75 / prec + 0.25 / rec))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "score": round(final_score(prec, rec), 4),
        "pass_flag": prec > 0.60,
        "pos_rate": round((tp + fp) / n, 4) if n > 0 else 0.0,
        "base_rate": round((tp + fn) / n, 4) if n > 0 else 0.0,
        "n": n,
    }


def norm_sf_vec(z: np.ndarray) -> np.ndarray:
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    return np.array([0.5 * math.erfc(float(val) * inv_sqrt2) for val in z], dtype=float)


def load_raw_train():
    labels = pd.read_csv(os.path.join(ROOT, "data", "train_labels.csv"), dtype={"date": str})
    labels["moved_int"] = labels["moved"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    labels["log_max_move"] = np.log(np.clip(labels["max_move_pct"].values, 0.05, 25.0))

    info_files = sorted(glob.glob(os.path.join(ROOT, "data", "historical_info", "*_n50.info.csv")))
    info = pd.concat([pd.read_csv(p, dtype={"date": str, "vix_asof": str}) for p in info_files], ignore_index=True)

    num_cols = ["pclose", "phi", "plo", "pvolume", "mddv_20",
                "vix", "vix_1m", "vix_3m", "vix_6m", "vix_1y",
                "vix_zscore_smooth", "vix_zscore_raw"]
    for c in num_cols:
        info[c] = pd.to_numeric(info[c], errors="coerce")

    user_df = pd.read_csv(os.path.join(ROOT, "user_historical_info.csv"), dtype={"date": str})
    for c in user_df.columns:
        if c not in ("date", "name"):
            user_df[c] = pd.to_numeric(user_df[c], errors="coerce")

    df = labels.merge(info, on=["date", "name"], how="inner")
    df = df.merge(user_df, on=["date", "name"], how="left")
    df = df.sort_values(["date", "name"]).reset_index(drop=True)
    return df


def apply_imputation(df_raw: pd.DataFrame, strategy: str) -> pd.DataFrame:
    """Apply strictly causal imputation (I0, I1, or I2) across chronological dates."""
    df = df_raw.sort_values(["name", "date"]).copy()

    # Missingness flags (always available before imputation)
    df["is_missing_vix"] = df["vix"].isna().astype(float)
    df["is_missing_pclose"] = df["pclose"].isna().astype(float)
    df["is_missing_phi_plo"] = (df["phi"].isna() | df["plo"].isna()).astype(float)

    if strategy == "I0":
        return df.sort_values(["date", "name"]).reset_index(drop=True)

    carry_cols = ["pclose", "phi", "plo", "pvolume", "mddv_20",
                  "vix", "vix_1m", "vix_3m", "vix_6m", "vix_1y",
                  "vix_zscore_smooth", "vix_zscore_raw"]

    if strategy == "I1":
        # Causal stock-level last-known carry-forward (<= D)
        for c in carry_cols:
            df[c] = df.groupby("name")[c].ffill()
        return df.sort_values(["date", "name"]).reset_index(drop=True)

    if strategy == "I2":
        # Cross-sectional / peer ratio & macro-scaled imputation:
        # 1. If date D has some non-missing stocks for a col, use causal historical ratio * today's median.
        # 2. If all stocks are masked on date D for VIX, scale carry-forward VIX by indiavix_D / indiavix_last_vix.
        df = df.sort_values(["date", "name"]).reset_index(drop=True)
        # First carry forward price/volume cols causally
        for c in ["pclose", "phi", "plo", "pvolume", "mddv_20"]:
            df[c] = df.groupby("name")[c].ffill()

        # For VIX columns, compute causal ratio to indiavix when observed, then carry forward
        vix_cols = ["vix", "vix_1m", "vix_3m", "vix_6m", "vix_1y"]
        for c in vix_cols:
            # Causal stock-to-mkt median ratio up to D-1
            mkt_med = df.groupby("date")[c].transform("median")
            ratio = df[c] / mkt_med.clip(lower=1e-6)
            causal_ratio = ratio.groupby(df["name"]).ffill()
            # If today's mkt_med is present, fill missing with causal_ratio * mkt_med
            df[c] = np.where(df[c].isna() & mkt_med.notna(), causal_ratio * mkt_med, df[c])

            # If still NaN (masked date where all stocks are blank), scale last known stock VIX
            # by today's pre-open indiavix / indiavix_at_last_known
            if "indiavix" in df.columns:
                last_vix = df.groupby("name")[c].ffill()
                obs_indiavix = np.where(df[c].notna(), df["indiavix"], np.nan)
                df["_obs_iv"] = obs_indiavix
                last_iv = df.groupby("name")["_obs_iv"].ffill()
                scale = np.where(last_iv > 1e-6, df["indiavix"] / last_iv, 1.0)
                df[c] = np.where(df[c].isna(), last_vix * np.clip(scale, 0.5, 2.0), df[c])
                df.drop(columns=["_obs_iv"], inplace=True)
            else:
                df[c] = df.groupby("name")[c].ffill()

        for c in ["vix_zscore_smooth", "vix_zscore_raw"]:
            df[c] = df.groupby("name")[c].ffill()

        return df.sort_values(["date", "name"]).reset_index(drop=True)

    raise ValueError(f"Unknown imputation strategy: {strategy}")


def compute_all_features(df_imp: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute Groups A, B, C, D (market, sector, causal peer corr) + EXT features."""
    df = df_imp.sort_values(["date", "name"]).copy()
    sqrt252 = math.sqrt(252.0)

    # ── Group A: Implied Volatility & Threshold Physics ──
    df["implied_daily_vol"] = df["vix"] / sqrt252  # in % units (since vix is annualized %)
    df["daily_vol_dec"] = df["vix"] / 100.0 / sqrt252
    # Barrier hit probability: 4 * Phi(-0.02 / sigma_daily)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    dv = np.clip(df["daily_vol_dec"].values, 1e-4, None)
    z = (0.02 / dv) * inv_sqrt2
    prob_vix = np.array([min(1.0, max(0.0, 2.0 * math.erfc(val))) if np.isfinite(val) else np.nan for val in z])
    df["prob_vix"] = prob_vix
    df["vol_to_2pct_ratio"] = df["implied_daily_vol"] / 2.0
    df["vol_log_ratio_2pct"] = np.log((df["implied_daily_vol"].clip(lower=1e-6)) / 2.0)
    df["vix_zscore_diff"] = df["vix_zscore_raw"] - df["vix_zscore_smooth"]
    df["vix_zscore_abs"] = df["vix_zscore_smooth"].abs()

    group_a = [
        "vix", "implied_daily_vol", "prob_vix", "vol_to_2pct_ratio", "vol_log_ratio_2pct",
        "vix_zscore_smooth", "vix_zscore_raw", "vix_zscore_diff", "vix_zscore_abs",
        "is_missing_vix", "is_missing_phi_plo",
    ]

    # ── Group B: Volatility Term Structure & Causal Momentum ──
    df["vix_ratio_1m"] = df["vix"] / df["vix_1m"].clip(lower=1e-6)
    df["vix_ratio_3m"] = df["vix"] / df["vix_3m"].clip(lower=1e-6)
    df["vix_1m_to_3m"] = df["vix_1m"] / df["vix_3m"].clip(lower=1e-6)
    df["vix_3m_to_6m"] = df["vix_3m"] / df["vix_6m"].clip(lower=1e-6)
    df["vix_diff_1m"] = df["vix"] - df["vix_1m"]

    df = df.sort_values(["name", "date"]).copy()
    for col in ["vix", "vix_zscore_smooth"]:
        for w in [1, 3, 5]:
            df[f"{col}_chg_{w}d"] = df.groupby("name")[col].diff(w)
    df = df.sort_values(["date", "name"]).copy()

    group_b = [
        "vix_ratio_1m", "vix_ratio_3m", "vix_1m_to_3m", "vix_3m_to_6m", "vix_diff_1m",
        "vix_chg_1d", "vix_chg_3d", "vix_chg_5d",
        "vix_zscore_smooth_chg_1d", "vix_zscore_smooth_chg_3d", "vix_zscore_smooth_chg_5d",
    ]

    # ── Group C: Prior-Day Range, Price Position & Liquidity ──
    df["prev_range_pct"] = np.where(
        (df["pclose"] > 0) & df["phi"].notna() & df["plo"].notna(),
        (df["phi"] - df["plo"]) / df["pclose"], np.nan,
    )
    df["prev_up_wick_pct"] = np.where(
        (df["pclose"] > 0) & df["phi"].notna(),
        (df["phi"] - df["pclose"]) / df["pclose"], np.nan,
    )
    df["prev_down_wick_pct"] = np.where(
        (df["pclose"] > 0) & df["plo"].notna(),
        (df["pclose"] - df["plo"]) / df["pclose"], np.nan,
    )
    df["prev_range_to_implied_ratio"] = np.where(
        df["prev_range_pct"].notna() & df["implied_daily_vol"].notna() & (df["implied_daily_vol"] > 1e-6),
        (df["prev_range_pct"] * 100.0) / df["implied_daily_vol"], np.nan,
    )
    df["rel_volume_20d"] = np.where(
        (df["mddv_20"] > 0) & df["pvolume"].notna(),
        df["pvolume"] / df["mddv_20"], np.nan,
    )
    df["log_vol_ratio"] = np.where(
        (df["pvolume"] >= 0) & (df["mddv_20"] >= 0),
        np.log1p(df["pvolume"]) - np.log1p(df["mddv_20"]), np.nan,
    )
    df["log_mddv_20"] = np.log(df["mddv_20"].clip(lower=1.0))

    group_c = [
        "prev_range_pct", "prev_up_wick_pct", "prev_down_wick_pct",
        "prev_range_to_implied_ratio", "rel_volume_20d", "log_vol_ratio", "log_mddv_20",
    ]

    # ── Group D1: Market-wide & Sector Cross-Sectional ──
    group_d_mkt_sect = []
    for feat in ["implied_daily_vol", "vix_zscore_smooth", "vix_ratio_1m", "prev_range_pct"]:
        g = df.groupby("date")[feat]
        med = g.transform("median")
        mean = g.transform("mean")
        std = g.transform("std")
        p75 = g.transform(lambda x: np.nanpercentile(x.dropna(), 75) if x.notna().sum() >= 5 else np.nan)
        df[f"mkt_mean_{feat}"] = mean
        df[f"mkt_med_{feat}"] = med
        df[f"mkt_std_{feat}"] = std
        df[f"mkt_p75_{feat}"] = p75
        group_d_mkt_sect.extend([f"mkt_mean_{feat}", f"mkt_med_{feat}", f"mkt_std_{feat}", f"mkt_p75_{feat}"])

    df["mkt_share_vol_gt_2"] = df.groupby("date")["implied_daily_vol"].transform(
        lambda x: (x > 2.0).mean() if x.notna().sum() >= 5 else np.nan
    )
    df["mkt_share_z_gt_05"] = df.groupby("date")["vix_zscore_smooth"].transform(
        lambda x: (x > 0.5).mean() if x.notna().sum() >= 5 else np.nan
    )
    df["stock_vol_minus_mkt_med"] = df["implied_daily_vol"] - df["mkt_med_implied_daily_vol"]
    df["stock_vol_ratio_mkt_med"] = df["implied_daily_vol"] / df["mkt_med_implied_daily_vol"].clip(lower=1e-6)
    df["stock_prev_range_minus_mkt_med"] = df["prev_range_pct"] - df["mkt_med_prev_range_pct"]
    group_d_mkt_sect.extend([
        "mkt_share_vol_gt_2", "mkt_share_z_gt_05",
        "stock_vol_minus_mkt_med", "stock_vol_ratio_mkt_med", "stock_prev_range_minus_mkt_med",
    ])

    df["sector"] = df["name"].map(SECTOR_MAP).fillna("Other")
    for feat in ["implied_daily_vol", "vix_zscore_smooth", "prev_range_pct"]:
        s_med = df.groupby(["date", "sector"])[feat].transform("median")
        df[f"sect_med_{feat}"] = s_med
        df[f"stock_minus_sect_{feat}"] = df[feat] - s_med
        group_d_mkt_sect.extend([f"sect_med_{feat}", f"stock_minus_sect_{feat}"])

    # ── Group D2: Causal Historical Peer Similarity (strictly <= D-1) ──
    # Pivot implied_daily_vol by (date, name) -> compute rolling 20-day correlation matrix up to D-1
    piv = df.pivot(index="date", columns="name", values="implied_daily_vol").sort_index()
    piv_chg = piv.diff()
    dates_sorted = piv.index.tolist()
    names_sorted = piv.columns.tolist()

    peer_top5_vol = np.full((len(dates_sorted), len(names_sorted)), np.nan)
    peer_top5_z = np.full((len(dates_sorted), len(names_sorted)), np.nan)
    piv_z = df.pivot(index="date", columns="name", values="vix_zscore_smooth").reindex(index=dates_sorted, columns=names_sorted)

    for di in range(len(dates_sorted)):
        if di < 10:
            continue
        hist_chg = piv_chg.iloc[max(0, di - 20):di]  # strictly < di (up to D-1)
        corr = hist_chg.corr(min_periods=6).values
        today_vol = piv.iloc[di].values
        today_z = piv_z.iloc[di].values
        for si in range(len(names_sorted)):
            c_row = corr[si].copy()
            c_row[si] = -999.0
            valid_idx = np.where(np.isfinite(c_row) & np.isfinite(today_vol))[0]
            if len(valid_idx) >= 3:
                top_k = valid_idx[np.argsort(c_row[valid_idx])[-5:]]
                peer_top5_vol[di, si] = np.nanmean(today_vol[top_k])
                peer_top5_z[di, si] = np.nanmean(today_z[top_k])

    peer_df = pd.DataFrame(peer_top5_vol, index=dates_sorted, columns=names_sorted).stack().rename("peer_top5_vol").reset_index()
    peer_z_df = pd.DataFrame(peer_top5_z, index=dates_sorted, columns=names_sorted).stack().rename("peer_top5_z").reset_index()
    peer_df.columns = ["date", "name", "peer_top5_vol"]
    peer_z_df.columns = ["date", "name", "peer_top5_z"]
    df = df.merge(peer_df, on=["date", "name"], how="left")
    df = df.merge(peer_z_df, on=["date", "name"], how="left")
    df["stock_minus_peer_vol"] = df["implied_daily_vol"] - df["peer_top5_vol"]

    group_d_peer = ["peer_top5_vol", "peer_top5_z", "stock_minus_peer_vol"]

    # External features from user_historical_info.csv (pre-09:15)
    ext_yf = [c for c in EXT_COLS if c in df.columns and c not in ("log_vol_ratio", "weekday")]

    groups = {
        "A": group_a,
        "B": group_b,
        "C": group_c,
        "D_mkt_sect": group_d_mkt_sect,
        "D_peer": group_d_peer,
        "EXT_yf": ext_yf,
    }
    return df, groups


def make_chronological_splits(dates: list[str], burn_in: int = 27, n_folds: int = 5):
    """27-date burn-in (Mar-Apr) + 5 chronological validation blocks covering May-Oct."""
    dates = sorted(dates)
    rem = len(dates) - burn_in
    block = rem // n_folds
    splits = []
    for i in range(n_folds):
        vs = burn_in + i * block
        ve = len(dates) if i == n_folds - 1 else vs + block
        splits.append((dates[:vs], dates[vs:ve]))
    return splits


def eval_model_on_splits(
    df: pd.DataFrame,
    feature_cols: list[str],
    splits: list,
    model_kind: str = "hgbc",
    winsorize_linear: bool = False,
    quantile_linear: bool = False,
    early_wt: float = 0.4,
):
    oof_probs = np.zeros(len(df))
    oof_mask = np.zeros(len(df), dtype=bool)
    fold_stats = []

    for fi, (tr_dates, va_dates) in enumerate(splits):
        tr_idx = df["date"].isin(tr_dates).values
        va_idx = df["date"].isin(va_dates).values
        df_tr = df[tr_idx]
        df_va = df[va_idx]

        X_tr = df_tr[feature_cols].values.astype(float)
        X_va = df_va[feature_cols].values.astype(float)
        y_tr = df_tr["moved_int"].values
        y_tr_reg = df_tr["log_max_move"].values
        y_va = df_va["moved_int"].values
        sw = np.where(df_tr["date"] < "20260501", early_wt, 1.0)

        if model_kind == "hgbc":
            clf = HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.04, max_iter=180,
                min_samples_leaf=40, l2_regularization=2.0, random_state=42,
            )
            clf.fit(X_tr, y_tr, sample_weight=sw)
            probs = clf.predict_proba(X_va)[:, 1]
        elif model_kind == "linear_blend":
            # Causal median impute + optional winsorize/quantile + StandardScaler -> Ridge + LogReg
            imp = SimpleImputer(strategy="median")
            X_tr_i = imp.fit_transform(X_tr)
            X_va_i = imp.transform(X_va)
            if winsorize_linear:
                lo = np.percentile(X_tr_i, 1, axis=0)
                hi = np.percentile(X_tr_i, 99, axis=0)
                X_tr_i = np.clip(X_tr_i, lo, hi)
                X_va_i = np.clip(X_va_i, lo, hi)
            if quantile_linear:
                qt = QuantileTransformer(n_quantiles=min(200, len(X_tr_i)), output_distribution="normal", random_state=42)
                X_tr_s = qt.fit_transform(X_tr_i)
                X_va_s = qt.transform(X_va_i)
            else:
                sc = StandardScaler()
                X_tr_s = sc.fit_transform(X_tr_i)
                X_va_s = sc.transform(X_va_i)

            lr = LogisticRegression(C=0.03, max_iter=1000)
            lr.fit(X_tr_s, y_tr, sample_weight=sw)
            p_lr = lr.predict_proba(X_va_s)[:, 1]

            reg = Ridge(alpha=90.0)
            reg.fit(X_tr_s, y_tr_reg, sample_weight=sw)
            sig = max(float(np.std(y_tr_reg - reg.predict(X_tr_s))), 0.01)
            p_reg = norm_sf_vec((math.log(2.0) - reg.predict(X_va_s)) / sig)
            probs = 0.5 * p_lr + 0.5 * p_reg
        else:
            raise ValueError(model_kind)

        oof_probs[va_idx] = probs
        oof_mask[va_idx] = True
        auc_f = roc_auc_score(y_va, probs)
        ap_f = average_precision_score(y_va, probs)
        fold_stats.append({
            "fold": fi + 1,
            "val_range": f"{va_dates[0]}..{va_dates[-1]}",
            "n": len(y_va),
            "base_rate": round(float(y_va.mean()), 4),
            "auc": round(float(auc_f), 4),
            "ap": round(float(ap_f), 4),
            "mean_prob": round(float(probs.mean()), 4),
        })

    y_oof = df.loc[oof_mask, "moved_int"].values
    p_oof = oof_probs[oof_mask]
    oof_auc = roc_auc_score(y_oof, p_oof)
    oof_ap = average_precision_score(y_oof, p_oof)

    # Sweep thresholds >= 0.68 precision (and >= 0.65 precision for diagnostic)
    sweep = []
    for th in np.arange(0.35, 0.86, 0.01):
        m = compute_metrics(y_oof, (p_oof >= th).astype(int))
        m["threshold"] = round(float(th), 2)
        sweep.append(m)

    qual68 = [s for s in sweep if s["precision"] >= 0.68]
    qual65 = [s for s in sweep if s["precision"] >= 0.65]
    qual60 = [s for s in sweep if s["precision"] > 0.60]
    best68 = max(qual68, key=lambda x: x["score"]) if qual68 else None
    best65 = max(qual65, key=lambda x: x["score"]) if qual65 else None
    best60 = max(qual60, key=lambda x: x["score"]) if qual60 else max(sweep, key=lambda x: x["score"])

    # Compute per-fold metrics at best68 (or best65) threshold
    chosen_th = (best68 or best65 or best60)["threshold"]
    for fi, (tr_dates, va_dates) in enumerate(splits):
        va_idx = df["date"].isin(va_dates).values
        m = compute_metrics(df.loc[va_idx, "moved_int"].values, (oof_probs[va_idx] >= chosen_th).astype(int))
        fold_stats[fi].update({
            "prec_at_th": m["precision"],
            "rec_at_th": m["recall"],
            "score_at_th": m["score"],
            "pass_at_th": m["pass_flag"],
            "pos_rate_at_th": m["pos_rate"],
        })

    return {
        "oof_auc": round(float(oof_auc), 4),
        "oof_ap": round(float(oof_ap), 4),
        "best_ge68": best68,
        "best_ge65": best65,
        "best_gt60": best60,
        "chosen_th": chosen_th,
        "fold_stats": fold_stats,
        "oof_probs": p_oof,
        "oof_y": y_oof,
    }


def main():
    t0 = time.time()
    df_raw = load_raw_train()
    all_dates = sorted(df_raw["date"].unique().tolist())
    splits = make_chronological_splits(all_dates, burn_in=27, n_folds=5)
    print(f"Loaded {len(df_raw)} rows, {len(all_dates)} dates. Walk-forward: 27 burn-in + {len(splits)} folds (70 OOF dates, May-Oct)")
    for i, (tr, va) in enumerate(splits):
        br = df_raw[df_raw["date"].isin(va)]["moved_int"].mean()
        print(f"  Fold {i+1}: train={len(tr)}d -> val={len(va)}d [{va[0]}..{va[-1]}] base_rate={br:.3f}")

    results_summary = {}

    # ── PHASE 1: IMPUTATION (EXP-I0, EXP-I1, EXP-I2) ──
    print("\n" + "=" * 80)
    print("PHASE 1: IMPUTATION EXPERIMENTS (EXP-I0..I2) on Group A+B+C+EXT")
    print("=" * 80)
    imp_cache = {}
    for imp_id in ["I0", "I1", "I2"]:
        df_imp, groups = compute_all_features(apply_imputation(df_raw, imp_id))
        imp_cache[imp_id] = (df_imp, groups)
        feats_base = groups["A"] + groups["B"] + groups["C"]
        for mkind in ["hgbc", "linear_blend"]:
            eid = f"EXP-{imp_id}_{mkind}"
            res = eval_model_on_splits(df_imp, feats_base, splits, model_kind=mkind)
            b = res["best_ge68"] or res["best_ge65"] or res["best_gt60"]
            results_summary[eid] = {k: v for k, v in res.items() if k not in ("oof_probs", "oof_y")}
            print(f"  {eid:<20} AUC={res['oof_auc']:.4f} AP={res['oof_ap']:.4f} "
                  f"Best(th={b['threshold']:.2f}): prec={b['precision']:.4f} rec={b['recall']:.4f} score={b['score']:.4f} pos={b['pos_rate']:.3f}")

    # Pick best imputation by AUC + Score across both models
    # Let's also check adding EXT_yf on I0 vs I1 vs I2
    print("\n--- Checking I0/I1/I2 with Internal + External (user_historical_info) ---")
    for imp_id in ["I0", "I1", "I2"]:
        df_imp, groups = imp_cache[imp_id]
        feats_ext = groups["A"] + groups["B"] + groups["C"] + groups["EXT_yf"]
        for mkind in ["hgbc", "linear_blend"]:
            eid = f"EXP-{imp_id}_ext_{mkind}"
            res = eval_model_on_splits(df_imp, feats_ext, splits, model_kind=mkind)
            b = res["best_ge68"] or res["best_ge65"] or res["best_gt60"]
            results_summary[eid] = {k: v for k, v in res.items() if k not in ("oof_probs", "oof_y")}
            print(f"  {eid:<24} AUC={res['oof_auc']:.4f} AP={res['oof_ap']:.4f} "
                  f"Best(th={b['threshold']:.2f}): prec={b['precision']:.4f} rec={b['recall']:.4f} score={b['score']:.4f}")

    # Determine winning imputation (highest average AUC across hgbc & linear_blend on internal features)
    best_imp = max(["I0", "I1", "I2"], key=lambda iid: (
        results_summary[f"EXP-{iid}_hgbc"]["oof_auc"] + results_summary[f"EXP-{iid}_linear_blend"]["oof_auc"]
    ))
    print(f"\n>>> Selected Imputation: {best_imp}")
    df_best, groups = imp_cache[best_imp]

    # ── PHASE 2: FEATURE ABLATIONS (EXP-F1..EXP-F6) ──
    print("\n" + "=" * 80)
    print(f"PHASE 2: FEATURE ENGINEERING ABLATIONS (using imputation {best_imp})")
    print("=" * 80)

    f_configs = [
        ("EXP-F1", "Group A (implied vol physics)", groups["A"]),
        ("EXP-F2", "Group A+B (+term structure & momentum)", groups["A"] + groups["B"]),
        ("EXP-F3", "Group A+B+C (+prev range & liquidity)", groups["A"] + groups["B"] + groups["C"]),
        ("EXP-F4", "Group A+B+C+D_mkt_sect (+market & sector)", groups["A"] + groups["B"] + groups["C"] + groups["D_mkt_sect"]),
        ("EXP-F5_int", "EXP-F4 + D_peer (internal only + causal peers)", groups["A"] + groups["B"] + groups["C"] + groups["D_mkt_sect"] + groups["D_peer"]),
        ("EXP-F5_full", "EXP-F5_int + EXT_yf (all pre-09:15 features)", groups["A"] + groups["B"] + groups["C"] + groups["D_mkt_sect"] + groups["D_peer"] + groups["EXT_yf"]),
        ("EXP-F5_compact", "Group A + C + key D_mkt + EXT_yf (compact)", ["vix", "implied_daily_vol", "prob_vix", "vix_zscore_smooth", "vix_zscore_diff", "is_missing_vix", "vix_ratio_1m", "vix_ratio_3m", "prev_range_pct", "log_vol_ratio", "mkt_med_implied_daily_vol", "stock_vol_ratio_mkt_med", "mkt_p75_implied_daily_vol"] + groups["EXT_yf"]),
    ]

    for fid, desc, cols in f_configs:
        for mkind in ["hgbc", "linear_blend"]:
            eid = f"{fid}_{mkind}"
            res = eval_model_on_splits(df_best, cols, splits, model_kind=mkind)
            b = res["best_ge68"] or res["best_ge65"] or res["best_gt60"]
            results_summary[eid] = {k: v for k, v in res.items() if k not in ("oof_probs", "oof_y")}
            print(f"  {eid:<28} ({len(cols):>2}f) AUC={res['oof_auc']:.4f} AP={res['oof_ap']:.4f} "
                  f"Best(th={b['threshold']:.2f}): prec={b['precision']:.4f} rec={b['recall']:.4f} score={b['score']:.4f}")

    # EXP-F6: Scaling / Winsorization for linear_blend on best feature set (EXP-F5_full & EXP-F5_compact)
    for base_fid, cols in [("EXP-F5_full", f_configs[-2][2]), ("EXP-F5_compact", f_configs[-1][2])]:
        for tname, kw in [
            ("winsor", {"winsorize_linear": True, "quantile_linear": False}),
            ("quantile", {"winsorize_linear": True, "quantile_linear": True}),
        ]:
            eid = f"EXP-F6_{base_fid}_{tname}"
            res = eval_model_on_splits(df_best, cols, splits, model_kind="linear_blend", **kw)
            b = res["best_ge68"] or res["best_ge65"] or res["best_gt60"]
            results_summary[eid] = {k: v for k, v in res.items() if k not in ("oof_probs", "oof_y")}
            print(f"  {eid:<34} AUC={res['oof_auc']:.4f} AP={res['oof_ap']:.4f} "
                  f"Best(th={b['threshold']:.2f}): prec={b['precision']:.4f} rec={b['recall']:.4f} score={b['score']:.4f}")

    out_path = os.path.join(ROOT, "results_v2", "phase1_2_results.json")
    with open(out_path, "w") as f:
        json.dump(results_summary, f, indent=2)
    print(f"\nSaved Phase 1-2 results to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
