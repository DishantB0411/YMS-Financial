#!/usr/bin/env python3
"""Shared feature engineering for training and inference (no external ML library required)."""
import datetime
import math
import numpy as np
import pandas as pd

EXT_COLS = [
    "yf_prob_gk5", "yf_prob_gk20", "yf_gk5", "yf_gk20", "yf_gk60",
    "yf_q75_40", "yf_q80_60", "yf_moved_rate20", "yf_moved_rate60",
    "yf_gap1", "yf_sys_vol", "yf_idio_vol",
    "indiavix", "indiavix_ma5_rat", "usvix", "nsei_rv5", "mkt_yf_moved1", "mkt_yf_moved5",
    "ixic_abs_ret1", "log_vol_ratio", "weekday",
]

INT_COLS = [
    "prob_vix", "vix", "vix_zscore_smooth", "vix_1m_ratio", "vix_3m_ratio",
    "prev_range", "mkt_vix_p80", "vix_rel_mkt", "vix_zscore_raw",
]

ALL_COLS = EXT_COLS + INT_COLS


def erfc_prob_above_2pct(daily_vol: pd.Series) -> pd.Series:
    """Approximate Brownian barrier hit probability 4 * P(Z > 0.02 / daily_vol) clipped to [0, 1]."""
    out = np.full(len(daily_vol), np.nan, dtype=float)
    valid = daily_vol.notna() & np.isfinite(daily_vol)
    if valid.any():
        dv = np.clip(daily_vol[valid].astype(float).values, 1e-4, None)
        z = (0.02 / dv) / math.sqrt(2.0)
        sf = np.array([0.5 * math.erfc(val) for val in z], dtype=float)
        out[valid.values] = np.clip(4.0 * sf, 0.0, 1.0)
    return pd.Series(out, index=daily_vol.index)


def build_features(info_df: pd.DataFrame, user_df: pd.DataFrame | None) -> pd.DataFrame:
    """Merge day D's info rows with user_historical_info and compute model features."""
    df = info_df.copy()
    num_cols = [
        "pclose", "phi", "plo", "pvolume", "mddv_20",
        "vix", "vix_1m", "vix_3m", "vix_zscore_smooth", "vix_zscore_raw",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = np.nan

    if user_df is not None and not user_df.empty:
        udf = user_df.copy()
        udf["date"] = udf["date"].astype(str)
        df["date"] = df["date"].astype(str)
        ext_num = [c for c in udf.columns if c not in ("date", "name")]
        for c in ext_num:
            udf[c] = pd.to_numeric(udf[c], errors="coerce")
        df = df.merge(udf, on=["date", "name"], how="left")
    else:
        for c in EXT_COLS:
            if c not in ("log_vol_ratio", "weekday") and c not in df.columns:
                df[c] = np.nan

    df["daily_vol"] = df["vix"] / 100.0 / math.sqrt(252.0)
    df["prob_vix"] = erfc_prob_above_2pct(df["daily_vol"])
    df["prev_range"] = np.where(
        (df["pclose"] > 0) & df["phi"].notna() & df["plo"].notna(),
        (df["phi"] - df["plo"]) / df["pclose"],
        np.nan,
    )
    df["log_vol_ratio"] = np.where(
        (df["pvolume"] >= 0) & (df["mddv_20"] >= 0),
        np.log1p(df["pvolume"]) - np.log1p(df["mddv_20"]),
        np.nan,
    )
    df["vix_1m_ratio"] = np.where(df["vix_1m"] > 0, df["vix"] / df["vix_1m"], np.nan)
    df["vix_3m_ratio"] = np.where(df["vix_3m"] > 0, df["vix"] / df["vix_3m"], np.nan)
    df["mkt_vix_p80"] = df.groupby("date")["vix"].transform(
        lambda x: float(np.nanpercentile(x.dropna(), 80)) if x.notna().sum() >= 5 else np.nan
    )
    mkt_vix_med = df.groupby("date")["vix"].transform("median")
    df["vix_rel_mkt"] = np.where(mkt_vix_med > 0, df["vix"] / mkt_vix_med, np.nan)
    df["weekday"] = [
        datetime.datetime.strptime(str(d), "%Y%m%d").weekday() for d in df["date"]
    ]
    return df
