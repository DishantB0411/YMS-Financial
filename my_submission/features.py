#!/usr/bin/env python3
"""Shared causal I2 imputation and lean_8 feature engineering (strictly pre-09:15 causal, <= D)."""
import math
import numpy as np
import pandas as pd

LEAN_8_COLS = [
    "prob_vix",
    "vix_zscore_smooth",
    "vix_ratio_1m",
    "prev_range_pct",
    "yf_q75_40",
    "yf_prob_gk5",
    "indiavix",
    "log_vol_ratio",
]

INFO_NUM_COLS = [
    "pclose", "phi", "plo", "pvolume", "mddv_20",
    "vix", "vix_1m", "vix_3m", "vix_6m", "vix_1y",
    "vix_zscore_smooth", "vix_zscore_raw",
]


def erfc_prob_above_2pct(daily_vol: pd.Series) -> pd.Series:
    """Approximate Brownian barrier hit probability 4 * P(Z > 0.02 / daily_vol) clipped to [0, 1]."""
    out = np.full(len(daily_vol), np.nan, dtype=float)
    valid = daily_vol.notna() & np.isfinite(daily_vol)
    if valid.any():
        dv = np.clip(daily_vol[valid].astype(float).values, 1e-4, None)
        z = (0.02 / dv) / math.sqrt(2.0)
        sf = np.array([0.5 * math.erfc(float(val)) for val in z], dtype=float)
        out[valid.values] = np.clip(4.0 * sf, 0.0, 1.0)
    return pd.Series(out, index=daily_vol.index)


def build_causal_features(info_hist_df: pd.DataFrame, user_hist_df: pd.DataFrame | None) -> pd.DataFrame:
    """Merge info history (dates <= D) with user_historical_info (dates <= D),
    apply strictly causal I2 imputation, and compute lean_8 features.
    """
    df = info_hist_df.copy()
    df["date"] = df["date"].astype(str)
    for c in INFO_NUM_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = np.nan

    if user_hist_df is not None and not user_hist_df.empty:
        udf = user_hist_df.copy()
        udf["date"] = udf["date"].astype(str)
        for c in udf.columns:
            if c not in ("date", "name"):
                udf[c] = pd.to_numeric(udf[c], errors="coerce")
        df = df.merge(udf, on=["date", "name"], how="left")
    else:
        for c in ("yf_prob_gk5", "yf_q75_40", "indiavix"):
            if c not in df.columns:
                df[c] = np.nan

    # Strictly causal I2 carry-forward & indiavix-scaled imputation (dates <= D)
    df = df.sort_values(["date", "name"]).reset_index(drop=True)
    for c in ["pclose", "phi", "plo", "pvolume", "mddv_20"]:
        df[c] = df.groupby("name")[c].ffill()

    for c in ["vix", "vix_1m"]:
        mkt_med = df.groupby("date")[c].transform("median")
        ratio = df[c] / mkt_med.clip(lower=1e-6)
        causal_ratio = ratio.groupby(df["name"]).ffill()
        df[c] = np.where(df[c].isna() & mkt_med.notna(), causal_ratio * mkt_med, df[c])

        if "indiavix" in df.columns:
            last_vix = df.groupby("name")[c].ffill()
            df["_obs_iv"] = np.where(df[c].notna(), df["indiavix"], np.nan)
            last_iv = df.groupby("name")["_obs_iv"].ffill()
            scale = np.where(last_iv > 1e-6, df["indiavix"] / last_iv, 1.0)
            df[c] = np.where(df[c].isna(), last_vix * np.clip(scale, 0.5, 2.0), df[c])
            df.drop(columns=["_obs_iv"], inplace=True)
        else:
            df[c] = df.groupby("name")[c].ffill()

    df["vix_zscore_smooth"] = df.groupby("name")["vix_zscore_smooth"].ffill()

    # Lean_8 features
    sqrt252 = math.sqrt(252.0)
    df["daily_vol_dec"] = df["vix"] / 100.0 / sqrt252
    df["prob_vix"] = erfc_prob_above_2pct(df["daily_vol_dec"])
    df["vix_ratio_1m"] = np.where(df["vix_1m"] > 0, df["vix"] / df["vix_1m"], np.nan)
    df["prev_range_pct"] = np.where(
        (df["pclose"] > 0) & df["phi"].notna() & df["plo"].notna(),
        (df["phi"] - df["plo"]) / df["pclose"],
        np.nan,
    )
    df["log_vol_ratio"] = np.where(
        (df["pvolume"] >= 0) & (df["mddv_20"] >= 0),
        np.log1p(df["pvolume"]) - np.log1p(df["mddv_20"]),
        np.nan,
    )
    return df
