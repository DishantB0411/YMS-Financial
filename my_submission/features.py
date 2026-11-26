#!/usr/bin/env python3
"""Shared causal imputation, feature engineering, and 2-state HMM forward filter
for training and per-date inference (strictly pre-09:15 causal, <= D).
"""
import math
import numpy as np
import pandas as pd

A_COLS = [
    "prob_vix", "vix_zscore_smooth", "vix_ratio_1m", "prev_range_pct",
    "mkt_med_implied_daily_vol", "vix_rel_mkt", "prob_consensus", "rank_consensus",
    "yf_prob_gk5", "yf_prob_gk20", "yf_q75_40", "yf_moved_rate20",
    "indiavix", "log_vol_ratio",
]

B_COLS = [
    "yf_prob_gk5", "yf_prob_gk20", "yf_q75_40", "yf_moved_rate20",
    "indiavix", "log_vol_ratio", "prob_vix", "vix_zscore_smooth",
]

HMM_COLS = [
    "indiavix", "nsei_rv5", "mkt_yf_moved5",
    "mkt_med_implied_daily_vol", "mkt_med_vix_zscore_smooth",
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
    apply strictly causal I2 imputation, and compute all model + HMM features.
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
        for c in ("yf_prob_gk5", "yf_prob_gk20", "yf_q75_40", "yf_moved_rate20",
                  "indiavix", "nsei_rv5", "mkt_yf_moved5"):
            if c not in df.columns:
                df[c] = np.nan

    # Preserve raw missingness flag BEFORE imputation (used for Model A/B routing)
    df["is_missing_vix"] = df["vix"].isna().astype(float)

    # Sort chronologically per stock for strictly causal carry-forward & ratio imputation (EXP-I2)
    df = df.sort_values(["date", "name"]).reset_index(drop=True)
    for c in ["pclose", "phi", "plo", "pvolume", "mddv_20"]:
        df[c] = df.groupby("name")[c].ffill()

    for c in ["vix", "vix_1m", "vix_3m", "vix_6m", "vix_1y"]:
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

    for c in ["vix_zscore_smooth", "vix_zscore_raw"]:
        df[c] = df.groupby("name")[c].ffill()

    # Physics & derived features
    sqrt252 = math.sqrt(252.0)
    df["implied_daily_vol"] = df["vix"] / sqrt252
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

    # Cross-sectional features per date
    df["mkt_med_implied_daily_vol"] = df.groupby("date")["implied_daily_vol"].transform("median")
    df["mkt_med_vix_zscore_smooth"] = df.groupby("date")["vix_zscore_smooth"].transform("median")
    df["vix_rel_mkt"] = df["implied_daily_vol"] / df["mkt_med_implied_daily_vol"].clip(lower=1e-6)

    df["prob_consensus"] = 0.5 * df["prob_vix"] + 0.5 * df["yf_prob_gk5"]
    df["rank_vix"] = df.groupby("date")["vix"].rank(pct=True)
    df["rank_q75"] = df.groupby("date")["yf_q75_40"].rank(pct=True)
    df["rank_consensus"] = 0.5 * df["rank_vix"] + 0.5 * df["rank_q75"]

    return df


def fit_causal_hmm_2state(X_hist: np.ndarray, n_iter: int = 25) -> dict:
    """Fit a 2-state diagonal Gaussian HMM on training daily summaries (T x D).
    State 0 = calm/low-vol, State 1 = elevated/high-vol.
    """
    T, D = X_hist.shape
    mu = np.nanmean(X_hist, axis=0)
    sd = np.nanstd(X_hist, axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Z = np.where(np.isfinite(X_hist), (X_hist - mu) / sd, 0.0)

    score_1d = Z.mean(axis=1)
    med = np.median(score_1d)
    means = np.vstack([
        Z[score_1d <= med].mean(axis=0) if np.any(score_1d <= med) else -0.5 * np.ones(D),
        Z[score_1d > med].mean(axis=0) if np.any(score_1d > med) else 0.5 * np.ones(D),
    ])
    vars_ = np.ones((2, D))
    pi = np.array([0.5, 0.5])
    A = np.array([[0.90, 0.10], [0.10, 0.90]])

    for _ in range(n_iter):
        log_b = np.zeros((T, 2))
        for k in range(2):
            v = np.clip(vars_[k], 0.05, 100.0)
            log_b[:, k] = -0.5 * np.sum(np.log(2.0 * np.pi * v) + ((Z - means[k]) ** 2) / v, axis=1)

        alpha = np.zeros((T, 2))
        a0 = pi * np.exp(log_b[0] - np.max(log_b[0]))
        alpha[0] = a0 / max(a0.sum(), 1e-300)
        for t in range(1, T):
            a_t = (alpha[t - 1] @ A) * np.exp(log_b[t] - np.max(log_b[t]))
            alpha[t] = a_t / max(a_t.sum(), 1e-300)

        beta = np.ones((T, 2))
        for t in range(T - 2, -1, -1):
            b_t = A @ (np.exp(log_b[t + 1] - np.max(log_b[t + 1])) * beta[t + 1])
            beta[t] = b_t / max(b_t.sum(), 1e-300)

        gamma = alpha * beta
        gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-12)

        pi = np.clip(gamma[0], 0.01, 0.99)
        pi /= pi.sum()
        xi_sum = np.zeros((2, 2))
        for t in range(T - 1):
            m = np.outer(alpha[t], np.exp(log_b[t + 1] - np.max(log_b[t + 1])) * beta[t + 1]) * A
            ms = m.sum()
            if ms > 0:
                xi_sum += m / ms
        A = np.clip(xi_sum + 0.5, 0.01, None)
        A /= A.sum(axis=1, keepdims=True)

        for k in range(2):
            w = gamma[:, k]
            ws = max(w.sum(), 1e-6)
            means[k] = (w[:, None] * Z).sum(axis=0) / ws
            vars_[k] = np.clip(((w[:, None] * ((Z - means[k]) ** 2)).sum(axis=0) / ws), 0.08, 25.0)

    if means[0].mean() > means[1].mean():
        means = means[[1, 0]]
        vars_ = vars_[[1, 0]]
        pi = pi[[1, 0]]
        A = A[np.ix_([1, 0], [1, 0])]

    return {
        "mu": mu.tolist(),
        "sd": sd.tolist(),
        "means": means.tolist(),
        "vars": vars_.tolist(),
        "pi": pi.tolist(),
        "A": A.tolist(),
    }


def forward_filter_hmm(hmm: dict, X_seq: np.ndarray) -> np.ndarray:
    """Strictly causal forward filter returning P(S_t = 1 | x_{1:t}) for each step t."""
    mu = np.asarray(hmm["mu"], dtype=float)
    sd = np.asarray(hmm["sd"], dtype=float)
    means = np.asarray(hmm["means"], dtype=float)
    vars_ = np.asarray(hmm["vars"], dtype=float)
    pi = np.asarray(hmm["pi"], dtype=float)
    A = np.asarray(hmm["A"], dtype=float)

    Z = np.where(np.isfinite(X_seq), (X_seq - mu) / sd, 0.0)
    T = len(Z)
    alpha = np.zeros((T, 2))
    for t in range(T):
        log_b = np.zeros(2)
        for k in range(2):
            v = np.clip(vars_[k], 0.05, 100.0)
            log_b[k] = -0.5 * np.sum(np.log(2.0 * np.pi * v) + ((Z[t] - means[k]) ** 2) / v)
        lik = np.exp(log_b - np.max(log_b))
        prior = pi if t == 0 else (alpha[t - 1] @ A)
        post = prior * lik
        alpha[t] = post / max(post.sum(), 1e-300)
    return alpha[:, 1]
