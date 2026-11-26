#!/usr/bin/env python3
"""Build user_historical_info.csv with strictly pre-open (< 09:15 IST) market and stock features.

  python prepare_user_historical_info.py --dates data/all_dates.txt --names data/n50_names.txt \
                                         --out user_historical_info.csv

All features for trading date D are computed strictly from exchange sessions with session_date < D:
- Indian indices (^NSEI, ^INDIAVIX) and Nifty-50 daily OHLCV (<NAME>.NS): latest NSE session < D.
- US indices (^IXIC, ^VIX): latest US session < D (closes ~01:30-02:30 IST on morning D, hours before
  NSE opens at 09:15 IST).
"""
import argparse
import csv
import math
import numpy as np
import pandas as pd
import yfinance as yf


def norm_sf(z: np.ndarray) -> np.ndarray:
    """Standard normal survival function P(Z > z) vectorized without scipy dependency."""
    from scipy.special import ndtr
    return 1.0 - ndtr(z)


def compute_nse_macro(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame) -> pd.DataFrame:
    """Compute daily Nifty-50 and India VIX features indexed by NSE trading date."""
    nse = pd.DataFrame({
        "nsei_c": close["^NSEI"],
        "nsei_h": high["^NSEI"],
        "nsei_l": low["^NSEI"],
        "indiavix": close["^INDIAVIX"],
    }).dropna(subset=["nsei_c"]).sort_index()
    nse["nsei_ret1"] = nse["nsei_c"].pct_change()
    nse["nsei_rv5"] = nse["nsei_ret1"].rolling(5).std() * np.sqrt(252.0) * 100.0
    nse["nsei_rv20"] = nse["nsei_ret1"].rolling(20).std() * np.sqrt(252.0) * 100.0
    nse["indiavix_ma5_rat"] = nse["indiavix"] / nse["indiavix"].rolling(5).mean()
    return nse


def compute_us_macro(close: pd.DataFrame) -> pd.DataFrame:
    """Compute daily US overnight features (^IXIC, ^VIX) indexed by US trading date."""
    us = pd.DataFrame({
        "ixic_c": close["^IXIC"],
        "usvix": close["^VIX"],
    }).dropna(subset=["ixic_c"]).sort_index()
    us["ixic_abs_ret1"] = us["ixic_c"].pct_change().abs()
    return us


def compute_stock_features(
    names: list[str],
    close: pd.DataFrame,
    adj_close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    open_px: pd.DataFrame,
    nse: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-stock realized volatility, tail quantiles, and market breadth per NSE session."""
    panels = []
    sqrt252 = math.sqrt(252.0)
    gk_coeff = 2.0 * math.log(2.0) - 1.0

    for name in names:
        t = f"{name}.NS"
        s = pd.DataFrame({
            "c": close[t],
            "ac": adj_close[t],
            "h": high[t],
            "l": low[t],
            "o": open_px[t],
        }).dropna(subset=["c"]).sort_index()

        ret1 = s["ac"].pct_change()
        prev_c_adj = s["c"] / (1.0 + ret1)
        max_move1 = np.maximum(s["h"] - prev_c_adj, prev_c_adj - s["l"]) / prev_c_adj
        moved1 = (max_move1 > 0.02).astype(float)

        log_hl = np.log((s["h"] / s["l"]).clip(lower=1e-6))
        log_co = np.log((s["c"] / s["o"]).clip(lower=1e-6))
        gk_var = (0.5 * (log_hl ** 2) - gk_coeff * (log_co ** 2)).clip(lower=0.0)

        s["yf_gk5"] = np.sqrt(gk_var.rolling(5).mean()) * sqrt252 * 100.0
        s["yf_gk20"] = np.sqrt(gk_var.rolling(20).mean()) * sqrt252 * 100.0
        s["yf_gk60"] = np.sqrt(gk_var.rolling(60, min_periods=15).mean()) * sqrt252 * 100.0

        gk5_d = (s["yf_gk5"] / 100.0 / sqrt252).clip(lower=1e-4)
        gk20_d = (s["yf_gk20"] / 100.0 / sqrt252).clip(lower=1e-4)
        s["yf_prob_gk5"] = np.clip(4.0 * norm_sf(0.02 / gk5_d), 0.0, 1.0)
        s["yf_prob_gk20"] = np.clip(4.0 * norm_sf(0.02 / gk20_d), 0.0, 1.0)

        s["yf_q75_40"] = max_move1.rolling(40, min_periods=15).quantile(0.75)
        s["yf_q80_60"] = max_move1.rolling(60, min_periods=15).quantile(0.80)
        s["yf_moved1"] = moved1
        s["yf_moved_rate5"] = moved1.rolling(5).mean()
        s["yf_moved_rate20"] = moved1.rolling(20).mean()
        s["yf_moved_rate60"] = moved1.rolling(60, min_periods=15).mean()
        s["yf_gap1"] = np.abs(s["o"] - prev_c_adj) / prev_c_adj

        aligned_nsei = nse["nsei_ret1"].reindex(s.index)
        beta20 = ret1.rolling(20).cov(aligned_nsei) / aligned_nsei.rolling(20).var().replace(0.0, np.nan)
        rv20 = ret1.rolling(20).std() * sqrt252 * 100.0
        s["yf_sys_vol"] = beta20.abs() * nse["indiavix"].reindex(s.index)
        s["yf_idio_vol"] = np.sqrt((rv20 ** 2 - (beta20 * nse["nsei_rv20"].reindex(s.index)) ** 2).clip(lower=0.0))

        keep = [
            "yf_prob_gk5", "yf_prob_gk20", "yf_gk5", "yf_gk20", "yf_gk60",
            "yf_q75_40", "yf_q80_60", "yf_moved_rate20", "yf_moved_rate60",
            "yf_gap1", "yf_sys_vol", "yf_idio_vol", "yf_moved1", "yf_moved_rate5",
        ]
        out = s[keep].copy()
        out["name"] = name
        out["yf_date"] = out.index
        panels.append(out)

    stock_ext = pd.concat(panels, ignore_index=True)
    mkt_breadth = stock_ext.groupby("yf_date", as_index=False).agg(
        mkt_yf_moved1=("yf_moved1", "mean"),
        mkt_yf_moved5=("yf_moved_rate5", "mean"),
    )
    stock_ext = stock_ext.drop(columns=["yf_moved1", "yf_moved_rate5"])
    return stock_ext, mkt_breadth


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", default="data/all_dates.txt")
    ap.add_argument("--names", default="data/n50_names.txt")
    ap.add_argument("--out", default="user_historical_info.csv")
    a = ap.parse_args()

    dates = open(a.dates).read().split()
    names = open(a.names).read().split()

    start_dt = (pd.Timestamp(min(dates)) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    end_dt = (pd.Timestamp(max(dates)) + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    tickers = [f"{n}.NS" for n in names] + ["^NSEI", "^INDIAVIX", "^IXIC", "^VIX"]
    raw = yf.download(tickers, start=start_dt, end=end_dt, progress=False, auto_adjust=False)

    nse = compute_nse_macro(raw["Close"], raw["High"], raw["Low"])
    us = compute_us_macro(raw["Close"])
    stock_ext, mkt_breadth = compute_stock_features(
        names, raw["Close"], raw["Adj Close"], raw["High"], raw["Low"], raw["Open"], nse
    )

    macro_rows = []
    for d in dates:
        dt = pd.Timestamp(d)
        ns = nse[nse.index < dt]
        uss = us[us.index < dt]
        if ns.empty or uss.empty:
            raise RuntimeError(f"Missing pre-open market data strictly before {d}")
        yf_dt = ns.index[-1]
        assert yf_dt < dt and uss.index[-1] < dt
        macro_rows.append({
            "date": d,
            "yf_date": yf_dt,
            "indiavix": float(ns.iloc[-1]["indiavix"]),
            "indiavix_ma5_rat": float(ns.iloc[-1]["indiavix_ma5_rat"]),
            "nsei_rv5": float(ns.iloc[-1]["nsei_rv5"]),
            "usvix": float(uss.iloc[-1]["usvix"]),
            "ixic_abs_ret1": float(uss.iloc[-1]["ixic_abs_ret1"]),
        })

    macro_df = pd.DataFrame(macro_rows).merge(mkt_breadth, on="yf_date", how="left")
    grid = pd.DataFrame([(d, n) for d in dates for n in names], columns=["date", "name"])
    out_df = grid.merge(macro_df, on="date", how="left").merge(stock_ext, on=["name", "yf_date"], how="left")
    out_df = out_df.drop(columns=["yf_date"])

    feat_cols = [c for c in out_df.columns if c not in ("date", "name")]
    out_df[feat_cols] = out_df[feat_cols].round(6)
    out_df.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(dates)} dates x {len(names)} names = {len(out_df)} rows, {len(feat_cols)} features")


if __name__ == "__main__":
    main()
