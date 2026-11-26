#!/usr/bin/env python3
"""Predict, for one trading day, which Nifty-50 stocks will move more than 2% from previous close.

Interface:
  python predict.py --date YYYYMMDD --historical-info DIR --user-historical-info FILE --out-dir DIR
"""
import argparse
import csv
import glob
import json
import math
import os
import numpy as np
import pandas as pd
import lightgbm as lgb

from features import build_causal_features, forward_filter_hmm


def impute_and_scale(X: np.ndarray, medians: list[float], means: list[float], scales: list[float]) -> np.ndarray:
    """Impute NaNs with training medians and standardize with training means/scales."""
    med = np.asarray(medians, dtype=float)
    mu = np.asarray(means, dtype=float)
    sc = np.where(np.asarray(scales, dtype=float) == 0.0, 1.0, np.asarray(scales, dtype=float))
    X_imp = np.where(np.isfinite(X), X, med)
    return (X_imp - mu) / sc


def norm_sf_vec(z: np.ndarray) -> np.ndarray:
    """Vectorized standard normal survival function P(Z > z)."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    return np.array([0.5 * math.erfc(float(val) * inv_sqrt2) for val in z], dtype=float)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def predict_linear(X: np.ndarray, spec: dict) -> np.ndarray:
    """Run serialized Ridge (log_max_move -> P(>2%)) or LogisticRegression model."""
    Xs = impute_and_scale(X, spec["medians"], spec["means"], spec["scales"])
    raw = Xs @ np.asarray(spec["coef"], dtype=float) + float(spec["intercept"])
    if spec["kind"] == "ridge_log":
        z = (math.log(2.0) - raw) / float(spec["sig"])
        return norm_sf_vec(z)
    return sigmoid(raw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--historical-info", required=True)
    ap.add_argument("--user-historical-info", default=None)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "model_params.json")) as f:
        params = json.load(f)

    target_date = str(a.date)
    # Load strictly causal info files (date <= target_date) for I2 imputation & HMM forward filter
    hist_files = sorted(glob.glob(os.path.join(a.historical_info, "*_n50.info.csv")))
    hist_files = [p for p in hist_files if os.path.basename(p)[:8] <= target_date]
    if not hist_files:
        hist_files = [os.path.join(a.historical_info, f"{target_date}_n50.info.csv")]

    rows = []
    cols_header = None
    for p in hist_files:
        with open(p, newline="") as fh:
            r = csv.reader(fh)
            hdr = next(r)
            if cols_header is None:
                cols_header = hdr
            rows.extend(r)
    info_hist_df = pd.DataFrame(rows, columns=cols_header)
    target_names = info_hist_df.loc[info_hist_df["date"] == target_date, "name"].tolist()

    user_hist_df = None
    if a.user_historical_info and os.path.exists(a.user_historical_info):
        udf = pd.read_csv(a.user_historical_info, dtype={"date": str})
        user_hist_df = udf[udf["date"] <= target_date].copy()

    feat_hist_df = build_causal_features(info_hist_df, user_hist_df)

    # Run strictly causal 2-state HMM forward filter up to target_date
    hmm_cols = params["hmm_cols"]
    daily_hmm = feat_hist_df.groupby("date")[hmm_cols].first().sort_index()
    p_high_seq = forward_filter_hmm(params["hmm"], daily_hmm.values.astype(float))
    p_regime_high_vol = float(p_high_seq[-1]) if len(p_high_seq) > 0 else 0.5

    # Slice target_date rows in original stock order
    day_df = feat_hist_df[feat_hist_df["date"] == target_date].set_index("name").reindex(target_names).reset_index()

    a_cols = params["a_cols"]
    b_cols = params["b_cols"]
    X_a = day_df[a_cols].to_numpy(dtype=float)
    X_b = day_df[b_cols].to_numpy(dtype=float)

    m = params["models"]
    wb = params["weights_b"]
    booster_b = lgb.Booster(model_file=os.path.join(here, m["b_lgb"]["model_file"]))
    mu_lgb_b = booster_b.predict(X_b)
    p_lgb_b = norm_sf_vec((math.log(2.0) - mu_lgb_b) / float(m["b_lgb"]["sig"]))
    p_b = (
        wb["ridge"] * predict_linear(X_b, m["b_ridge"])
        + wb["logreg"] * predict_linear(X_b, m["b_logreg"])
        + wb["lgb_reg"] * p_lgb_b
    )

    is_unmasked = (day_df["is_missing_vix"] == 0).to_numpy()
    if is_unmasked.any():
        wa = params["weights_a"]
        booster_a = lgb.Booster(model_file=os.path.join(here, m["a_lgb"]["model_file"]))
        mu_lgb_a = booster_a.predict(X_a)
        p_lgb_a = norm_sf_vec((math.log(2.0) - mu_lgb_a) / float(m["a_lgb"]["sig"]))
        p_a = (
            wa["ridge"] * predict_linear(X_a, m["a_ridge"])
            + wa["logreg"] * predict_linear(X_a, m["a_logreg"])
            + wa["lgb_reg"] * p_lgb_a
        )
        w_a = float(params["w_a"])
        probs = np.where(is_unmasked, w_a * p_a + (1.0 - w_a) * p_b, p_b)
    else:
        probs = p_b

    # EXP-R3 causal HMM regime adjustment
    gamma = float(params.get("r3_gamma", 0.02))
    probs = np.clip(probs - gamma * (1.0 - p_regime_high_vol), 0.0, 1.0)

    th = float(params["threshold"])
    preds = probs >= th

    os.makedirs(a.out_dir, exist_ok=True)
    out_path = os.path.join(a.out_dir, f"{a.date}.predictions.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "prediction"])
        for name, pred in zip(day_df["name"].tolist(), preds.tolist()):
            w.writerow([name, bool(pred)])


if __name__ == "__main__":
    main()
