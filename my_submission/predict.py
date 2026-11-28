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

from features import build_causal_features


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
    day_df = feat_hist_df[feat_hist_df["date"] == target_date].set_index("name").reindex(target_names).reset_index()

    X = day_df[params["cols"]].to_numpy(dtype=float)
    w = params["weights"]
    m = params["models"]
    probs = w["ridge"] * predict_linear(X, m["ridge"]) + w["logreg"] * predict_linear(X, m["logreg"])

    preds = probs >= float(params["threshold"])

    os.makedirs(a.out_dir, exist_ok=True)
    out_path = os.path.join(a.out_dir, f"{a.date}.predictions.csv")
    with open(out_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["name", "prediction"])
        for name, pred in zip(day_df["name"].tolist(), preds.tolist()):
            wr.writerow([name, bool(pred)])


if __name__ == "__main__":
    main()
