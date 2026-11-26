#!/usr/bin/env python3
"""Predict, for one trading day, which Nifty-50 stocks will move more than 2% from previous close.

Interface:
  python predict.py --date YYYYMMDD --historical-info DIR --user-historical-info FILE --out-dir DIR
"""
import argparse
import csv
import json
import math
import os
import numpy as np
import pandas as pd
import lightgbm as lgb

from features import build_features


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


def predict_mlp(X: np.ndarray, spec: dict) -> np.ndarray:
    """Run serialized 1+ layer ReLU MLPClassifier."""
    h = impute_and_scale(X, spec["medians"], spec["means"], spec["scales"])
    coefs = spec["coefs"]
    intercepts = spec["intercepts"]
    for i in range(len(coefs) - 1):
        h = np.maximum(0.0, h @ np.asarray(coefs[i], dtype=float) + np.asarray(intercepts[i], dtype=float))
    logits = (h @ np.asarray(coefs[-1], dtype=float) + np.asarray(intercepts[-1], dtype=float)).ravel()
    return sigmoid(logits)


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

    info_path = os.path.join(a.historical_info, f"{a.date}_n50.info.csv")
    info_df = pd.read_csv(info_path, dtype={"date": str, "vix_asof": str})

    user_df = None
    if a.user_historical_info and os.path.exists(a.user_historical_info):
        udf = pd.read_csv(a.user_historical_info, dtype={"date": str})
        user_df = udf[udf["date"] == str(a.date)].copy()

    feat_df = build_features(info_df, user_df)

    all_cols = params["all_cols"]
    ext_cols = params["ext_cols"]
    X_all = feat_df[all_cols].to_numpy(dtype=float)
    X_ext = feat_df[ext_cols].to_numpy(dtype=float)

    m = params["models"]
    wb = params["weights_b"]
    p_b = wb["ridge"] * predict_linear(X_ext, m["b_ridge"]) + wb["logreg"] * predict_linear(X_ext, m["b_logreg"])

    has_vix = feat_df["vix"].notna().to_numpy()
    if has_vix.any():
        wa = params["weights_a"]
        booster = lgb.Booster(model_file=os.path.join(here, m["a_lgb"]["model_file"]))
        mu_lgb = booster.predict(X_all)
        p_lgb = norm_sf_vec((math.log(2.0) - mu_lgb) / float(m["a_lgb"]["sig"]))
        p_a = (
            wa["ridge"] * predict_linear(X_all, m["a_ridge"])
            + wa["lgb_reg"] * p_lgb
            + wa["logreg"] * predict_linear(X_all, m["a_logreg"])
            + wa["mlp"] * predict_mlp(X_all, m["a_mlp"])
        )
        w_a = float(params["w_a"])
        probs = np.where(has_vix, w_a * p_a + (1.0 - w_a) * p_b, p_b)
    else:
        probs = p_b

    th = float(params["threshold"])
    preds = probs >= th

    os.makedirs(a.out_dir, exist_ok=True)
    out_path = os.path.join(a.out_dir, f"{a.date}.predictions.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "prediction"])
        for name, pred in zip(feat_df["name"].tolist(), preds.tolist()):
            w.writerow([name, bool(pred)])


if __name__ == "__main__":
    main()
