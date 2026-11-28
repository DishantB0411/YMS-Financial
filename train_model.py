#!/usr/bin/env python3
"""Train the simplified lean_8 linear ensemble strictly on the 97 training dates
(data/train_labels.csv + data/historical_info/ + user_historical_info.csv) and export
JSON-only weights to model_params.json.
"""
import glob
import json
import os
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import LEAN_8_COLS, build_causal_features


def export_linear_pipe(pipe: Pipeline, kind: str, sig: float | None = None) -> dict:
    """Serialize SimpleImputer + StandardScaler + Ridge/LogisticRegression to JSON-safe dict."""
    imp = pipe.named_steps["imp"]
    sc = pipe.named_steps["sc"]
    est = pipe.steps[-1][1]
    out = {
        "kind": kind,
        "medians": imp.statistics_.tolist(),
        "means": sc.mean_.tolist(),
        "scales": sc.scale_.tolist(),
        "coef": est.coef_.ravel().tolist(),
        "intercept": float(np.ravel(est.intercept_)[0]),
    }
    if sig is not None:
        out["sig"] = float(sig)
    return out


def main() -> None:
    labels = pd.read_csv("data/train_labels.csv", dtype={"date": str})
    labels["moved_int"] = labels["moved"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    labels["log_max_move"] = np.log(np.clip(labels["max_move_pct"].values, 0.05, 25.0))

    info_files = sorted(glob.glob(os.path.join("data", "historical_info", "*_n50.info.csv")))
    info = pd.concat([pd.read_csv(p, dtype={"date": str, "vix_asof": str}) for p in info_files], ignore_index=True)

    train_dates = set(labels["date"].unique())
    user_df = pd.read_csv("user_historical_info.csv", dtype={"date": str})
    user_df = user_df[user_df["date"].isin(train_dates)].copy()

    feat_df = build_causal_features(info, user_df)
    df = labels.merge(feat_df, on=["date", "name"], how="inner").sort_values(["date", "name"]).reset_index(drop=True)

    # Downweight March-April shock months (0.3x) relative to May-Oct (1.0x)
    sw = np.where(df["date"] < "20260501", 0.3, 1.0)
    X = df[LEAN_8_COLS].values.astype(float)
    y_bin = df["moved_int"].values
    y_reg = df["log_max_move"].values

    ridge_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=150.0))])
    ridge_pipe.fit(X, y_reg, reg__sample_weight=sw)
    sig_ridge = max(float(np.std(y_reg - ridge_pipe.predict(X))), 0.01)

    logreg_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                            ("clf", LogisticRegression(C=0.03, max_iter=1000))])
    logreg_pipe.fit(X, y_bin, clf__sample_weight=sw)

    # Threshold 0.56 targets ~8% flag rate (7.7% actual) on 70-date May-Oct chronological WF
    params = {
        "cols": LEAN_8_COLS,
        "threshold": 0.56,
        "weights": {"ridge": 0.50, "logreg": 0.50},
        "models": {
            "ridge": export_linear_pipe(ridge_pipe, "ridge_log", sig=sig_ridge),
            "logreg": export_linear_pipe(logreg_pipe, "logreg"),
        },
    }
    with open("model_params.json", "w") as f:
        json.dump(params, f, indent=2)
    print(f"Trained lean_8 on {len(df)} rows ({df['date'].nunique()} dates). Saved model_params.json")


if __name__ == "__main__":
    main()
