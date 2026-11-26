#!/usr/bin/env python3
"""Train final models strictly on the 97 training dates (data/train_labels.csv +
data/historical_info/ + user_historical_info.csv) and export sandbox-safe parameters
to model_params.json, model_a_lgb.txt, and model_b_lgb.txt.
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
import lightgbm as lgb

from features import A_COLS, B_COLS, HMM_COLS, build_causal_features, fit_causal_hmm_2state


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

    # Fit 2-state causal HMM strictly on the 97 training dates' pre-open market summaries
    daily_hmm = df.groupby("date")[HMM_COLS].first().sort_index()
    hmm_spec = fit_causal_hmm_2state(daily_hmm.values.astype(float))

    # Downweight March-April shock months (0.3x) relative to May-Oct (1.0x)
    early_wt = 0.3
    um = df[df["is_missing_vix"] == 0].reset_index(drop=True)
    w_a_train = np.where(um["date"] < "20260501", early_wt, 1.0)
    w_b_train = np.where(df["date"] < "20260501", early_wt, 1.0)

    # Model A (68 unmasked training dates, 14 parsimonious A_COLS)
    X_a = um[A_COLS].values.astype(float)
    y_a_bin = um["moved_int"].values
    y_a_reg = um["log_max_move"].values

    ra = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=150.0))])
    ra.fit(X_a, y_a_reg, reg__sample_weight=w_a_train)
    sig_ra = max(float(np.std(y_a_reg - ra.predict(X_a))), 0.01)

    lra = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                    ("clf", LogisticRegression(C=0.03, max_iter=1000))])
    lra.fit(X_a, y_a_bin, clf__sample_weight=w_a_train)

    ga = lgb.LGBMRegressor(
        n_estimators=130, learning_rate=0.025, num_leaves=6, max_depth=3,
        min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_alpha=2.5, reg_lambda=12.0, random_state=42, verbose=-1,
    )
    ga.fit(X_a, y_a_reg, sample_weight=w_a_train)
    sig_ga = max(float(np.std(y_a_reg - ga.predict(X_a))), 0.01)
    ga.booster_.save_model("model_a_lgb.txt")

    # Model B (all 97 training dates with I2 imputation, 8 parsimonious B_COLS)
    X_b = df[B_COLS].values.astype(float)
    y_b_bin = df["moved_int"].values
    y_b_reg = df["log_max_move"].values

    rb = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=200.0))])
    rb.fit(X_b, y_b_reg, reg__sample_weight=w_b_train)
    sig_rb = max(float(np.std(y_b_reg - rb.predict(X_b))), 0.01)

    lrb = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                    ("clf", LogisticRegression(C=0.02, max_iter=1000))])
    lrb.fit(X_b, y_b_bin, clf__sample_weight=w_b_train)

    gb = lgb.LGBMRegressor(
        n_estimators=110, learning_rate=0.025, num_leaves=5, max_depth=2,
        min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_alpha=3.0, reg_lambda=15.0, random_state=42, verbose=-1,
    )
    gb.fit(X_b, y_b_reg, sample_weight=w_b_train)
    sig_gb = max(float(np.std(y_b_reg - gb.predict(X_b))), 0.01)
    gb.booster_.save_model("model_b_lgb.txt")

    params = {
        "a_cols": A_COLS,
        "b_cols": B_COLS,
        "hmm_cols": HMM_COLS,
        "hmm": hmm_spec,
        "threshold": 0.63,
        "r3_gamma": 0.02,
        "w_a": 0.70,
        "weights_a": {"ridge": 0.45, "logreg": 0.35, "lgb_reg": 0.20},
        "weights_b": {"ridge": 0.4125, "logreg": 0.3375, "lgb_reg": 0.25},
        "models": {
            "a_ridge": export_linear_pipe(ra, "ridge_log", sig=sig_ra),
            "a_logreg": export_linear_pipe(lra, "logreg"),
            "a_lgb": {"kind": "lgb_reg", "model_file": "model_a_lgb.txt", "sig": sig_ga},
            "b_ridge": export_linear_pipe(rb, "ridge_log", sig=sig_rb),
            "b_logreg": export_linear_pipe(lrb, "logreg"),
            "b_lgb": {"kind": "lgb_reg", "model_file": "model_b_lgb.txt", "sig": sig_gb},
        },
    }
    with open("model_params.json", "w") as f:
        json.dump(params, f, indent=2)
    print(f"Trained on {len(um)} unmasked rows ({um['date'].nunique()} dates) + {len(df)} total rows ({df['date'].nunique()} dates).")
    print("Saved model_params.json, model_a_lgb.txt, and model_b_lgb.txt")


if __name__ == "__main__":
    main()
