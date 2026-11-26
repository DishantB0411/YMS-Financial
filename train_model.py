#!/usr/bin/env python3
"""Train final models strictly on training data (data/train_labels.csv + data/historical_info/)
and export sandbox-safe parameters to model_params.json and model_a_lgb.txt.
"""
import glob
import json
import os
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

from features import ALL_COLS, EXT_COLS, build_features


def export_linear_pipe(pipe: Pipeline, kind: str, sig: float | None = None) -> dict:
    """Serialize SimpleImputer + StandardScaler + Ridge/LogisticRegression to JSON-safe dict."""
    imp = pipe.named_steps["imp"]
    sc = pipe.named_steps["sc"]
    est = pipe.steps[-1][1]
    coef = est.coef_.ravel().tolist()
    intercept = float(np.ravel(est.intercept_)[0])
    out = {
        "kind": kind,
        "medians": imp.statistics_.tolist(),
        "means": sc.mean_.tolist(),
        "scales": sc.scale_.tolist(),
        "coef": coef,
        "intercept": intercept,
    }
    if sig is not None:
        out["sig"] = float(sig)
    return out


def export_mlp_pipe(pipe: Pipeline) -> dict:
    """Serialize SimpleImputer + StandardScaler + MLPClassifier to JSON-safe dict."""
    imp = pipe.named_steps["imp"]
    sc = pipe.named_steps["sc"]
    mlp = pipe.named_steps["clf"]
    return {
        "kind": "mlp",
        "medians": imp.statistics_.tolist(),
        "means": sc.mean_.tolist(),
        "scales": sc.scale_.tolist(),
        "coefs": [w.tolist() for w in mlp.coefs_],
        "intercepts": [b.tolist() for b in mlp.intercepts_],
    }


def main() -> None:
    labels = pd.read_csv("data/train_labels.csv", dtype={"date": str})
    labels["moved_int"] = labels["moved"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    labels["log_max_move"] = np.log(np.clip(labels["max_move_pct"].values, 0.05, 25.0))

    info_files = sorted(glob.glob(os.path.join("data", "historical_info", "*_n50.info.csv")))
    info = pd.concat([pd.read_csv(p, dtype={"date": str, "vix_asof": str}) for p in info_files], ignore_index=True)
    user_df = pd.read_csv("user_historical_info.csv", dtype={"date": str})

    feat_df = build_features(info, user_df)
    df = labels.merge(feat_df, on=["date", "name"], how="inner").sort_values(["date", "name"]).reset_index(drop=True)

    date_vix_na = df.groupby("date")["vix"].apply(lambda s: s.isna().mean())
    unmasked_dates = set(date_vix_na[date_vix_na <= 0.5].index.tolist())
    um = df[df["date"].isin(unmasked_dates)].reset_index(drop=True)

    # Downweight March-April shock months (0.4x) relative to May-Oct (1.0x) so calm/normal
    # regimes receive balanced representation without over-relying on March-April macro spikes.
    w_a_train = np.where(um["date"] < "20260501", 0.4, 1.0)
    w_b_train = np.where(df["date"] < "20260501", 0.4, 1.0)

    # Model A (trained on 68 unmasked training dates, using ALL_COLS)
    X_a = um[ALL_COLS]
    y_a_bin = um["moved_int"].values
    y_a_reg = um["log_max_move"].values

    ra = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=90.0))])
    ra.fit(X_a, y_a_reg, reg__sample_weight=w_a_train)
    sig_ra = float(np.std(y_a_reg - ra.predict(X_a)))

    lra = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                    ("clf", LogisticRegression(C=0.03, max_iter=1000))])
    lra.fit(X_a, y_a_bin, clf__sample_weight=w_a_train)

    mlpa = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("clf", MLPClassifier(hidden_layer_sizes=(16,), alpha=6.0, max_iter=500, random_state=42))])
    mlpa.fit(X_a, y_a_bin)

    ga = lgb.LGBMRegressor(
        n_estimators=150, learning_rate=0.025, num_leaves=6, max_depth=3,
        min_child_samples=90, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1,
    )
    ga.fit(X_a, y_a_reg, sample_weight=w_a_train)
    sig_ga = float(np.std(y_a_reg - ga.predict(X_a)))
    ga.booster_.save_model("model_a_lgb.txt")

    # Model B (trained on ALL 97 training dates, using EXT_COLS)
    X_b = df[EXT_COLS]
    y_b_bin = df["moved_int"].values
    y_b_reg = df["log_max_move"].values

    rb = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=90.0))])
    rb.fit(X_b, y_b_reg, reg__sample_weight=w_b_train)
    sig_rb = float(np.std(y_b_reg - rb.predict(X_b)))

    lrb = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                    ("clf", LogisticRegression(C=0.03, max_iter=1000))])
    lrb.fit(X_b, y_b_bin, clf__sample_weight=w_b_train)

    params = {
        "all_cols": ALL_COLS,
        "ext_cols": EXT_COLS,
        "threshold": 0.62,
        "w_a": 0.70,
        "weights_a": {"ridge": 0.35, "lgb_reg": 0.25, "logreg": 0.25, "mlp": 0.15},
        "weights_b": {"ridge": 0.60, "logreg": 0.40},
        "models": {
            "a_ridge": export_linear_pipe(ra, "ridge_log", sig=sig_ra),
            "a_logreg": export_linear_pipe(lra, "logreg"),
            "a_mlp": export_mlp_pipe(mlpa),
            "a_lgb": {"kind": "lgb_reg", "model_file": "model_a_lgb.txt", "sig": sig_ga},
            "b_ridge": export_linear_pipe(rb, "ridge_log", sig=sig_rb),
            "b_logreg": export_linear_pipe(lrb, "logreg"),
        },
    }
    with open("model_params.json", "w") as f:
        json.dump(params, f, indent=2)
    print(f"Trained on {len(um)} unmasked rows ({um['date'].nunique()} dates) + {len(df)} total rows ({df['date'].nunique()} dates).")
    print("Saved model_params.json and model_a_lgb.txt")


if __name__ == "__main__":
    main()
