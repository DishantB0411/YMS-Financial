#!/usr/bin/env python3
"""Walk-forward experiment runner for the YMS Financials Assignment.

Simulates the exact causal per-date cutoff used by evaluator/run_evaluation.py:
- For each validation date D, only info files <= D and user_historical_info rows <= D are visible.
- Trains on all dates strictly before the validation block.
- Evaluates precision, recall, score, pass_flag, positive prediction rate.
- Logs per-fold and pooled metrics.

Usage:
    python experiments/run_experiments.py --experiment EXP-I0 [--config experiments/configs/exp_i0.json]
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
import time
import traceback
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from features import ALL_COLS, EXT_COLS, INT_COLS, build_features


# ─── Scoring ─────────────────────────────────────────────────────────────────

def final_score(prec, rec):
    if prec <= 0 or rec <= 0:
        return 0.0
    return math.sqrt(1.0 / (0.75 / prec + 0.25 / rec))


def compute_metrics(y_true, y_pred):
    """Compute precision, recall, score, pass_flag, positive rate."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    sc = final_score(prec, rec)
    pos_rate = (tp + fp) / n if n > 0 else 0.0
    base_rate = (tp + fn) / n if n > 0 else 0.0
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "score": round(sc, 4),
        "pass_flag": prec > 0.60,
        "pos_rate": round(pos_rate, 4),
        "base_rate": round(base_rate, 4),
        "n": n,
    }


# ─── Data Loading ────────────────────────────────────────────────────────────

def load_all_data():
    """Load train labels, all info files, and user_historical_info into a single merged DataFrame."""
    labels = pd.read_csv(os.path.join(ROOT, "data", "train_labels.csv"), dtype={"date": str})
    labels["moved_int"] = labels["moved"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    labels["log_max_move"] = np.log(np.clip(labels["max_move_pct"].values, 0.05, 25.0))

    info_files = sorted(glob.glob(os.path.join(ROOT, "data", "historical_info", "*_n50.info.csv")))
    info = pd.concat([pd.read_csv(p, dtype={"date": str, "vix_asof": str}) for p in info_files], ignore_index=True)

    user_path = os.path.join(ROOT, "user_historical_info.csv")
    user_df = pd.read_csv(user_path, dtype={"date": str}) if os.path.exists(user_path) else None

    feat_df = build_features(info, user_df)
    df = labels.merge(feat_df, on=["date", "name"], how="inner").sort_values(["date", "name"]).reset_index(drop=True)

    return df


# ─── Walk-Forward Splits ─────────────────────────────────────────────────────

def make_walkforward_splits(dates, n_folds=5, min_train_dates=15):
    """Create chronological expanding-window walk-forward splits.
    
    Returns list of (train_dates, val_dates) tuples.
    """
    dates = sorted(dates)
    n = len(dates)
    
    # Split into n_folds blocks; each fold uses all prior blocks as train
    block_size = max(1, (n - min_train_dates) // n_folds)
    splits = []
    
    for fold_i in range(n_folds):
        val_start = min_train_dates + fold_i * block_size
        val_end = min(val_start + block_size, n)
        if val_start >= n:
            break
        train_dates = dates[:val_start]
        val_dates = dates[val_start:val_end]
        if len(train_dates) >= min_train_dates and len(val_dates) > 0:
            splits.append((train_dates, val_dates))
    
    # Ensure last fold extends to end
    if splits and splits[-1][1][-1] != dates[-1]:
        last_train = splits[-1][0]
        last_val_start = len(last_train)
        splits[-1] = (last_train, dates[last_val_start:])
    
    return splits


# ─── Model Factories ─────────────────────────────────────────────────────────

def norm_sf_vec(z):
    """Standard normal survival function P(Z > z)."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    return np.array([0.5 * math.erfc(float(val) * inv_sqrt2) for val in z], dtype=float)


def sigmoid(x):
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def train_and_predict_baseline(df_train, df_val, config):
    """Train the baseline ensemble and return predicted probabilities on validation set.
    
    Uses the same architecture as the existing model:
    - Model A: Ridge + LGB + LogReg + MLP on ALL_COLS (unmasked dates only)
    - Model B: Ridge + LogReg on EXT_COLS (all dates)
    """
    import lightgbm as lgb
    from sklearn.neural_network import MLPClassifier

    feature_cols = config.get("feature_cols", ALL_COLS)
    ext_cols = config.get("ext_cols", EXT_COLS)
    threshold = config.get("threshold", 0.62)
    w_a = config.get("w_a", 0.70)
    weights_a = config.get("weights_a", {"ridge": 0.35, "lgb_reg": 0.25, "logreg": 0.25, "mlp": 0.15})
    weights_b = config.get("weights_b", {"ridge": 0.60, "logreg": 0.40})
    downweight_early = config.get("downweight_early", True)
    early_cutoff = config.get("early_cutoff", "20260501")
    early_weight = config.get("early_weight", 0.4)

    # Identify unmasked dates in training set
    date_vix_na = df_train.groupby("date")["vix"].apply(lambda s: s.isna().mean())
    unmasked_dates = set(date_vix_na[date_vix_na <= 0.5].index.tolist())
    um_train = df_train[df_train["date"].isin(unmasked_dates)].reset_index(drop=True)

    # Sample weights
    if downweight_early:
        w_a_wt = np.where(um_train["date"] < early_cutoff, early_weight, 1.0)
        w_b_wt = np.where(df_train["date"] < early_cutoff, early_weight, 1.0)
    else:
        w_a_wt = np.ones(len(um_train))
        w_b_wt = np.ones(len(df_train))

    y_train_bin = df_train["moved_int"].values
    y_train_reg = df_train["log_max_move"].values
    y_um_bin = um_train["moved_int"].values
    y_um_reg = um_train["log_max_move"].values

    # ─── Model B (all training dates, EXT_COLS) ───
    X_b_train = df_train[ext_cols].values.astype(float)
    X_b_val = df_val[ext_cols].values.astype(float)

    rb = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=90.0))])
    rb.fit(X_b_train, y_train_reg, reg__sample_weight=w_b_wt)
    sig_rb = max(float(np.std(y_train_reg - rb.predict(X_b_train))), 0.01)
    mu_rb_val = rb.predict(X_b_val)
    p_rb_val = norm_sf_vec((math.log(2.0) - mu_rb_val) / sig_rb)

    lrb = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("clf", LogisticRegression(C=0.03, max_iter=1000))])
    lrb.fit(X_b_train, y_train_bin, clf__sample_weight=w_b_wt)
    p_lrb_val = lrb.predict_proba(X_b_val)[:, 1]

    p_b_val = weights_b["ridge"] * p_rb_val + weights_b["logreg"] * p_lrb_val

    # ─── Model A (unmasked training dates, ALL_COLS) ───
    has_vix_val = df_val["vix"].notna().values

    if len(um_train) >= 30 and has_vix_val.any():
        X_a_train = um_train[feature_cols].values.astype(float)
        X_a_val = df_val[feature_cols].values.astype(float)

        ra = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=90.0))])
        ra.fit(X_a_train, y_um_reg, reg__sample_weight=w_a_wt)
        sig_ra = max(float(np.std(y_um_reg - ra.predict(X_a_train))), 0.01)
        mu_ra_val = ra.predict(X_a_val)
        p_ra_val = norm_sf_vec((math.log(2.0) - mu_ra_val) / sig_ra)

        lra = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                         ("clf", LogisticRegression(C=0.03, max_iter=1000))])
        lra.fit(X_a_train, y_um_bin, clf__sample_weight=w_a_wt)
        p_lra_val = lra.predict_proba(X_a_val)[:, 1]

        try:
            mlpa = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                             ("clf", MLPClassifier(hidden_layer_sizes=(16,), alpha=6.0, max_iter=500, random_state=42))])
            mlpa.fit(X_a_train, y_um_bin)
            p_mlp_val = mlpa.predict_proba(X_a_val)[:, 1]
        except Exception:
            p_mlp_val = np.full(len(df_val), 0.5)

        try:
            ga = lgb.LGBMRegressor(
                n_estimators=150, learning_rate=0.025, num_leaves=6, max_depth=3,
                min_child_samples=90, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1,
            )
            ga.fit(X_a_train, y_um_reg, sample_weight=w_a_wt)
            mu_lgb_val = ga.predict(X_a_val)
            sig_ga = max(float(np.std(y_um_reg - ga.predict(X_a_train))), 0.01)
            p_lgb_val = norm_sf_vec((math.log(2.0) - mu_lgb_val) / sig_ga)
        except Exception:
            p_lgb_val = np.full(len(df_val), 0.5)

        p_a_val = (
            weights_a["ridge"] * p_ra_val
            + weights_a["lgb_reg"] * p_lgb_val
            + weights_a["logreg"] * p_lra_val
            + weights_a["mlp"] * p_mlp_val
        )
        probs = np.where(has_vix_val, w_a * p_a_val + (1.0 - w_a) * p_b_val, p_b_val)
    else:
        probs = p_b_val

    return probs


# ─── Threshold Sweep ─────────────────────────────────────────────────────────

def sweep_thresholds(y_true, probs, thresholds=None):
    """Sweep thresholds and return metrics for each."""
    if thresholds is None:
        thresholds = np.arange(0.35, 0.86, 0.01)
    results = []
    for th in thresholds:
        preds = (probs >= th).astype(int)
        m = compute_metrics(y_true, preds)
        m["threshold"] = round(float(th), 3)
        results.append(m)
    return results


def select_best_threshold(sweep_results, min_precision=0.68):
    """Select threshold maximizing score among those with precision >= min_precision."""
    qualifying = [r for r in sweep_results if r["precision"] >= min_precision]
    if not qualifying:
        # Relax to 0.60
        qualifying = [r for r in sweep_results if r["precision"] >= 0.60]
    if not qualifying:
        return max(sweep_results, key=lambda r: r["score"])
    return max(qualifying, key=lambda r: r["score"])


# ─── Main Runner ─────────────────────────────────────────────────────────────

def run_experiment(exp_id, config, n_folds=5):
    """Run a single experiment with walk-forward validation."""
    print(f"\n{'='*60}")
    print(f"Running experiment: {exp_id}")
    print(f"Config: {json.dumps(config, indent=2, default=str)}")
    print(f"{'='*60}\n")

    t0 = time.time()
    df = load_all_data()
    all_train_dates = sorted(df["date"].unique().tolist())
    print(f"Loaded {len(df)} rows, {len(all_train_dates)} training dates")

    splits = make_walkforward_splits(all_train_dates, n_folds=n_folds)
    print(f"Created {len(splits)} walk-forward folds")

    fold_results = []
    all_val_probs = []
    all_val_y = []
    all_val_dates = []

    for fold_i, (train_dates, val_dates) in enumerate(splits):
        print(f"\n--- Fold {fold_i+1}: train {len(train_dates)} dates [{train_dates[0]}..{train_dates[-1]}], "
              f"val {len(val_dates)} dates [{val_dates[0]}..{val_dates[-1]}] ---")

        df_train = df[df["date"].isin(train_dates)].reset_index(drop=True)
        df_val = df[df["date"].isin(val_dates)].reset_index(drop=True)

        y_val = df_val["moved_int"].values
        base_rate_val = y_val.mean()

        # Train and predict
        probs = train_and_predict_baseline(df_train, df_val, config)

        # Sweep thresholds
        sweep = sweep_thresholds(y_val, probs)
        best = select_best_threshold(sweep)

        fold_metrics = compute_metrics(y_val, (probs >= config.get("threshold", 0.62)).astype(int))
        fold_metrics["fold"] = fold_i + 1
        fold_metrics["train_dates"] = len(train_dates)
        fold_metrics["val_dates"] = len(val_dates)
        fold_metrics["val_base_rate"] = round(base_rate_val, 4)
        fold_metrics["best_threshold"] = best["threshold"]
        fold_metrics["best_score_at_best_th"] = best["score"]
        fold_results.append(fold_metrics)

        all_val_probs.extend(probs.tolist())
        all_val_y.extend(y_val.tolist())
        all_val_dates.extend(df_val["date"].tolist())

        print(f"  Fold {fold_i+1} @ th={config.get('threshold', 0.62)}: "
              f"prec={fold_metrics['precision']:.3f} rec={fold_metrics['recall']:.3f} "
              f"score={fold_metrics['score']:.3f} pass={'✓' if fold_metrics['pass_flag'] else '✗'} "
              f"base_rate={base_rate_val:.3f}")

    # Pooled OOF results
    all_val_probs = np.array(all_val_probs)
    all_val_y = np.array(all_val_y)

    pooled_sweep = sweep_thresholds(all_val_y, all_val_probs)
    pooled_best = select_best_threshold(pooled_sweep)

    fixed_th = config.get("threshold", 0.62)
    pooled_at_fixed = compute_metrics(all_val_y, (all_val_probs >= fixed_th).astype(int))
    pooled_at_fixed["threshold"] = fixed_th

    # Stability: std of precision across folds
    fold_precs = [f["precision"] for f in fold_results]
    fold_scores = [f["score"] for f in fold_results]
    stability = {
        "precision_mean": round(np.mean(fold_precs), 4),
        "precision_std": round(np.std(fold_precs), 4),
        "score_mean": round(np.mean(fold_scores), 4),
        "score_std": round(np.std(fold_scores), 4),
        "all_folds_pass": all(f["pass_flag"] for f in fold_results),
    }

    elapsed = time.time() - t0

    result = {
        "experiment_id": exp_id,
        "config": config,
        "n_folds": len(splits),
        "fold_results": fold_results,
        "pooled_at_fixed_th": pooled_at_fixed,
        "pooled_best_th": pooled_best,
        "threshold_sweep": pooled_sweep,
        "stability": stability,
        "elapsed_seconds": round(elapsed, 1),
    }

    # Save results
    out_path = os.path.join(ROOT, "results_v2", f"{exp_id.lower().replace('-', '_')}_results.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n{'='*60}")
    print(f"Experiment {exp_id} complete in {elapsed:.1f}s")
    print(f"Pooled OOF @ th={fixed_th}: prec={pooled_at_fixed['precision']:.3f} rec={pooled_at_fixed['recall']:.3f} score={pooled_at_fixed['score']:.3f}")
    print(f"Best pooled threshold: th={pooled_best['threshold']:.3f} prec={pooled_best['precision']:.3f} score={pooled_best['score']:.3f}")
    print(f"Stability: prec_mean={stability['precision_mean']:.3f}±{stability['precision_std']:.3f}, all_pass={stability['all_folds_pass']}")
    print(f"Saved to {out_path}")
    print(f"{'='*60}\n")

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="BASELINE", help="Experiment ID")
    ap.add_argument("--config", default=None, help="Path to JSON config file")
    ap.add_argument("--threshold", type=float, default=None, help="Override threshold")
    ap.add_argument("--n-folds", type=int, default=5, help="Number of walk-forward folds")
    args = ap.parse_args()

    config = {}
    if args.config and os.path.exists(args.config):
        with open(args.config) as f:
            config = json.load(f)
    if args.threshold is not None:
        config["threshold"] = args.threshold

    result = run_experiment(args.experiment, config, n_folds=args.n_folds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
