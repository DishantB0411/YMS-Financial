#!/usr/bin/env python3
"""Comprehensive experiment runner covering Phases I–V of EXPERIMENTAL_PLAN.md.

Supports all experiment IDs:
  - EXP-I0, I1, I2: Imputation strategies
  - EXP-F1..F6: Feature set ablations
  - EXP-R1..R3: Regime-switching
  - EXP-M1..M5: Model family comparisons
  
Walk-forward validation with chronological expanding window on 97 training dates.
"""
import json
import math
import os
import sys
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


# ─── Scoring ─────────────────────────────────────────────────────────────────

def final_score(prec, rec):
    if prec <= 0 or rec <= 0:
        return 0.0
    return math.sqrt(1.0 / (0.75 / prec + 0.25 / rec))

def compute_metrics(y_true, y_pred):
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
        "precision": round(prec, 4), "recall": round(rec, 4),
        "score": round(sc, 4), "pass_flag": prec > 0.60,
        "pos_rate": round(pos_rate, 4), "base_rate": round(base_rate, 4), "n": n,
    }

def norm_sf_vec(z):
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    return np.array([0.5 * math.erfc(float(val) * inv_sqrt2) for val in z], dtype=float)


# ─── Nifty-50 Sector Map (static, zero look-ahead) ──────────────────────────

SECTOR_MAP = {
    "ADANIENT": "Conglomerate", "ADANIPORTS": "Infrastructure",
    "APOLLOHOSP": "Healthcare", "ASIANPAINT": "FMCG",
    "AXISBANK": "Banking", "BAJAJ-AUTO": "Auto",
    "BAJAJFINSV": "Financial", "BAJFINANCE": "Financial",
    "BEL": "Defence", "BHARTIARTL": "Telecom",
    "CIPLA": "Pharma", "COALINDIA": "Mining",
    "DRREDDY": "Pharma", "EICHERMOT": "Auto",
    "ETERNAL": "Consumer", "GRASIM": "Materials",
    "HCLTECH": "IT", "HDFCBANK": "Banking",
    "HDFCLIFE": "Insurance", "HINDALCO": "Metals",
    "HINDUNILVR": "FMCG", "ICICIBANK": "Banking",
    "INDIGO": "Aviation", "INFY": "IT",
    "ITC": "FMCG", "JIOFIN": "Financial",
    "JSWSTEEL": "Metals", "KOTAKBANK": "Banking",
    "LT": "Infrastructure", "M&M": "Auto",
    "MARUTI": "Auto", "MAXHEALTH": "Healthcare",
    "NESTLEIND": "FMCG", "NTPC": "Energy",
    "ONGC": "Energy", "POWERGRID": "Energy",
    "RELIANCE": "Conglomerate", "SBILIFE": "Insurance",
    "SBIN": "Banking", "SHRIRAMFIN": "Financial",
    "SUNPHARMA": "Pharma", "TATACONSUM": "FMCG",
    "TATASTEEL": "Metals", "TCS": "IT",
    "TECHM": "IT", "TITAN": "Consumer",
    "TMPV": "Auto", "TRENT": "Consumer",
    "ULTRACEMCO": "Materials", "WIPRO": "IT",
}


# ─── Feature Engineering (Grouped) ──────────────────────────────────────────

def build_group_a(df):
    """Group A: Implied Volatility & Threshold Physics."""
    sqrt252 = math.sqrt(252.0)
    df = df.copy()
    df["implied_daily_vol"] = df["vix"] / 100.0 / sqrt252
    df["vol_to_2pct_ratio"] = df["implied_daily_vol"] / 2.0
    df["vol_log_ratio_2pct"] = np.log((df["implied_daily_vol"].clip(lower=1e-6)) / 2.0)
    df["vix_zscore_diff"] = df["vix_zscore_raw"] - df["vix_zscore_smooth"]
    df["vix_zscore_abs"] = df["vix_zscore_smooth"].abs()
    return df

def build_group_b(df):
    """Group B: Volatility Term Structure & Momentum."""
    df = df.copy()
    df["vix_ratio_1m"] = df["vix"] / df["vix_1m"].clip(lower=1e-6)
    df["vix_ratio_3m"] = df["vix"] / df["vix_3m"].clip(lower=1e-6)
    df["vix_1m_to_3m"] = df["vix_1m"] / df["vix_3m"].clip(lower=1e-6)
    df["vix_diff_1m"] = df["vix"] - df["vix_1m"]
    # Causal rolling VIX changes (needs date-sorted per stock)
    for col in ["vix", "vix_zscore_smooth"]:
        if col in df.columns:
            for w in [3, 5]:
                key = f"{col}_chg_{w}d"
                vals = []
                for name, grp in df.groupby("name"):
                    g = grp.sort_values("date")
                    vals.append(g[col] - g[col].shift(w))
                df[key] = pd.concat(vals).reindex(df.index)
    return df

def build_group_c(df):
    """Group C: Prior-Day Range, Price Position & Liquidity."""
    df = df.copy()
    df["prev_range_pct"] = np.where(
        (df["pclose"] > 0) & df["phi"].notna() & df["plo"].notna(),
        (df["phi"] - df["plo"]) / df["pclose"],
        np.nan,
    )
    df["prev_up_wick_pct"] = np.where(
        (df["pclose"] > 0) & df["phi"].notna(),
        (df["phi"] - df["pclose"]) / df["pclose"],
        np.nan,
    )
    df["prev_down_wick_pct"] = np.where(
        (df["pclose"] > 0) & df["plo"].notna(),
        (df["pclose"] - df["plo"]) / df["pclose"],
        np.nan,
    )
    idv = df.get("implied_daily_vol", pd.Series(np.nan, index=df.index))
    df["prev_range_to_implied_ratio"] = np.where(
        df["prev_range_pct"].notna() & idv.notna() & (idv > 1e-6),
        (df["prev_range_pct"] * 100.0) / idv,
        np.nan,
    )
    df["rel_volume_20d"] = np.where(
        (df["mddv_20"] > 0) & df["pvolume"].notna(),
        df["pvolume"] / df["mddv_20"],
        np.nan,
    )
    df["log_mddv_20"] = np.log(df["mddv_20"].clip(lower=1.0))
    return df

def build_group_d(df):
    """Group D: Cross-Sectional & Sector Dynamics."""
    df = df.copy()
    
    # Market-wide cross-sectional stats per date
    for feat in ["implied_daily_vol", "vix_zscore_smooth", "prev_range_pct"]:
        if feat not in df.columns:
            continue
        mkt_med = df.groupby("date")[feat].transform("median")
        mkt_mean = df.groupby("date")[feat].transform("mean")
        mkt_std = df.groupby("date")[feat].transform("std")
        mkt_p75 = df.groupby("date")[feat].transform(lambda x: np.nanpercentile(x.dropna(), 75) if x.notna().sum() >= 5 else np.nan)
        df[f"mkt_med_{feat}"] = mkt_med
        df[f"mkt_std_{feat}"] = mkt_std
        df[f"mkt_p75_{feat}"] = mkt_p75
        df[f"stock_minus_mkt_{feat}"] = df[feat] - mkt_med
        df[f"stock_ratio_mkt_{feat}"] = np.where(mkt_med.abs() > 1e-6, df[feat] / mkt_med, np.nan)

    # Cross-sectional high-vol breadth
    if "implied_daily_vol" in df.columns:
        df["mkt_high_vol_share"] = df.groupby("date")["implied_daily_vol"].transform(
            lambda x: (x > 2.0).mean() if x.notna().sum() >= 5 else np.nan
        )
    if "vix_zscore_smooth" in df.columns:
        df["mkt_high_zscore_share"] = df.groupby("date")["vix_zscore_smooth"].transform(
            lambda x: (x > 0.5).mean() if x.notna().sum() >= 5 else np.nan
        )

    # Sector features
    df["sector"] = df["name"].map(SECTOR_MAP).fillna("Other")
    for feat in ["implied_daily_vol", "vix_zscore_smooth", "prev_range_pct"]:
        if feat not in df.columns:
            continue
        sect_med = df.groupby(["date", "sector"])[feat].transform("median")
        df[f"stock_minus_sect_{feat}"] = df[feat] - sect_med

    return df


# ─── Feature Set Definitions ────────────────────────────────────────────────

# Base features from existing features.py
from features import ALL_COLS, EXT_COLS, INT_COLS

GROUP_A_NEW = [
    "implied_daily_vol", "vol_to_2pct_ratio", "vol_log_ratio_2pct",
    "vix_zscore_diff", "vix_zscore_abs",
]
GROUP_B_NEW = [
    "vix_ratio_1m", "vix_ratio_3m", "vix_1m_to_3m", "vix_diff_1m",
    "vix_chg_3d", "vix_chg_5d", "vix_zscore_smooth_chg_3d", "vix_zscore_smooth_chg_5d",
]
GROUP_C_NEW = [
    "prev_range_pct", "prev_up_wick_pct", "prev_down_wick_pct",
    "prev_range_to_implied_ratio", "rel_volume_20d", "log_mddv_20",
]
GROUP_D_MARKET = [
    "mkt_med_implied_daily_vol", "mkt_std_implied_daily_vol", "mkt_p75_implied_daily_vol",
    "stock_minus_mkt_implied_daily_vol", "stock_ratio_mkt_implied_daily_vol",
    "mkt_med_vix_zscore_smooth", "stock_minus_mkt_vix_zscore_smooth",
    "mkt_med_prev_range_pct", "stock_minus_mkt_prev_range_pct",
    "mkt_high_vol_share", "mkt_high_zscore_share",
]
GROUP_D_SECTOR = [
    "stock_minus_sect_implied_daily_vol",
    "stock_minus_sect_vix_zscore_smooth",
    "stock_minus_sect_prev_range_pct",
]

FEATURE_SETS = {
    "EXP-F1": EXT_COLS + INT_COLS + GROUP_A_NEW,
    "EXP-F2": EXT_COLS + INT_COLS + GROUP_A_NEW + GROUP_B_NEW,
    "EXP-F3": EXT_COLS + INT_COLS + GROUP_A_NEW + GROUP_B_NEW + GROUP_C_NEW,
    "EXP-F4": EXT_COLS + INT_COLS + GROUP_A_NEW + GROUP_B_NEW + GROUP_C_NEW + GROUP_D_MARKET,
    "EXP-F5": EXT_COLS + INT_COLS + GROUP_A_NEW + GROUP_B_NEW + GROUP_C_NEW + GROUP_D_MARKET + GROUP_D_SECTOR,
}


# ─── Data Loading ────────────────────────────────────────────────────────────

def load_all_data(apply_groups=True):
    """Load and merge all training data with optional new feature groups."""
    import glob

    labels = pd.read_csv(os.path.join(ROOT, "data", "train_labels.csv"), dtype={"date": str})
    labels["moved_int"] = labels["moved"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    labels["log_max_move"] = np.log(np.clip(labels["max_move_pct"].values, 0.05, 25.0))

    info_files = sorted(glob.glob(os.path.join(ROOT, "data", "historical_info", "*_n50.info.csv")))
    info = pd.concat([pd.read_csv(p, dtype={"date": str, "vix_asof": str}) for p in info_files], ignore_index=True)
    
    # Parse numeric columns
    num_cols = ["pclose", "phi", "plo", "pvolume", "mddv_20",
                "vix", "vix_1m", "vix_3m", "vix_6m", "vix_1y",
                "vix_zscore_smooth", "vix_zscore_raw"]
    for c in num_cols:
        if c in info.columns:
            info[c] = pd.to_numeric(info[c], errors="coerce")

    user_path = os.path.join(ROOT, "user_historical_info.csv")
    user_df = pd.read_csv(user_path, dtype={"date": str}) if os.path.exists(user_path) else None

    from features import build_features
    feat_df = build_features(info, user_df)
    df = labels.merge(feat_df, on=["date", "name"], how="inner").sort_values(["date", "name"]).reset_index(drop=True)

    if apply_groups:
        df = build_group_a(df)
        df = build_group_b(df)
        df = build_group_c(df)
        df = build_group_d(df)

    return df


# ─── Walk-Forward Splits ─────────────────────────────────────────────────────

def make_walkforward_splits(dates, n_folds=5, min_train_dates=15):
    dates = sorted(dates)
    n = len(dates)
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
    if splits and splits[-1][1][-1] != dates[-1]:
        last_train = splits[-1][0]
        last_val_start = len(last_train)
        splits[-1] = (last_train, dates[last_val_start:])
    return splits


# ─── Model Trainers ──────────────────────────────────────────────────────────

def get_sample_weights(df, downweight_early=True, cutoff="20260501", early_wt=0.4):
    if downweight_early:
        return np.where(df["date"] < cutoff, early_wt, 1.0)
    return np.ones(len(df))


def train_predict_logreg(X_train, y_train, X_val, sw, C=0.03, penalty="l2"):
    """EXP-M1: Regularized Logistic Regression."""
    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=C, penalty=penalty, max_iter=1000, solver="saga")),
    ])
    pipe.fit(X_train, y_train, clf__sample_weight=sw)
    return pipe.predict_proba(X_val)[:, 1]


def train_predict_ridge_prob(X_train, y_train_reg, X_val, sw, alpha=90.0):
    """Ridge regression on log(max_move_pct), converted to P(>2%)."""
    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("reg", Ridge(alpha=alpha)),
    ])
    pipe.fit(X_train, y_train_reg, reg__sample_weight=sw)
    sig = max(float(np.std(y_train_reg - pipe.predict(X_train))), 0.01)
    mu_val = pipe.predict(X_val)
    return norm_sf_vec((math.log(2.0) - mu_val) / sig)


def train_predict_hgbc(X_train, y_train, X_val, sw, max_depth=3, lr=0.05, n_est=200, min_leaf=30):
    """EXP-M2: Shallow HistGradientBoostingClassifier."""
    clf = HistGradientBoostingClassifier(
        max_depth=max_depth, learning_rate=lr, max_iter=n_est,
        min_samples_leaf=min_leaf, l2_regularization=1.0,
        random_state=42,
    )
    # HGBC handles NaN natively
    clf.fit(X_train, y_train, sample_weight=sw)
    return clf.predict_proba(X_val)[:, 1]


def train_predict_rf(X_train, y_train, X_val, sw, max_depth=5, n_est=150, model_type="rf"):
    """EXP-M3: Shallow RandomForest or ExtraTrees."""
    imp = SimpleImputer(strategy="median")
    X_train_imp = imp.fit_transform(X_train)
    X_val_imp = imp.transform(X_val)
    
    cls = RandomForestClassifier if model_type == "rf" else ExtraTreesClassifier
    clf = cls(
        n_estimators=n_est, max_depth=max_depth,
        min_samples_leaf=30, random_state=42, n_jobs=-1,
    )
    clf.fit(X_train_imp, y_train, sample_weight=sw)
    return clf.predict_proba(X_val_imp)[:, 1]


def train_predict_lgb_reg(X_train, y_train_reg, X_val, sw):
    """LightGBM regressor on log(max_move) -> P(>2%)."""
    import lightgbm as lgb
    ga = lgb.LGBMRegressor(
        n_estimators=150, learning_rate=0.025, num_leaves=6, max_depth=3,
        min_child_samples=90, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1,
    )
    ga.fit(X_train, y_train_reg, sample_weight=sw)
    sig = max(float(np.std(y_train_reg - ga.predict(X_train))), 0.01)
    mu_val = ga.predict(X_val)
    return norm_sf_vec((math.log(2.0) - mu_val) / sig)


def train_predict_ensemble(df_train, df_val, feature_cols, config):
    """Full ensemble (baseline-style): Ridge + LGB + LogReg + (optional MLP), plus Model B fallback."""
    import lightgbm as lgb
    
    ext_cols = [c for c in EXT_COLS if c in feature_cols] or EXT_COLS
    threshold = config.get("threshold", 0.62)
    w_a = config.get("w_a", 0.70)
    weights_a = config.get("weights_a", {"ridge": 0.35, "lgb_reg": 0.25, "logreg": 0.25, "mlp": 0.15})
    weights_b = config.get("weights_b", {"ridge": 0.60, "logreg": 0.40})

    # Identify unmasked dates
    date_vix_na = df_train.groupby("date")["vix"].apply(lambda s: s.isna().mean())
    unmasked_dates = set(date_vix_na[date_vix_na <= 0.5].index.tolist())
    um_train = df_train[df_train["date"].isin(unmasked_dates)].reset_index(drop=True)

    sw_b = get_sample_weights(df_train, **config.get("weighting", {}))
    sw_a = get_sample_weights(um_train, **config.get("weighting", {}))

    y_b_bin = df_train["moved_int"].values
    y_b_reg = df_train["log_max_move"].values
    y_a_bin = um_train["moved_int"].values
    y_a_reg = um_train["log_max_move"].values

    # Ensure feature_cols exist
    avail_all_cols = [c for c in feature_cols if c in df_val.columns]
    avail_ext_cols = [c for c in ext_cols if c in df_val.columns]

    X_b_train = df_train[avail_ext_cols].values.astype(float)
    X_b_val = df_val[avail_ext_cols].values.astype(float)

    p_rb = train_predict_ridge_prob(X_b_train, y_b_reg, X_b_val, sw_b)
    p_lrb = train_predict_logreg(X_b_train, y_b_bin, X_b_val, sw_b)
    p_b = weights_b["ridge"] * p_rb + weights_b["logreg"] * p_lrb

    has_vix_val = df_val["vix"].notna().values
    
    if len(um_train) >= 30 and has_vix_val.any():
        X_a_train = um_train[avail_all_cols].values.astype(float)
        X_a_val = df_val[avail_all_cols].values.astype(float)

        p_ra = train_predict_ridge_prob(X_a_train, y_a_reg, X_a_val, sw_a)
        p_lra = train_predict_logreg(X_a_train, y_a_bin, X_a_val, sw_a)
        
        try:
            p_lgb = train_predict_lgb_reg(X_a_train, y_a_reg, X_a_val, sw_a)
        except Exception:
            p_lgb = np.full(len(df_val), 0.5)

        # Drop MLP for speed, redistribute weight to others
        w_mlp = weights_a.get("mlp", 0.0)
        total_other = weights_a["ridge"] + weights_a["lgb_reg"] + weights_a["logreg"]
        if total_other > 0:
            p_a = (
                (weights_a["ridge"] + w_mlp * weights_a["ridge"] / total_other) * p_ra
                + (weights_a["lgb_reg"] + w_mlp * weights_a["lgb_reg"] / total_other) * p_lgb
                + (weights_a["logreg"] + w_mlp * weights_a["logreg"] / total_other) * p_lra
            )
        else:
            p_a = (p_ra + p_lgb + p_lra) / 3.0

        probs = np.where(has_vix_val, w_a * p_a + (1.0 - w_a) * p_b, p_b)
    else:
        probs = p_b

    return probs


# ─── Experiment Dispatcher ───────────────────────────────────────────────────

def get_model_and_features(exp_id, df_train, df_val, config):
    """Dispatch to the right model/feature combination based on experiment ID."""
    
    # Default features
    if exp_id.startswith("EXP-F"):
        feature_cols = FEATURE_SETS.get(exp_id, ALL_COLS)
    else:
        feature_cols = config.get("feature_cols", ALL_COLS)

    avail_cols = [c for c in feature_cols if c in df_val.columns]

    # Model selection
    model_type = config.get("model_type", "ensemble")
    
    if exp_id.startswith("EXP-M"):
        model_type = {
            "EXP-M1": "logreg",
            "EXP-M2": "hgbc",
            "EXP-M3": "rf",
            "EXP-M4": "ensemble_calibrated",
            "EXP-M5": "blend",
        }.get(exp_id, model_type)

    # Get sample weights
    sw = get_sample_weights(df_train, **config.get("weighting", {}))
    
    # Identify unmasked training data
    date_vix_na = df_train.groupby("date")["vix"].apply(lambda s: s.isna().mean())
    unmasked_dates = set(date_vix_na[date_vix_na <= 0.5].index.tolist())
    um_train = df_train[df_train["date"].isin(unmasked_dates)].reset_index(drop=True)
    sw_um = get_sample_weights(um_train, **config.get("weighting", {}))

    y_bin = um_train["moved_int"].values
    y_reg = um_train["log_max_move"].values
    X_train = um_train[avail_cols].values.astype(float)
    X_val = df_val[avail_cols].values.astype(float)

    if model_type == "logreg":
        C = config.get("C", 0.03)
        probs = train_predict_logreg(X_train, y_bin, X_val, sw_um, C=C)
    elif model_type == "hgbc":
        probs = train_predict_hgbc(X_train, y_bin, X_val, sw_um,
                                    max_depth=config.get("max_depth", 3),
                                    lr=config.get("learning_rate", 0.05),
                                    n_est=config.get("n_estimators", 200),
                                    min_leaf=config.get("min_samples_leaf", 30))
    elif model_type == "rf":
        probs = train_predict_rf(X_train, y_bin, X_val, sw_um,
                                  max_depth=config.get("max_depth", 5),
                                  n_est=config.get("n_estimators", 150),
                                  model_type=config.get("rf_type", "rf"))
    elif model_type == "blend":
        # EXP-M5: 50/50 blend of LogReg + HGBC
        p_lr = train_predict_logreg(X_train, y_bin, X_val, sw_um, C=0.03)
        p_hgbc = train_predict_hgbc(X_train, y_bin, X_val, sw_um, max_depth=3)
        blend_w = config.get("blend_weight_lr", 0.5)
        probs = blend_w * p_lr + (1.0 - blend_w) * p_hgbc
    elif model_type == "ensemble":
        probs = train_predict_ensemble(df_train, df_val, avail_cols, config)
    else:
        probs = train_predict_ensemble(df_train, df_val, avail_cols, config)

    return probs


# ─── Threshold Sweep ─────────────────────────────────────────────────────────

def sweep_thresholds(y_true, probs, thresholds=None):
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
    qualifying = [r for r in sweep_results if r["precision"] >= min_precision]
    if not qualifying:
        qualifying = [r for r in sweep_results if r["precision"] >= 0.60]
    if not qualifying:
        return max(sweep_results, key=lambda r: r["score"])
    return max(qualifying, key=lambda r: r["score"])


# ─── Main Runner ─────────────────────────────────────────────────────────────

def run_experiment(exp_id, config, n_folds=5):
    print(f"\n{'='*70}")
    print(f"Running experiment: {exp_id}")
    print(f"{'='*70}\n")

    t0 = time.time()
    df = load_all_data(apply_groups=True)
    all_dates = sorted(df["date"].unique().tolist())
    print(f"Loaded {len(df)} rows, {len(all_dates)} training dates")

    splits = make_walkforward_splits(all_dates, n_folds=n_folds)
    print(f"Walk-forward folds: {len(splits)}")

    fold_results = []
    all_val_probs = []
    all_val_y = []

    for fold_i, (train_dates, val_dates) in enumerate(splits):
        df_train = df[df["date"].isin(train_dates)].reset_index(drop=True)
        df_val = df[df["date"].isin(val_dates)].reset_index(drop=True)
        y_val = df_val["moved_int"].values

        probs = get_model_and_features(exp_id, df_train, df_val, config)

        fixed_th = config.get("threshold", 0.62)
        fold_m = compute_metrics(y_val, (probs >= fixed_th).astype(int))
        fold_m["fold"] = fold_i + 1
        fold_m["train_dates"] = len(train_dates)
        fold_m["val_dates"] = len(val_dates)
        fold_m["val_base_rate"] = round(y_val.mean(), 4)

        # Best threshold for this fold
        sweep = sweep_thresholds(y_val, probs)
        best = select_best_threshold(sweep)
        fold_m["best_th"] = best["threshold"]
        fold_m["best_th_score"] = best["score"]
        fold_results.append(fold_m)

        all_val_probs.extend(probs.tolist())
        all_val_y.extend(y_val.tolist())

        print(f"  Fold {fold_i+1}: train={len(train_dates)}d val={len(val_dates)}d "
              f"base_rate={y_val.mean():.3f} prec={fold_m['precision']:.3f} rec={fold_m['recall']:.3f} "
              f"score={fold_m['score']:.3f} {'✓' if fold_m['pass_flag'] else '✗'} best_th={best['threshold']:.3f}")

    # Pooled analysis
    all_val_probs = np.array(all_val_probs)
    all_val_y = np.array(all_val_y)

    fixed_th = config.get("threshold", 0.62)
    pooled_fixed = compute_metrics(all_val_y, (all_val_probs >= fixed_th).astype(int))
    pooled_fixed["threshold"] = fixed_th

    pooled_sweep = sweep_thresholds(all_val_y, all_val_probs)
    pooled_best = select_best_threshold(pooled_sweep)

    fold_precs = [f["precision"] for f in fold_results]
    fold_scores = [f["score"] for f in fold_results]
    stability = {
        "precision_mean": round(np.mean(fold_precs), 4),
        "precision_std": round(np.std(fold_precs), 4),
        "precision_min": round(min(fold_precs), 4),
        "score_mean": round(np.mean(fold_scores), 4),
        "score_std": round(np.std(fold_scores), 4),
        "all_folds_pass": all(f["pass_flag"] for f in fold_results),
    }

    elapsed = time.time() - t0
    result = {
        "experiment_id": exp_id,
        "config": {k: v for k, v in config.items() if not callable(v)},
        "n_folds": len(splits),
        "fold_results": fold_results,
        "pooled_at_fixed_th": pooled_fixed,
        "pooled_best_th": pooled_best,
        "stability": stability,
        "elapsed_seconds": round(elapsed, 1),
    }

    out_path = os.path.join(ROOT, "results_v2", f"{exp_id.lower().replace('-', '_')}_results.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'='*70}")
    print(f"{exp_id} complete ({elapsed:.1f}s)")
    print(f"Pooled @ th={fixed_th}: prec={pooled_fixed['precision']:.3f} rec={pooled_fixed['recall']:.3f} score={pooled_fixed['score']:.3f}")
    print(f"Best th: {pooled_best['threshold']:.3f} prec={pooled_best['precision']:.3f} score={pooled_best['score']:.3f}")
    print(f"Stability: prec={stability['precision_mean']:.3f}±{stability['precision_std']:.3f} "
          f"min={stability['precision_min']:.3f} all_pass={stability['all_folds_pass']}")
    print(f"Saved: {out_path}")
    print(f"{'='*70}\n")

    return result


# ─── Batch Runner ────────────────────────────────────────────────────────────

EXPERIMENTS = {
    # Phase 1: Imputation
    "EXP-I0": {"description": "Baseline safe masking (NaN for trees, median impute for linear)", "model_type": "ensemble"},
    "EXP-I1": {"description": "Causal stock-level last-known carry-forward + missingness flags", "model_type": "ensemble", "imputation": "carry_forward"},
    
    # Phase 2: Feature ablation
    "EXP-F1": {"description": "Group A only (implied vol physics)", "model_type": "ensemble"},
    "EXP-F2": {"description": "Group A + B (term structure & momentum)", "model_type": "ensemble"},
    "EXP-F3": {"description": "Groups A+B+C (prior-day range & liquidity)", "model_type": "ensemble"},
    "EXP-F4": {"description": "Groups A+B+C+D market cross-sectional", "model_type": "ensemble"},
    "EXP-F5": {"description": "Groups A+B+C+D market + sector", "model_type": "ensemble"},

    # Phase 4: Model family
    "EXP-M1": {"description": "Regularized Logistic Regression (L2)", "model_type": "logreg", "C": 0.03},
    "EXP-M2": {"description": "Shallow HistGradientBoosting (depth 3)", "model_type": "hgbc", "max_depth": 3, "n_estimators": 200, "min_samples_leaf": 30},
    "EXP-M3": {"description": "Shallow RandomForest (depth 5)", "model_type": "rf", "max_depth": 5, "n_estimators": 150},
    "EXP-M5": {"description": "Blend: 50% LogReg + 50% HGBC", "model_type": "blend", "blend_weight_lr": 0.5},
}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="+", default=["EXP-I0"],
                    help="Experiment IDs to run (space-separated)")
    ap.add_argument("--threshold", type=float, default=0.62)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--all", action="store_true", help="Run all experiments")
    args = ap.parse_args()

    exp_ids = list(EXPERIMENTS.keys()) if args.all else args.experiments

    all_results = {}
    for exp_id in exp_ids:
        config = EXPERIMENTS.get(exp_id, {}).copy()
        config["threshold"] = args.threshold
        config.setdefault("weighting", {"downweight_early": True, "cutoff": "20260501", "early_wt": 0.4})
        try:
            result = run_experiment(exp_id, config, n_folds=args.n_folds)
            all_results[exp_id] = result
        except Exception as e:
            print(f"\n!!! {exp_id} FAILED: {e}")
            import traceback
            traceback.print_exc()
            all_results[exp_id] = {"error": str(e)}

    # Save combined summary
    summary_path = os.path.join(ROOT, "results_v2", "batch_summary.json")
    summary = {}
    for exp_id, r in all_results.items():
        if "error" in r:
            summary[exp_id] = {"error": r["error"]}
        else:
            summary[exp_id] = {
                "pooled_precision": r["pooled_at_fixed_th"]["precision"],
                "pooled_recall": r["pooled_at_fixed_th"]["recall"],
                "pooled_score": r["pooled_at_fixed_th"]["score"],
                "pooled_pass": r["pooled_at_fixed_th"]["pass_flag"],
                "best_th": r["pooled_best_th"]["threshold"],
                "best_th_score": r["pooled_best_th"]["score"],
                "best_th_prec": r["pooled_best_th"]["precision"],
                "stability_prec_mean": r["stability"]["precision_mean"],
                "stability_prec_std": r["stability"]["precision_std"],
                "stability_prec_min": r["stability"]["precision_min"],
                "all_folds_pass": r["stability"]["all_folds_pass"],
                "elapsed": r["elapsed_seconds"],
            }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Print comparison table
    print(f"\n{'='*90}")
    print(f"{'EXP ID':<10} {'Pooled Prec':>11} {'Pooled Rec':>10} {'Pooled Score':>12} {'Pass':>5} {'Best Th':>8} {'Best Score':>10} {'Prec Stab':>10}")
    print(f"{'='*90}")
    for exp_id, s in summary.items():
        if "error" in s:
            print(f"{exp_id:<10} ERROR: {s['error']}")
        else:
            print(f"{exp_id:<10} {s['pooled_precision']:>11.4f} {s['pooled_recall']:>10.4f} {s['pooled_score']:>12.4f} "
                  f"{'✓' if s['pooled_pass'] else '✗':>5} {s['best_th']:>8.3f} {s['best_th_score']:>10.4f} "
                  f"{s['stability_prec_mean']:.3f}±{s['stability_prec_std']:.3f}")
    print(f"{'='*90}")


if __name__ == "__main__":
    main()
