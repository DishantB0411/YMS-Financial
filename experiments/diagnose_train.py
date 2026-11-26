#!/usr/bin/env python3
"""Diagnostic script strictly on the 97 training dates to inspect:
- Monthly base rates & masked date counts
- AUC / AP of key features on All 97 dates vs May-Oct (calmer period)
- Missingness and carry-forward lag distribution
"""
import glob, os, sys, math
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from features import ALL_COLS, EXT_COLS, INT_COLS, build_features

labels = pd.read_csv(os.path.join(ROOT, "data", "train_labels.csv"), dtype={"date": str})
labels["moved_int"] = labels["moved"].astype(str).str.lower().isin(["true", "1"]).astype(int)
info_files = sorted(glob.glob(os.path.join(ROOT, "data", "historical_info", "*_n50.info.csv")))
info = pd.concat([pd.read_csv(p, dtype={"date": str, "vix_asof": str}) for p in info_files], ignore_index=True)
user_df = pd.read_csv(os.path.join(ROOT, "user_historical_info.csv"), dtype={"date": str})

feat_df = build_features(info, user_df)
df = labels.merge(feat_df, on=["date", "name"], how="inner").sort_values(["date", "name"]).reset_index(drop=True)
df["month"] = df["date"].str[:6]
df["is_masked"] = df["vix"].isna()

print("=== Monthly Breakdown (97 Training Dates) ===")
m_stats = df.groupby("month").agg(
    dates=("date", "nunique"),
    masked_dates=("is_masked", lambda s: int(s.sum() // 50)),
    base_rate=("moved_int", "mean"),
    mean_vix=("vix", "mean"),
    mean_indiavix=("indiavix", "mean"),
    mean_nsei_rv5=("nsei_rv5", "mean"),
)
print(m_stats.to_string())

print("\n=== Single-Feature AUC on Unmasked Dates (All vs May-Oct) ===")
um = df[~df["is_masked"]].copy()
um_calm = um[um["date"] >= "20260501"].copy()
for col in ALL_COLS:
    valid_all = um[col].notna()
    valid_calm = um_calm[col].notna()
    auc_all = roc_auc_score(um.loc[valid_all, "moved_int"], um.loc[valid_all, col]) if valid_all.sum() > 10 else np.nan
    auc_calm = roc_auc_score(um_calm.loc[valid_calm, "moved_int"], um_calm.loc[valid_calm, col]) if valid_calm.sum() > 10 else np.nan
    ap_calm = average_precision_score(um_calm.loc[valid_calm, "moved_int"], um_calm.loc[valid_calm, col]) if valid_calm.sum() > 10 else np.nan
    print(f"{col:<22} AUC_all={auc_all:.4f}  AUC_calm={auc_calm:.4f}  AP_calm={ap_calm:.4f}")

print("\n=== Single-Feature AUC on ALL 97 Dates (EXT_COLS) ===")
calm_all = df[df["date"] >= "20260501"].copy()
for col in EXT_COLS:
    v1 = df[col].notna()
    v2 = calm_all[col].notna()
    auc_all = roc_auc_score(df.loc[v1, "moved_int"], df.loc[v1, col])
    auc_calm = roc_auc_score(calm_all.loc[v2, "moved_int"], calm_all.loc[v2, col])
    ap_calm = average_precision_score(calm_all.loc[v2, "moved_int"], calm_all.loc[v2, col])
    print(f"{col:<22} AUC_all={auc_all:.4f}  AUC_calm={auc_calm:.4f}  AP_calm={ap_calm:.4f}")
