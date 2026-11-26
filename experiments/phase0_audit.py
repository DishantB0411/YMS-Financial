#!/usr/bin/env python3
"""Phase 0: Audit missingness and blank patterns across all training info files and user_historical_info.csv.
Writes results_v2/phase0_audit.json with per-column missing rates and date-level patterns.
"""
import csv
import glob
import json
import os
import sys
import math

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None

def audit_info_files():
    """Audit all training info files for blank/missing patterns."""
    info_dir = os.path.join(ROOT, "data", "historical_info")
    info_files = sorted(glob.glob(os.path.join(info_dir, "*_n50.info.csv")))
    
    # Column-level stats
    col_counts = {}
    col_blanks = {}
    total_rows = 0
    date_summaries = {}
    
    for f in info_files:
        date = os.path.basename(f)[:8]
        date_blanks = {}
        date_rows = 0
        with open(f, newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                total_rows += 1
                date_rows += 1
                for col, val in row.items():
                    col_counts[col] = col_counts.get(col, 0) + 1
                    is_blank = val is None or val.strip() == ""
                    if is_blank:
                        col_blanks[col] = col_blanks.get(col, 0) + 1
                        date_blanks[col] = date_blanks.get(col, 0) + 1
        
        # Check if vix columns are mostly blank (masked date)
        vix_blank_rate = date_blanks.get("vix", 0) / date_rows if date_rows > 0 else 0
        date_summaries[date] = {
            "rows": date_rows,
            "vix_blank_rate": round(vix_blank_rate, 3),
            "is_masked": vix_blank_rate > 0.5,
            "pclose_blanks": date_blanks.get("pclose", 0),
            "phi_blanks": date_blanks.get("phi", 0),
            "plo_blanks": date_blanks.get("plo", 0),
            "pvolume_blanks": date_blanks.get("pvolume", 0),
        }
    
    # Per-column missing rates
    col_missing_rates = {}
    for col in sorted(col_counts.keys()):
        blank_count = col_blanks.get(col, 0)
        col_missing_rates[col] = {
            "total": col_counts[col],
            "blanks": blank_count,
            "missing_rate": round(blank_count / col_counts[col], 4) if col_counts[col] > 0 else 0,
        }
    
    return {
        "total_rows": total_rows,
        "total_dates": len(info_files),
        "col_missing_rates": col_missing_rates,
        "date_summaries": date_summaries,
        "masked_dates": [d for d, s in date_summaries.items() if s["is_masked"]],
        "dates_with_pclose_blanks": [d for d, s in date_summaries.items() if s["pclose_blanks"] > 0],
        "dates_with_phi_plo_blanks": [d for d, s in date_summaries.items() if s["phi_blanks"] > 0 or s["plo_blanks"] > 0],
    }

def audit_user_hist():
    """Audit user_historical_info.csv for missing/blank patterns."""
    path = os.path.join(ROOT, "user_historical_info.csv")
    if not os.path.exists(path):
        return {"error": "user_historical_info.csv not found"}
    
    col_counts = {}
    col_blanks = {}
    total_rows = 0
    
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_rows += 1
            for col, val in row.items():
                col_counts[col] = col_counts.get(col, 0) + 1
                is_blank = val is None or val.strip() == ""
                if is_blank:
                    col_blanks[col] = col_blanks.get(col, 0) + 1
    
    col_missing_rates = {}
    for col in sorted(col_counts.keys()):
        blank_count = col_blanks.get(col, 0)
        col_missing_rates[col] = {
            "total": col_counts[col],
            "blanks": blank_count,
            "missing_rate": round(blank_count / col_counts[col], 4) if col_counts[col] > 0 else 0,
        }
    
    return {
        "total_rows": total_rows,
        "col_missing_rates": col_missing_rates,
    }

def audit_train_labels():
    """Check train_labels.csv stats."""
    path = os.path.join(ROOT, "data", "train_labels.csv")
    dates = set()
    total = 0
    moved = 0
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            dates.add(row["date"])
            if row["moved"].strip().lower() in ("true", "1"):
                moved += 1
    return {
        "total_rows": total,
        "num_dates": len(dates),
        "moved_count": moved,
        "not_moved_count": total - moved,
        "base_rate": round(moved / total, 4) if total > 0 else 0,
    }

def main():
    info_audit = audit_info_files()
    user_audit = audit_user_hist()
    label_audit = audit_train_labels()
    
    report = {
        "info_files": info_audit,
        "user_historical_info": user_audit,
        "train_labels": label_audit,
    }
    
    out_path = os.path.join(ROOT, "results_v2", "phase0_audit.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    
    # Print summary
    print("=== Phase 0: Repository & Data Audit ===")
    print(f"\nInfo files: {info_audit['total_dates']} dates, {info_audit['total_rows']} rows")
    print(f"Masked dates (vix blanked): {len(info_audit['masked_dates'])}")
    print(f"  Masked: {info_audit['masked_dates']}")
    print(f"Dates with pclose blanks: {info_audit['dates_with_pclose_blanks']}")
    print(f"Dates with phi/plo blanks: {info_audit['dates_with_phi_plo_blanks']}")
    
    print("\nPer-column missing rates in info files:")
    for col, stats in sorted(info_audit["col_missing_rates"].items(), key=lambda x: -x[1]["missing_rate"]):
        if stats["missing_rate"] > 0:
            print(f"  {col}: {stats['missing_rate']*100:.1f}% ({stats['blanks']}/{stats['total']})")
    
    print(f"\nUser hist info: {user_audit.get('total_rows', 'N/A')} rows")
    if "col_missing_rates" in user_audit:
        for col, stats in sorted(user_audit["col_missing_rates"].items(), key=lambda x: -x[1]["missing_rate"]):
            if stats["missing_rate"] > 0:
                print(f"  {col}: {stats['missing_rate']*100:.1f}% ({stats['blanks']}/{stats['total']})")
    
    print(f"\nTrain labels: {label_audit['total_rows']} rows, {label_audit['num_dates']} dates")
    print(f"  Base rate (moved): {label_audit['base_rate']*100:.1f}%")
    print(f"  Moved: {label_audit['moved_count']}, Not moved: {label_audit['not_moved_count']}")
    
    print(f"\nAudit saved to {out_path}")

if __name__ == "__main__":
    main()
