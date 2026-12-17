"""Phase 1: Hostile Data Audit & Exploratory Data Analysis (EDA).

Applies FDE (hostile data ingestion & quarantine), AI Engineering (data-centric
auditing), and ML (geospatial/temporal profiling) principles to inspect
train-test.csv, validation.csv, and december-chart-inputs.csv.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT_DIR / "train-test.csv"
VAL_PATH = ROOT_DIR / "validation.csv"
DEC_PATH = ROOT_DIR / "december-chart-inputs.csv"
OUTPUT_PATH = ROOT_DIR / "phases" / "fase_1_eda" / "eda_summary.json"

EARTH_RADIUS_MILES = 3958.8


def haversine_miles(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    """Compute great-circle distance in miles between coordinate pairs."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def audit_dataset(df: pd.DataFrame, name: str, has_target: bool) -> dict[str, Any]:
    """Run data quality, schema, and distribution checks on a freight dataset."""
    work = df.copy()
    work["month"] = work["date"].astype(str).str[:7]
    work["haversine_miles"] = haversine_miles(
        work["pickup_lat"], work["pickup_lon"], work["delivery_lat"], work["delivery_lon"]
    )
    work["dist_ratio"] = work["distance"] / work["haversine_miles"].replace(0, np.nan)

    city_coord_std = float(
        work.groupby("pickup")[["pickup_lat", "pickup_lon"]].std().max().max()
    )

    summary: dict[str, Any] = {
        "name": name,
        "rows": int(len(work)),
        "columns": list(df.columns),
        "date_min": str(work["date"].min()),
        "date_max": str(work["date"].max()),
        "unique_dates": int(work["date"].nunique()),
        "duplicate_load_ids": int(work["load_id"].duplicated().sum()),
        "null_counts": {k: int(v) for k, v in work.isna().sum().items() if v > 0},
        "negative_weights": int((work["weight"] < 0).sum()),
        "zero_weights": int((work["weight"] == 0).sum()),
        "unique_pickup_cities": int(work["pickup"].nunique()),
        "unique_delivery_cities": int(work["delivery"].nunique()),
        "max_within_city_coord_std": city_coord_std,
        "dist_ratio_median": float(work["dist_ratio"].median()),
        "dist_ratio_anomalies_gt_2_5": int((work["dist_ratio"] > 2.5).sum()),
        "dist_ratio_anomalies_lt_0_8": int((work["dist_ratio"] < 0.8).sum()),
        "market_index_median": float(work["market_index"].median()),
        "quote_signal_median": float(work["quote_signal"].median()),
        "equipment_counts": {k: int(v) for k, v in work["equipment"].value_counts().items()},
    }

    if has_target:
        work["rpm"] = work["posted_rate"] / work["distance"]
        work["abs_rpm_quote_diff"] = (work["rpm"] - work["quote_signal"]).abs()

        monthly = {}
        for month, grp in work.groupby("month"):
            monthly[str(month)] = {
                "rows": int(len(grp)),
                "market_index_median": float(grp["market_index"].median()),
                "quote_signal_median": float(grp["quote_signal"].median()),
                "rpm_median": float(grp["rpm"].median()),
                "rpm_quote_corr": float(grp["rpm"].corr(grp["quote_signal"])),
                "frac_rpm_within_0_05_of_quote": float((grp["abs_rpm_quote_diff"] < 0.05).mean()),
            }

        summary["target"] = {
            "posted_rate_min": float(work["posted_rate"].min()),
            "posted_rate_median": float(work["posted_rate"].median()),
            "posted_rate_max": float(work["posted_rate"].max()),
            "rpm_p01": float(work["rpm"].quantile(0.01)),
            "rpm_p50": float(work["rpm"].median()),
            "rpm_p99": float(work["rpm"].quantile(0.99)),
            "rpm_lt_1_0": int((work["rpm"] < 1.0).sum()),
            "rpm_gt_4_0": int((work["rpm"] > 4.0).sum()),
            "rpm_gt_5_0": int((work["rpm"] > 5.0).sum()),
            "monthly_breakdown": monthly,
        }
    else:
        # Check quote_signal relationship with equipment & distance in validation
        summary["quote_signal_by_equipment_median"] = {
            k: float(v)
            for k, v in work.groupby("equipment")["quote_signal"].median().items()
        }
        summary["quote_signal_distance_corr_by_month"] = {
            str(m): float(g["quote_signal"].corr(g["distance"]))
            for m, g in work.groupby("month")
        }

    return summary


def main() -> None:
    tr = pd.read_csv(TRAIN_PATH)
    va = pd.read_csv(VAL_PATH)
    dc = pd.read_csv(DEC_PATH)

    tr_cities = set(tr["pickup"]).union(set(tr["delivery"]))
    va_cities = set(va["pickup"]).union(set(va["delivery"]))
    unseen_cities = sorted(va_cities - tr_cities)

    report = {
        "train_test": audit_dataset(tr, "train-test.csv", has_target=True),
        "validation": audit_dataset(va, "validation.csv", has_target=False),
        "december_chart_inputs": {
            "rows": int(len(dc)),
            "columns": list(dc.columns),
            "date_min": str(dc["date"].min()),
            "date_max": str(dc["date"].max()),
            "missing_from_schema_vs_validation": sorted(
                set(va.columns) - set(dc.columns)
            ),
        },
        "cross_dataset_checks": {
            "unseen_cities_in_validation": unseen_cities,
            "unseen_cities_count": len(unseen_cities),
            "lexington_in_train": "Lexington" in tr_cities,
            "fort_wayne_in_train": "Fort Wayne" in tr_cities,
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 1 EDA summary to {OUTPUT_PATH}")
    print(f"Train rows: {report['train_test']['rows']} | Val rows: {report['validation']['rows']} | Dec rows: {report['december_chart_inputs']['rows']}")
    print(f"Unseen cities in validation ({len(unseen_cities)}): {unseen_cities}")
    print("Quote signal vs distance corr in validation by month:", report["validation"]["quote_signal_distance_corr_by_month"])


if __name__ == "__main__":
    main()
