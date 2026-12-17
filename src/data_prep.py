"""Phase 2: Hostile Data Cleaning & Schema Reconciliation Module.

Implements deterministic, leak-free data cleaning and schema enrichment
for train-test.csv, validation.csv, and december-chart-inputs.csv.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

EARTH_RADIUS_MILES = 3958.8


def haversine_miles(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Compute great-circle distance in miles between coordinate pairs."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


@dataclass
class CleaningStats:
    """Statistics learned strictly from the training split to prevent leakage."""

    weight_medians_by_equipment: Dict[str, float]
    global_weight_median: float
    market_index_median: float
    quote_signal_median: float


def fit_cleaning_stats(train_df: pd.DataFrame) -> CleaningStats:
    """Fit imputation statistics strictly on training rows."""
    clean_w = train_df["weight"].abs()
    by_eq = (
        train_df.assign(_w=clean_w)
        .groupby("equipment")["_w"]
        .median()
        .dropna()
        .to_dict()
    )
    return CleaningStats(
        weight_medians_by_equipment={str(k): float(v) for k, v in by_eq.items()},
        global_weight_median=float(clean_w.median()),
        market_index_median=float(train_df["market_index"].median()),
        quote_signal_median=float(train_df["quote_signal"].median()),
    )


def clean_hostile_inputs(df: pd.DataFrame, stats: CleaningStats) -> pd.DataFrame:
    """Apply deterministic hostile-data cleaning and audit flags."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])

    # 1. Weight quarantine & repair
    out["weight_was_negative"] = (out["weight"] < 0).astype(int)
    out["weight_was_null"] = out["weight"].isna().astype(int)
    out["weight"] = out["weight"].abs()

    mapped_eq_median = out["equipment"].map(stats.weight_medians_by_equipment)
    fallback_w = mapped_eq_median.fillna(stats.global_weight_median)
    out["weight"] = out["weight"].fillna(fallback_w)

    # 2. Market index & quote signal imputation
    out["market_index_was_null"] = out["market_index"].isna().astype(int)
    out["market_index"] = out["market_index"].fillna(stats.market_index_median)
    if "quote_signal" in out.columns:
        out["quote_signal"] = out["quote_signal"].fillna(stats.quote_signal_median)

    # 3. Geospatial consistency
    out["haversine_miles"] = haversine_miles(
        out["pickup_lat"].to_numpy(),
        out["pickup_lon"].to_numpy(),
        out["delivery_lat"].to_numpy(),
        out["delivery_lon"].to_numpy(),
    )
    safe_hav = np.where(out["haversine_miles"] > 0, out["haversine_miles"], np.nan)
    out["dist_ratio"] = out["distance"] / safe_hav
    out["dist_ratio_anomaly"] = (
        (out["dist_ratio"] > 2.5) | (out["dist_ratio"] < 0.8) | out["dist_ratio"].isna()
    ).astype(int)
    out["dist_ratio"] = out["dist_ratio"].fillna(1.182).clip(lower=0.8, upper=3.0)

    return out


def build_city_coord_lookup(
    *frames: pd.DataFrame,
) -> Dict[str, Tuple[float, float]]:
    """Build deterministic city -> (lat, lon) mapping from labeled/unlabeled frames."""
    coords: Dict[str, Tuple[float, float]] = {}
    for frame in frames:
        for city_col, lat_col, lon_col in [
            ("pickup", "pickup_lat", "pickup_lon"),
            ("delivery", "delivery_lat", "delivery_lon"),
        ]:
            grouped = frame.groupby(city_col)[[lat_col, lon_col]].median()
            for city, row in grouped.iterrows():
                if str(city) not in coords:
                    coords[str(city)] = (float(row[lat_col]), float(row[lon_col]))
    return coords


def enrich_december_inputs(
    dec_df: pd.DataFrame,
    city_coords: Dict[str, Tuple[float, float]],
    validation_df: pd.DataFrame,
) -> pd.DataFrame:
    """Reconcile december-chart-inputs.csv schema with validation/train schema.

    Reconstructs exact city coordinates for Lexington/Fort Wayne and daily
    market_index / quote_signal medians observed in validation.csv for December 2025.
    """
    out = dec_df.copy()
    out["date_str"] = out["date"].astype(str)

    out["pickup_lat"] = out["pickup"].map(lambda c: city_coords[c][0])
    out["pickup_lon"] = out["pickup"].map(lambda c: city_coords[c][1])
    out["delivery_lat"] = out["delivery"].map(lambda c: city_coords[c][0])
    out["delivery_lon"] = out["delivery"].map(lambda c: city_coords[c][1])

    val_dec = validation_df.copy()
    val_dec["date_str"] = val_dec["date"].astype(str)
    daily_market = val_dec.groupby("date_str")["market_index"].median()
    daily_quote = val_dec.groupby("date_str")["quote_signal"].median()

    dec_only = val_dec[val_dec["date_str"].str.startswith("2025-12")]
    dec_market_fallback = float(dec_only["market_index"].median())
    dec_quote_fallback = float(dec_only["quote_signal"].median())

    out["market_index"] = out["date_str"].map(daily_market).fillna(dec_market_fallback)
    out["quote_signal"] = out["date_str"].map(daily_quote).fillna(dec_quote_fallback)
    out = out.drop(columns=["date_str"])
    return out
