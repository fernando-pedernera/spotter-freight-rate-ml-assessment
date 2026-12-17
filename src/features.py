"""Phase 3: Domain Feature Engineering for Freight Rate Prediction.

All spatial features are purely geometric (coordinate-based) so the model
generalizes seamlessly to unseen cities in validation.csv.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

US_HOLIDAY_DATES_2025 = pd.to_datetime(
    [
        "2025-01-01",  # New Year's Day
        "2025-05-26",  # Memorial Day
        "2025-07-04",  # Independence Day
        "2025-09-01",  # Labor Day
        "2025-11-27",  # Thanksgiving
        "2025-12-25",  # Christmas Day
    ]
)

NUMERIC_FEATURES: List[str] = [
    # Geospatial & lane geometry
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "log_distance",
    "inv_distance",
    "haversine_miles",
    "dist_ratio",
    "excess_miles",
    "delta_lat",
    "delta_lon",
    "abs_delta_lat",
    "abs_delta_lon",
    "bearing_sin",
    "bearing_cos",
    "mid_lat",
    "mid_lon",
    # Load & audit flags
    "weight",
    "weight_k",
    "is_heavy_load",
    "weight_was_negative",
    "weight_was_null",
    "market_index_was_null",
    "dist_ratio_anomaly",
    # Market & calendar
    "market_index",
    "log_market_index",
    "month_num",
    "day_of_week",
    "day_of_month",
    "day_of_year",
    "week_of_year",
    "is_weekend",
    "is_month_end",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "days_to_nearest_holiday",
    "is_holiday_window",
]

CATEGORICAL_FEATURES: List[str] = ["equipment"]


def _bearing_radians(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dlon = np.radians(lon2 - lon1)
    x = np.sin(dlon) * np.cos(phi2)
    y = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlon)
    return np.arctan2(x, y)


def _min_days_to_holiday(dates: pd.Series) -> np.ndarray:
    d_vals = dates.to_numpy(dtype="datetime64[D]")
    h_vals = US_HOLIDAY_DATES_2025.to_numpy(dtype="datetime64[D]")
    diffs = np.abs((d_vals[:, None] - h_vals[None, :]).astype(int))
    return diffs.min(axis=1)


def build_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Create geospatial, load, market, and calendar features from cleaned dataframe."""
    out = df.copy()

    # Distance & short-haul fixed-cost features
    out["log_distance"] = np.log1p(out["distance"])
    out["inv_distance"] = 1.0 / (out["distance"] + 10.0)
    out["excess_miles"] = np.maximum(0.0, out["distance"] - out["haversine_miles"])

    # Coordinate geometry (city-name-free)
    out["delta_lat"] = out["delivery_lat"] - out["pickup_lat"]
    out["delta_lon"] = out["delivery_lon"] - out["pickup_lon"]
    out["abs_delta_lat"] = out["delta_lat"].abs()
    out["abs_delta_lon"] = out["delta_lon"].abs()
    out["mid_lat"] = 0.5 * (out["pickup_lat"] + out["delivery_lat"])
    out["mid_lon"] = 0.5 * (out["pickup_lon"] + out["delivery_lon"])

    bearing = _bearing_radians(
        out["pickup_lat"].to_numpy(),
        out["pickup_lon"].to_numpy(),
        out["delivery_lat"].to_numpy(),
        out["delivery_lon"].to_numpy(),
    )
    out["bearing_sin"] = np.sin(bearing)
    out["bearing_cos"] = np.cos(bearing)

    # Load features
    out["weight_k"] = out["weight"] / 1000.0
    out["is_heavy_load"] = (out["weight"] >= 40_000.0).astype(int)

    # Market features
    out["log_market_index"] = np.log(np.maximum(out["market_index"], 1e-4))

    # Calendar & US holiday proximity
    dt = out["date"]
    out["month_num"] = dt.dt.month
    out["day_of_week"] = dt.dt.dayofweek
    out["day_of_month"] = dt.dt.day
    out["day_of_year"] = dt.dt.dayofyear
    out["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_month_end"] = dt.dt.is_month_end.astype(int)

    out["dow_sin"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * out["day_of_year"] / 365.0)
    out["doy_cos"] = np.cos(2.0 * np.pi * out["day_of_year"] / 365.0)

    days_hol = _min_days_to_holiday(dt)
    out["days_to_nearest_holiday"] = days_hol
    out["is_holiday_window"] = (days_hol <= 3).astype(int)

    return out, NUMERIC_FEATURES, CATEGORICAL_FEATURES
