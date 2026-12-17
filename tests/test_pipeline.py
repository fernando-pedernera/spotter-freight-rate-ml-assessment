"""Unit and contract tests for the Spotter Freight Rate ML pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from data_prep import (  # noqa: E402
    build_city_coord_lookup,
    clean_hostile_inputs,
    enrich_december_inputs,
    fit_cleaning_stats,
)
from features import NUMERIC_FEATURES, build_features  # noqa: E402


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "load_id": ["TR-1", "TR-2", "TR-3"],
            "pickup": ["Lexington", "Richmond", "UnknownCityA"],
            "delivery": ["Fort Wayne", "Baltimore", "UnknownCityB"],
            "pickup_lat": [38.04, 37.54, 35.00],
            "pickup_lon": [-84.50, -77.43, -90.00],
            "delivery_lat": [41.07, 39.29, 36.00],
            "delivery_lon": [-85.13, -76.61, -88.00],
            "distance": [360.0, 150.0, 200.0],
            "equipment": ["Dry Van", "Reefer", "Dry Van"],
            "weight": [-32000.0, np.nan, 28000.0],
            "date": ["2025-12-01", "2025-12-02", "2025-12-03"],
            "market_index": [0.95, np.nan, 0.90],
            "quote_signal": [2.10, 2.30, 2.00],
        }
    )


def test_hostile_weight_and_null_cleaning() -> None:
    df = _sample_df()
    stats = fit_cleaning_stats(df)
    cleaned = clean_hostile_inputs(df, stats)

    assert (cleaned["weight"] > 0).all()
    assert cleaned.loc[0, "weight"] == 32000.0
    assert cleaned.loc[0, "weight_was_negative"] == 1
    assert cleaned.loc[1, "weight_was_null"] == 1
    assert cleaned.loc[1, "market_index_was_null"] == 1
    assert not cleaned["market_index"].isna().any()


def test_geospatial_features_no_nans_and_unseen_city_invariance() -> None:
    df = _sample_df()
    stats = fit_cleaning_stats(df)
    cleaned = clean_hostile_inputs(df, stats)
    feat_a, num_cols, _ = build_features(cleaned)

    assert num_cols == NUMERIC_FEATURES
    assert not feat_a[num_cols].isna().any().any()

    # Changing city names while keeping coordinates identical must yield identical features
    renamed = cleaned.copy()
    renamed["pickup"] = "BrandNewCityX"
    renamed["delivery"] = "BrandNewCityY"
    feat_b, _, _ = build_features(renamed)
    pd.testing.assert_frame_equal(feat_a[num_cols], feat_b[num_cols])


def test_december_enrichment_preserves_31_days_and_adds_coords() -> None:
    dec = pd.read_csv(ROOT_DIR / "december-chart-inputs.csv")
    val = pd.read_csv(ROOT_DIR / "validation.csv")
    coords = build_city_coord_lookup(val)

    enriched = enrich_december_inputs(dec, coords, val)
    assert len(enriched) == 31
    for col in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index", "quote_signal"]:
        assert col in enriched.columns
        assert not enriched[col].isna().any()


def test_submission_contracts() -> None:
    val_pred_path = ROOT_DIR / "validation_predictions.csv"
    dec_pred_path = ROOT_DIR / "december-chart-inputs.csv"

    val_pred = pd.read_csv(val_pred_path)
    assert list(val_pred.columns) == ["load_id", "predicted_rate"]
    assert len(val_pred) == 12_000
    assert not val_pred["predicted_rate"].isna().any()
    assert (val_pred["predicted_rate"] > 0).all()

    dec_pred = pd.read_csv(dec_pred_path)
    assert len(dec_pred) == 31
    assert not dec_pred["predicted_rate"].isna().any()
    assert (dec_pred["predicted_rate"] > 0).all()
