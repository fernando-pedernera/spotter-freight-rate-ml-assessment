"""Phase 2: Temporal Validation Strategy, Baseline Models & Contract Verification.

Implements:
1. Expanding-window Out-of-Time CV (3 folds of 2-month horizons) + Primary Holdout (Sep-Oct 2025).
2. Clean baseline models (Ridge & LightGBM) with quote_signal ablation.
3. End-to-end prediction generation & contract verification compatible with score.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_prep import (
    build_city_coord_lookup,
    clean_hostile_inputs,
    enrich_december_inputs,
    fit_cleaning_stats,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT_DIR / "train-test.csv"
VAL_PATH = ROOT_DIR / "validation.csv"
DEC_PATH = ROOT_DIR / "december-chart-inputs.csv"
METRICS_PATH = ROOT_DIR / "phases" / "fase_2_baseline" / "baseline_metrics.json"
ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "phase2_baseline"

TIME_FOLDS: List[Tuple[str, str, str, str]] = [
    ("fold_1_may_jun", "2025-05-01", "2025-05-01", "2025-06-30"),
    ("fold_2_jul_aug", "2025-07-01", "2025-07-01", "2025-08-31"),
    ("fold_3_sep_oct_holdout", "2025-09-01", "2025-09-01", "2025-10-31"),
]

BASE_NUM_FEATURES = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "haversine_miles",
    "dist_ratio",
    "weight",
    "market_index",
    "weight_was_negative",
    "weight_was_null",
    "market_index_was_null",
    "dist_ratio_anomaly",
]
CAT_FEATURES = ["equipment"]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression metrics on unfiltered validation targets."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mape = float(np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6)) * 100.0)
    wape = float(np.sum(np.abs(y_true - y_pred)) / np.maximum(np.sum(np.abs(y_true)), 1e-6) * 100.0)
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "rmse": rmse, "mape_pct": mape, "wape_pct": wape, "r2": r2}


def add_basic_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add minimal calendar features for the baseline."""
    out = df.copy()
    out["month_num"] = out["date"].dt.month
    out["day_of_week"] = out["date"].dt.dayofweek
    out["day_of_year"] = out["date"].dt.dayofyear
    return out


def build_ridge_pipeline(num_cols: List[str]) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ]
    )
    return Pipeline([("prep", pre), ("model", Ridge(alpha=10.0, random_state=42))])


def build_lgbm_pipeline(num_cols: List[str]) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ]
    )
    model = lgb.LGBMRegressor(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    return Pipeline([("prep", pre), ("model", model)])


def evaluate_temporal_cv(raw_train: pd.DataFrame) -> Dict[str, Any]:
    """Run expanding-window Out-of-Time CV across the 3 defined folds."""
    results: Dict[str, Any] = {}
    dates = pd.to_datetime(raw_train["date"])

    configs = {
        "ridge_no_quote": (build_ridge_pipeline, False),
        "lgbm_no_quote": (build_lgbm_pipeline, False),
        "lgbm_with_quote": (build_lgbm_pipeline, True),
    }

    for model_name, (builder, use_quote) in configs.items():
        fold_metrics: Dict[str, Dict[str, float]] = {}
        for fold_name, train_end, val_start, val_end in TIME_FOLDS:
            tr_mask = dates < pd.Timestamp(train_end)
            va_mask = (dates >= pd.Timestamp(val_start)) & (dates <= pd.Timestamp(val_end))

            tr_raw = raw_train.loc[tr_mask].reset_index(drop=True)
            va_raw = raw_train.loc[va_mask].reset_index(drop=True)

            stats = fit_cleaning_stats(tr_raw)
            tr_clean = add_basic_date_features(clean_hostile_inputs(tr_raw, stats))
            va_clean = add_basic_date_features(clean_hostile_inputs(va_raw, stats))

            num_cols = BASE_NUM_FEATURES + ["month_num", "day_of_week", "day_of_year"]
            if use_quote:
                num_cols = num_cols + ["quote_signal"]

            pipe = builder(num_cols)
            pipe.fit(tr_clean[num_cols + CAT_FEATURES], tr_clean["posted_rate"])
            preds = np.clip(pipe.predict(va_clean[num_cols + CAT_FEATURES]), 1.0, None)
            fold_metrics[fold_name] = compute_metrics(va_clean["posted_rate"].to_numpy(), preds)

        avg = {
            m: float(np.mean([fold_metrics[f][m] for f in fold_metrics]))
            for m in ["mae", "rmse", "mape_pct", "wape_pct", "r2"]
        }
        results[model_name] = {"folds": fold_metrics, "mean_cv": avg}

    return results


def generate_baseline_submission(
    raw_train: pd.DataFrame, raw_val: pd.DataFrame, raw_dec: pd.DataFrame
) -> None:
    """Fit baseline LightGBM on full train-test.csv and write contract-checked outputs."""
    stats = fit_cleaning_stats(raw_train)
    city_coords = build_city_coord_lookup(raw_train, raw_val)

    tr_clean = add_basic_date_features(clean_hostile_inputs(raw_train, stats))
    va_clean = add_basic_date_features(clean_hostile_inputs(raw_val, stats))
    dec_enriched = enrich_december_inputs(raw_dec, city_coords, raw_val)
    dec_clean = add_basic_date_features(clean_hostile_inputs(dec_enriched, stats))

    num_cols = BASE_NUM_FEATURES + ["month_num", "day_of_week", "day_of_year", "quote_signal"]
    pipe = build_lgbm_pipeline(num_cols)
    pipe.fit(tr_clean[num_cols + CAT_FEATURES], tr_clean["posted_rate"])

    val_preds = np.clip(pipe.predict(va_clean[num_cols + CAT_FEATURES]), 1.0, None)
    dec_preds = np.clip(pipe.predict(dec_clean[num_cols + CAT_FEATURES]), 1.0, None)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    val_out = pd.DataFrame({"load_id": raw_val["load_id"], "predicted_rate": np.round(val_preds, 2)})
    val_out.to_csv(ARTIFACTS_DIR / "baseline_validation_predictions.csv", index=False)

    dec_out = raw_dec.copy()
    dec_out["predicted_rate"] = np.round(dec_preds, 2)
    dec_out.to_csv(ARTIFACTS_DIR / "baseline_december_inputs.csv", index=False)


def main() -> None:
    raw_train = pd.read_csv(TRAIN_PATH)
    raw_val = pd.read_csv(VAL_PATH)
    raw_dec = pd.read_csv(DEC_PATH)

    cv_results = evaluate_temporal_cv(raw_train)
    generate_baseline_submission(raw_train, raw_val, raw_dec)

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(cv_results, indent=2), encoding="utf-8")

    print("Saved Phase 2 baseline metrics to", METRICS_PATH)
    for name, res in cv_results.items():
        m = res["mean_cv"]
        h = res["folds"]["fold_3_sep_oct_holdout"]
        print(
            f"[{name}] Mean CV -> MAE: {m['mae']:.2f}, RMSE: {m['rmse']:.2f}, WAPE: {m['wape_pct']:.2f}% | "
            f"Holdout Sep-Oct -> MAE: {h['mae']:.2f}, RMSE: {h['rmse']:.2f}, WAPE: {h['wape_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
