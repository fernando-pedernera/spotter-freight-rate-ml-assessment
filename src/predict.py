"""Phase 4: Production Training & Inference Pipeline.

Trains the 3-family GBDT ensemble (XGBoost + CatBoost + LightGBM) on
train-test.csv predicting rate-per-mile (rpm) with training-only winsorization,
and generates:
  1. validation_predictions.csv (aligned to validation-predictions-template.csv)
  2. december-chart-inputs.csv (with populated predicted_rate)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from data_prep import (
    build_city_coord_lookup,
    clean_hostile_inputs,
    enrich_december_inputs,
    fit_cleaning_stats,
)
from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features
from train_phase3 import build_catboost, build_lgbm, build_xgb

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN = ROOT_DIR / "train-test.csv"
DEFAULT_VAL = ROOT_DIR / "validation.csv"
DEFAULT_TEMPLATE = ROOT_DIR / "validation-predictions-template.csv"
DEFAULT_DEC = ROOT_DIR / "december-chart-inputs.csv"
DEFAULT_VAL_OUT = ROOT_DIR / "validation_predictions.csv"


def train_and_predict(
    raw_train: pd.DataFrame,
    raw_val: pd.DataFrame,
    raw_dec: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit 3-family GBDT ensemble and predict validation and December rates."""
    stats = fit_cleaning_stats(raw_train)
    city_coords = build_city_coord_lookup(raw_train, raw_val)

    tr_feat, _, _ = build_features(clean_hostile_inputs(raw_train, stats))
    va_feat, _, _ = build_features(clean_hostile_inputs(raw_val, stats))
    dec_enriched = enrich_december_inputs(raw_dec, city_coords, raw_val)
    dec_feat, _, _ = build_features(clean_hostile_inputs(dec_enriched, stats))

    tr_rpm = tr_feat["posted_rate"] / tr_feat["distance"]
    low_q, high_q = tr_rpm.quantile(0.01), tr_rpm.quantile(0.99)
    tr_rpm_clean = tr_rpm.clip(lower=low_q, upper=high_q)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    weights = {"xgb": 0.40, "catboost": 0.35, "lgbm": 0.25}
    builders = {"xgb": build_xgb, "catboost": build_catboost, "lgbm": build_lgbm}

    val_rpm_blend = np.zeros(len(va_feat), dtype=float)
    dec_rpm_blend = np.zeros(len(dec_feat), dtype=float)

    for name, builder in builders.items():
        pipe = builder()
        pipe.fit(tr_feat[feature_cols], tr_rpm_clean)
        val_rpm = np.clip(pipe.predict(va_feat[feature_cols]), 0.5, None)
        dec_rpm = np.clip(pipe.predict(dec_feat[feature_cols]), 0.5, None)
        val_rpm_blend += weights[name] * val_rpm
        dec_rpm_blend += weights[name] * dec_rpm

    val_rates = np.clip(val_rpm_blend * va_feat["distance"].to_numpy(), 1.0, None)
    dec_rates = np.clip(dec_rpm_blend * dec_feat["distance"].to_numpy(), 1.0, None)
    return val_rates, dec_rates


def main() -> None:
    parser = argparse.ArgumentParser(description="Run production freight rate prediction pipeline.")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--validation", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--december", type=Path, default=DEFAULT_DEC)
    parser.add_argument("--val-out", type=Path, default=DEFAULT_VAL_OUT)
    parser.add_argument("--dec-out", type=Path, default=DEFAULT_DEC)
    args = parser.parse_args()

    raw_train = pd.read_csv(args.train)
    raw_val = pd.read_csv(args.validation)
    template = pd.read_csv(args.template)
    raw_dec = pd.read_csv(args.december)

    val_rates, dec_rates = train_and_predict(raw_train, raw_val, raw_dec)

    # Align predictions strictly by load_id with the provided template
    pred_map = dict(zip(raw_val["load_id"].astype(str), np.round(val_rates, 2)))
    val_out = template[["load_id"]].copy()
    val_out["predicted_rate"] = val_out["load_id"].astype(str).map(pred_map)
    if val_out["predicted_rate"].isna().any():
        raise ValueError("Missing predicted_rate after load_id alignment with template.")

    val_out.to_csv(args.val_out, index=False)

    dec_out = raw_dec.copy()
    dec_out["predicted_rate"] = np.round(dec_rates, 2)
    dec_out.to_csv(args.dec_out, index=False)

    print(f"Wrote {len(val_out):,} validation predictions to {args.val_out}")
    print(f"Wrote {len(dec_out)} December chart predictions to {args.dec_out}")


if __name__ == "__main__":
    main()
