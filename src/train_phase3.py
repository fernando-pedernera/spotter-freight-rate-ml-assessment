"""Phase 3: Multi-Model Training, Target Reformulation (RPM), Ensemble & Error Analysis.

Compares LightGBM, CatBoost, XGBoost, and a blended ensemble predicting
rate-per-mile (rpm = posted_rate / distance) with robust Huber loss and
training-only target winsorization. Evaluates on unfiltered temporal CV folds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data_prep import (
    build_city_coord_lookup,
    clean_hostile_inputs,
    enrich_december_inputs,
    fit_cleaning_stats,
)
from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features

ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT_DIR / "train-test.csv"
VAL_PATH = ROOT_DIR / "validation.csv"
DEC_PATH = ROOT_DIR / "december-chart-inputs.csv"
OUT_DIR = ROOT_DIR / "phases" / "fase_3_modeling"

TIME_FOLDS: List[Tuple[str, str, str, str]] = [
    ("fold_1_may_jun", "2025-05-01", "2025-05-01", "2025-06-30"),
    ("fold_2_jul_aug", "2025-07-01", "2025-07-01", "2025-08-31"),
    ("fold_3_sep_oct_holdout", "2025-09-01", "2025-09-01", "2025-10-31"),
]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mape = float(np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6)) * 100.0)
    wape = float(np.sum(np.abs(y_true - y_pred)) / np.maximum(np.sum(np.abs(y_true)), 1e-6) * 100.0)
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "rmse": rmse, "mape_pct": mape, "wape_pct": wape, "r2": r2}


def _make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_lgbm() -> Pipeline:
    model = lgb.LGBMRegressor(
        objective="huber",
        alpha=0.25,
        n_estimators=700,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        subsample_freq=1,
        min_child_samples=30,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    return Pipeline([("prep", _make_preprocessor()), ("model", model)])


def build_xgb() -> Pipeline:
    model = xgb.XGBRegressor(
        objective="reg:absoluteerror",
        n_estimators=700,
        learning_rate=0.03,
        max_depth=6,
        colsample_bytree=0.85,
        subsample=0.85,
        min_child_weight=10,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    return Pipeline([("prep", _make_preprocessor()), ("model", model)])


def build_catboost() -> Pipeline:
    model = CatBoostRegressor(
        loss_function="MAE",
        iterations=900,
        learning_rate=0.04,
        depth=6,
        random_seed=42,
        verbose=0,
        thread_count=-1,
    )
    return Pipeline([("prep", _make_preprocessor()), ("model", model)])


def _segment_error_analysis(va_df: pd.DataFrame, preds: np.ndarray) -> Dict[str, Any]:
    """Analyze holdout residuals by equipment, distance bucket, and target regime."""
    df = va_df.copy()
    df["pred"] = preds
    df["abs_err"] = np.abs(df["posted_rate"] - df["pred"])
    df["true_rpm"] = df["posted_rate"] / df["distance"]

    by_equip = {}
    for eq, grp in df.groupby("equipment"):
        by_equip[str(eq)] = compute_metrics(grp["posted_rate"].to_numpy(), grp["pred"].to_numpy())

    df["dist_bucket"] = pd.cut(
        df["distance"],
        bins=[0, 300, 800, 1500, 10000],
        labels=["<300", "300-800", "800-1500", "1500+"],
    )
    by_dist = {}
    for bkt, grp in df.groupby("dist_bucket", observed=False):
        by_dist[str(bkt)] = compute_metrics(grp["posted_rate"].to_numpy(), grp["pred"].to_numpy())

    normal_mask = (df["true_rpm"] >= 1.0) & (df["true_rpm"] <= 4.0)
    by_regime = {
        "normal_rpm_1_to_4": {
            "count": int(normal_mask.sum()),
            **compute_metrics(
                df.loc[normal_mask, "posted_rate"].to_numpy(),
                df.loc[normal_mask, "pred"].to_numpy(),
            ),
        },
        "extreme_rpm_outliers": {
            "count": int((~normal_mask).sum()),
            **compute_metrics(
                df.loc[~normal_mask, "posted_rate"].to_numpy(),
                df.loc[~normal_mask, "pred"].to_numpy(),
            ),
        },
    }
    return {"by_equipment": by_equip, "by_distance_bucket": by_dist, "by_target_regime": by_regime}


def run_temporal_comparison(raw_train: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Evaluate LightGBM, XGBoost, CatBoost, and their blend across temporal CV."""
    dates = pd.to_datetime(raw_train["date"])
    builders: Dict[str, Callable[[], Pipeline]] = {
        "lgbm_rpm_huber": build_lgbm,
        "xgb_rpm_huber": build_xgb,
        "catboost_rpm_huber": build_catboost,
    }

    fold_preds: Dict[str, Dict[str, np.ndarray]] = {f[0]: {} for f in TIME_FOLDS}
    fold_truth: Dict[str, pd.DataFrame] = {}
    results: Dict[str, Any] = {m: {"folds": {}} for m in list(builders.keys()) + ["ensemble_blend"]}

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    for fold_name, train_end, val_start, val_end in TIME_FOLDS:
        tr_mask = dates < pd.Timestamp(train_end)
        va_mask = (dates >= pd.Timestamp(val_start)) & (dates <= pd.Timestamp(val_end))

        tr_raw = raw_train.loc[tr_mask].reset_index(drop=True)
        va_raw = raw_train.loc[va_mask].reset_index(drop=True)

        stats = fit_cleaning_stats(tr_raw)
        tr_feat, _, _ = build_features(clean_hostile_inputs(tr_raw, stats))
        va_feat, _, _ = build_features(clean_hostile_inputs(va_raw, stats))

        # Target reformulation + training-only winsorization of extreme label noise
        tr_rpm = tr_feat["posted_rate"] / tr_feat["distance"]
        low_q, high_q = tr_rpm.quantile(0.01), tr_rpm.quantile(0.99)
        tr_rpm_clean = tr_rpm.clip(lower=low_q, upper=high_q)

        fold_truth[fold_name] = va_feat

        for model_name, builder in builders.items():
            pipe = builder()
            pipe.fit(tr_feat[feature_cols], tr_rpm_clean)
            pred_rpm = np.clip(pipe.predict(va_feat[feature_cols]), 0.5, None)
            pred_rate = pred_rpm * va_feat["distance"].to_numpy()
            fold_preds[fold_name][model_name] = pred_rate
            results[model_name]["folds"][fold_name] = compute_metrics(
                va_feat["posted_rate"].to_numpy(), pred_rate
            )

        # Equal-weight blend of the 3 diverse GBDT families
        blend_rate = (
            fold_preds[fold_name]["lgbm_rpm_huber"]
            + fold_preds[fold_name]["xgb_rpm_huber"]
            + fold_preds[fold_name]["catboost_rpm_huber"]
        ) / 3.0
        fold_preds[fold_name]["ensemble_blend"] = blend_rate
        results["ensemble_blend"]["folds"][fold_name] = compute_metrics(
            va_feat["posted_rate"].to_numpy(), blend_rate
        )

    for model_name in results:
        folds = results[model_name]["folds"]
        results[model_name]["mean_cv"] = {
            m: float(np.mean([folds[f][m] for f in folds]))
            for m in ["mae", "rmse", "mape_pct", "wape_pct", "r2"]
        }

    # Segment error analysis on primary holdout (Sep-Oct 2025) for the ensemble
    holdout_name = "fold_3_sep_oct_holdout"
    err_analysis = _segment_error_analysis(
        fold_truth[holdout_name], fold_preds[holdout_name]["ensemble_blend"]
    )
    return results, err_analysis


def check_december_behavior(
    raw_train: pd.DataFrame, raw_val: pd.DataFrame, raw_dec: pd.DataFrame
) -> Dict[str, float]:
    """Fit ensemble on full train-test.csv and inspect December 2025 curve statistics."""
    stats = fit_cleaning_stats(raw_train)
    city_coords = build_city_coord_lookup(raw_train, raw_val)

    tr_feat, _, _ = build_features(clean_hostile_inputs(raw_train, stats))
    dec_enriched = enrich_december_inputs(raw_dec, city_coords, raw_val)
    dec_feat, _, _ = build_features(clean_hostile_inputs(dec_enriched, stats))

    tr_rpm = tr_feat["posted_rate"] / tr_feat["distance"]
    low_q, high_q = tr_rpm.quantile(0.01), tr_rpm.quantile(0.99)
    tr_rpm_clean = tr_rpm.clip(lower=low_q, upper=high_q)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    preds = []
    for builder in [build_lgbm, build_xgb, build_catboost]:
        pipe = builder()
        pipe.fit(tr_feat[feature_cols], tr_rpm_clean)
        pred_rpm = np.clip(pipe.predict(dec_feat[feature_cols]), 0.5, None)
        preds.append(pred_rpm * dec_feat["distance"].to_numpy())

    dec_rate = np.mean(preds, axis=0)
    return {
        "dec_min": float(dec_rate.min()),
        "dec_max": float(dec_rate.max()),
        "dec_mean": float(dec_rate.mean()),
        "dec_std": float(dec_rate.std()),
    }


def main() -> None:
    raw_train = pd.read_csv(TRAIN_PATH)
    raw_val = pd.read_csv(VAL_PATH)
    raw_dec = pd.read_csv(DEC_PATH)

    results, err_analysis = run_temporal_comparison(raw_train)
    dec_stats = check_december_behavior(raw_train, raw_val, raw_dec)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "model_comparison.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "error_analysis.json").write_text(
        json.dumps({"holdout_sep_oct_ensemble": err_analysis, "december_curve_stats": dec_stats}, indent=2),
        encoding="utf-8",
    )

    for name, res in results.items():
        m = res["mean_cv"]
        h = res["folds"]["fold_3_sep_oct_holdout"]
        print(
            f"[{name}] Mean CV -> MAE: {m['mae']:.2f}, RMSE: {m['rmse']:.2f}, WAPE: {m['wape_pct']:.2f}% | "
            f"Holdout Sep-Oct -> MAE: {h['mae']:.2f}, RMSE: {h['rmse']:.2f}, WAPE: {h['wape_pct']:.2f}%"
        )
    print("December 2025 curve stats:", dec_stats)


if __name__ == "__main__":
    main()
