# Spotter — Freight Rate ML Assessment

End-to-end, reproducible Machine Learning solution for Spotter's Freight Rate Prediction Challenge.

## Repository Structure

```text
├── src/
│   ├── eda_phase1.py          # Phase 1: Hostile data audit & EDA
│   ├── data_prep.py           # Phase 2: Leak-free cleaning & schema reconciliation
│   ├── baseline_phase2.py     # Phase 2: Expanding-window temporal CV & baselines
│   ├── features.py            # Phase 3: 40 city-agnostic geospatial & calendar features
│   ├── train_phase3.py        # Phase 3: Multi-model comparison (LGBM/XGB/CatBoost) & error analysis
│   └── predict.py             # Phase 4: Production 3-family ensemble inference
├── tests/
│   └── test_pipeline.py       # Unit & submission contract tests (pytest)
├── score.py                   # Official Spotter validator & December chart generator
├── requirements.txt
├── validation_predictions.csv # Final 12,000 predictions
├── december-chart-inputs.csv  # Final 31 December 2025 predictions
└── scorer_results/candidate_december.png
```

## Quickstart & Reproducibility

1. **Install dependencies**:
   ```bash
   python -m pip install -r requirements.txt
   ```

2. **Run full training & inference pipeline**:
   ```bash
   python src/predict.py
   ```
   This generates `validation_predictions.csv` (12,000 rows aligned to `validation-predictions-template.csv`) and updates `december-chart-inputs.csv` (31 rows).

3. **Validate outputs & generate the December chart**:
   ```bash
   python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv
   ```

4. **Run automated tests**:
   ```bash
   python -m pytest -v
   ```

## Methodology Summary

- **Temporal Validation**: Expanding-Window Out-of-Time CV across three 2-month horizons (`May–Jun`, `Jul–Aug`, `Sep–Oct`), matching the 2-month `validation.csv` horizon (`Nov–Dec`) without temporal leakage.
- **Hostile-Data Cleaning**: Train-only imputation statistics (`src/data_prep.py`), `abs(weight)` with audit flags for negative weights, Haversine distance checks, and `[P1, P99]` train-only target winsorization.
- **Features & Model**: Target reformulated to `rpm = posted_rate / distance`, 40 city-agnostic geometric and calendar features (`src/features.py`) to generalize to unseen cities, and a 3-family GBDT ensemble (`40% XGBoost L1 + 35% CatBoost MAE + 25% LightGBM Huber`).

