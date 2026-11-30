"""
Single Source of Truth configuration for the Localized Heavy-Rainfall Risk Prediction System.
Centralizes schema versions, seeds, feature definitions, IMD taxonomy, regional/seasonal
partitions, model hyperparameters, and verified literature reference metadata.
"""

PROJECT_VERSION = "2.0.0-sync"
PROJECT_TITLE = "Localized Heavy-Rainfall Risk Prediction System"

# Reproducible random seeds
RANDOM_SEED = 42
BOOTSTRAP_N_ESTIMATORS = 500
BOOTSTRAP_SEED_BASE = 1000
BOOTSTRAP_JACKKNIFE_GROUPS = 20

# Decision thresholds & alert gating
DEFAULT_BINARY_THRESHOLD = 0.5300
CI_ALERT_LOWER_GATE = 0.50
HEAVY_RAINFALL_THRESHOLD_MM = 64.5
MULTICLASS_CALIBRATED_MULTIPLIERS = [0.85, 1.25, 1.20, 1.15, 1.25, 1.35, 1.40]

# Strict chronological partitioning (Zero random k-fold leakage)
CHRONOLOGICAL_SPLITS = {
    "train_years": list(range(2015, 2022)),  # 2015-2021 (7 years)
    "val_years": [2022],                     # 2022 (1 year)
    "test_years": [2023, 2024],              # 2023-2024 (2 years)
    "train_label": "2015\u20132021",
    "val_label": "2022",
    "test_label": "2023\u20132024",
}

# Spatial sampling specification for multi-variable chronological benchmark (75,000 rows)
SAMPLE_DAYS_OF_YEAR = [15, 45, 75, 105, 135, 165, 185, 205, 225, 245, 285, 335]
GRID_LAT_MIN, GRID_LAT_MAX, GRID_LAT_N = 8.5, 34.5, 25
GRID_LON_MIN, GRID_LON_MAX, GRID_LON_N = 70.0, 95.0, 25

# Synchronized feature schemas (exact column ordering)
FEATURE_COLUMNS_13 = [
    "lat",
    "lon",
    "rain_lag_1",
    "rain_lag_2",
    "rain_lag_3",
    "rain_3day_sum",
    "rain_7day_sum",
    "rain_14day_sum",
    "rain_7day_mean",
    "month",
    "day_of_year",
    "month_sin",
    "month_cos",
]

FEATURE_COLUMNS_16 = FEATURE_COLUMNS_13 + [
    "temp_c",
    "humidity_pct",
    "wind_speed_kmh",
]

FEATURE_COLUMNS_18 = [
    "lat",
    "lon",
    "elevation",
    "rain_lag_1",
    "rain_lag_2",
    "rain_lag_3",
    "rain_3day_sum",
    "rain_7day_sum",
    "rain_14day_sum",
    "rain_7day_mean",
    "cumulative_seasonal_rain",
    "month",
    "day_of_year",
    "month_sin",
    "month_cos",
    "temp_c",
    "humidity_pct",
    "wind_speed_kmh",
]

IQR_CLIP_FEATURES = [
    "rain_lag_1",
    "rain_3day_sum",
    "rain_7day_sum",
    "rain_14day_sum",
    "cumulative_seasonal_rain",
]

# Official IMD 7-Category Rainfall Intensity Classification Scheme
# Strictly aligned at 64.5 mm (< 64.5 -> Class 3, >= 64.5 -> Classes 4-6)
CLASS_MAPPING = {
    "0": {
        "id": 0,
        "name": "No Rain",
        "range": "0.0 mm",
        "min_mm": 0.0,
        "max_mm": 0.09,
        "description": "Dry conditions with zero or trace below 0.1 mm precipitation.",
        "color": "#94a3b8",
    },
    "1": {
        "id": 1,
        "name": "Very Light Rain",
        "range": "0.1\u20132.4 mm",
        "min_mm": 0.1,
        "max_mm": 2.4,
        "description": "Trace to very light scattered precipitation.",
        "color": "#38bdf8",
    },
    "2": {
        "id": 2,
        "name": "Light Rain",
        "range": "2.5\u201315.5 mm",
        "min_mm": 2.5,
        "max_mm": 15.5,
        "description": "Noticeable persistent drizzle to light showers.",
        "color": "#2563eb",
    },
    "3": {
        "id": 3,
        "name": "Moderate Rain",
        "range": "15.6\u201364.4 mm",
        "min_mm": 15.6,
        "max_mm": 64.4999,
        "description": "Sustained monsoon showers or localized thunderstorms.",
        "color": "#06b6d4",
    },
    "4": {
        "id": 4,
        "name": "Heavy Rain",
        "range": "64.5\u2013115.5 mm",
        "min_mm": 64.5,
        "max_mm": 115.5,
        "description": "Heavy rainfall triggering localized drainage waterlogging.",
        "color": "#f97316",
    },
    "5": {
        "id": 5,
        "name": "Very Heavy Rain",
        "range": "115.6\u2013204.4 mm",
        "min_mm": 115.6,
        "max_mm": 204.4,
        "description": "Intense tropical downpour with high urban flooding risk.",
        "color": "#ef4444",
    },
    "6": {
        "id": 6,
        "name": "Extremely Heavy Rain",
        "range": "> 204.4 mm",
        "min_mm": 204.4001,
        "max_mm": 1500.0,
        "description": "Catastrophic cloudburst or severe cyclonic downpour.",
        "color": "#991b1b",
    },
}

# Regularized XGBoost parameters (exact production code settings; no unexecuted early stopping)
XGB_BINARY_PARAMS = {
    "n_estimators": 120,
    "max_depth": 6,
    "learning_rate": 0.08,
    "subsample": 0.80,
    "colsample_bytree": 0.80,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "min_child_weight": 2,
    "gamma": 0.1,
    "eval_metric": "logloss",
    "tree_method": "hist",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

XGB_MULTICLASS_PARAMS = {
    "n_estimators": 120,
    "max_depth": 6,
    "learning_rate": 0.08,
    "objective": "multi:softprob",
    "num_class": 7,
    "eval_metric": "mlogloss",
    "subsample": 0.80,
    "colsample_bytree": 0.80,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": RANDOM_SEED,
    "tree_method": "hist",
    "n_jobs": -1,
}

XGB_BOOTSTRAP_BASE_PARAMS = {
    "n_estimators": 120,
    "max_depth": 6,
    "learning_rate": 0.08,
    "subsample": 0.80,
    "colsample_bytree": 0.80,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "min_child_weight": 2,
    "gamma": 0.1,
    "eval_metric": "logloss",
    "tree_method": "hist",
    "n_jobs": -1,
}

RF_BASELINE_PARAMS = {
    "n_estimators": 100,
    "max_depth": 8,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

# Mutually exclusive geographical evaluation zones (5 non-overlapping belts across continental India)
REGION_NAMES = [
    "Northern & Himalayan (28\u201335\u00b0N)",
    "Indo-Gangetic & East (22\u201328\u00b0N, \u226575\u00b0E)",
    "Western Arid Belt (22\u201328\u00b0N, <75\u00b0E)",
    "Central India (15\u201322\u00b0N)",
    "Southern Peninsular (8\u201315\u00b0N)",
]

SEASON_NAMES = [
    "Southwest Monsoon (Jun\u2013Sep)",
    "Post-Monsoon (Oct\u2013Nov)",
    "Pre-Monsoon / Summer (Mar\u2013May)",
    "Winter (Dec\u2013Feb)",
]


def assign_region(lat: float, lon: float) -> str:
    """Mutually exclusive and collectively exhaustive latitude-longitude zone classifier."""
    lat = float(lat)
    lon = float(lon)
    if lat < 15.0:
        return "Southern Peninsular (8\u201315\u00b0N)"
    if lat < 22.0:
        return "Central India (15\u201322\u00b0N)"
    if lat < 28.0:
        if lon < 75.0:
            return "Western Arid Belt (22\u201328\u00b0N, <75\u00b0E)"
        return "Indo-Gangetic & East (22\u201328\u00b0N, \u226575\u00b0E)"
    return "Northern & Himalayan (28\u201335\u00b0N)"


def assign_season(month: int) -> str:
    """Mutually exclusive IMD climatological season classifier (months 1..12)."""
    mo = int(month)
    if 6 <= mo <= 9:
        return "Southwest Monsoon (Jun\u2013Sep)"
    if 10 <= mo <= 11:
        return "Post-Monsoon (Oct\u2013Nov)"
    if 3 <= mo <= 5:
        return "Pre-Monsoon / Summer (Mar\u2013May)"
    return "Winter (Dec\u2013Feb)"


def rainfall_to_category(val_mm: float) -> int:
    """Maps continuous 24-h rainfall depth (mm) cleanly to IMD classes 0..6 (< 64.5 -> 3; >= 64.5 -> 4..6)."""
    val = float(val_mm)
    if val < 0.1:
        return 0
    if val <= 2.4:
        return 1
    if val <= 15.5:
        return 2
    if val < 64.5:
        return 3
    if val <= 115.5:
        return 4
    if val <= 204.4:
        return 5
    return 6


# Verified External Literature Reference (NOT run locally on our dataset; Bihar regional dataset)
LITERATURE_LSTM_REFERENCE = {
    "citation": "G. D. Kumar, S. Tyagi, K. C. Pradhan, and A. Shah, 'District-level rainfall and cloudburst prediction using XGBoost: A machine learning approach for early warning systems,' Informatica, vol. 49, no. 2, pp. 375-396, 2025, doi: 10.31449/inf.v49i2.7612",
    "table_source": "Table 4 (External Literature Reference - Bihar District Dataset, not comparable directly as same-split benchmark)",
    "xgboost_paper_ref": {"accuracy": 0.945},
    "lstm_paper_ref": {"accuracy": 0.912, "rmse": 0.18, "mae": 0.14, "mse": 0.0324},
    "rf_paper_ref": {"accuracy": 0.897},
}

# Archived Phase 1 13-feature Natural IMD Evaluation (from external archive logs + original zip)
ARCHIVE_NATURAL_13FEAT = {
    "dataset_description": "Full 2023-2024 IMD 0.25-deg Natural-Distribution Test Archive (13 precipitation and calendar predictors)",
    "total_test_observations": 3627499,
    "positive_heavy_events": 22978,
    "positive_prevalence": round(22978 / 3627499, 6),  # 0.006334
    "threshold": 0.863564,
    "roc_auc": 0.90132,
    "pr_auc": 0.12047,
    "recall": 0.3295,
    "precision": 0.1020,
    "f1_score": round(2 * 0.1020 * 0.3295 / (0.1020 + 0.3295), 4),
    "f2_score": 0.22782,
    "note": "Evaluated on the unstratified full-India IMD rainfall archive prior to atmospheric/topographical variable integration. Raw binary accuracy was not logged in archive artifacts; full 18-variable gridded historical weather reanalysis is not present on disk.",
}
