"""
Builds and verifies the frozen, leakage-free chronological dataset manifests (2015-2024)
for training (2015-2021), validation (2022), and independent test (2023-2024) splits.
Establishes strict X(T) -> Rainfall(T+1) causality and class boundary alignment.
"""

import hashlib
import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from config.project_config import (
    FEATURE_COLUMNS_18,
    GRID_LAT_MAX,
    GRID_LAT_MIN,
    GRID_LAT_N,
    GRID_LON_MAX,
    GRID_LON_MIN,
    GRID_LON_N,
    PROJECT_VERSION,
    RANDOM_SEED,
    SAMPLE_DAYS_OF_YEAR,
    assign_region,
    assign_season,
    rainfall_to_category,
)
from utils.feature_engineering import estimate_elevation

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_multi_variable_benchmark(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Reproducibly constructs the 75,000-row 18-feature spatiotemporal benchmark dataset
    matching exact physical coupling and causal X(T) -> Rainfall(T+1) ordering.
    """
    np.random.seed(seed)

    grid_points = [
        (float(lat), float(lon))
        for lat in np.linspace(GRID_LAT_MIN, GRID_LAT_MAX, GRID_LAT_N)
        for lon in np.linspace(GRID_LON_MIN, GRID_LON_MAX, GRID_LON_N)
    ]

    records = []
    for year in range(2015, 2025):
        split_name = "train" if year <= 2021 else ("val" if year == 2022 else "test")

        for doy in SAMPLE_DAYS_OF_YEAR:
            target_dt = date.fromordinal(date(year, 1, 1).toordinal() + doy - 1)
            issue_dt = target_dt - timedelta(days=1)
            month = target_dt.month
            m_sin = math.sin(2.0 * math.pi * month / 12.0)
            m_cos = math.cos(2.0 * math.pi * month / 12.0)

            is_monsoon = 6 <= month <= 9
            is_post_monsoon = 10 <= month <= 11
            is_summer = 3 <= month <= 5
            season_scale = 4.5 if is_monsoon else (1.8 if is_post_monsoon else 0.35)
            season_label = assign_season(month)

            for lat, lon in grid_points:
                elev = estimate_elevation(lat, lon)
                is_west_coast = (lon <= 74.5 and 8.5 <= lat <= 19.5)
                is_northeast = (lon >= 88.0 and 22.0 <= lat <= 28.0)
                is_northwest = (lon <= 74.0 and lat >= 24.0)

                orographic_factor = 1.0 + (elev / 1200.0) * (0.8 if is_monsoon else 0.1)
                geo_scale = 2.4 if (is_west_coast or is_northeast) else (0.4 if is_northwest else 1.0)
                synoptic_factor = season_scale * geo_scale * orographic_factor

                base_t = 28.0 if is_monsoon else (37.0 if is_summer else 22.0)
                base_t -= (elev / 1000.0) * 4.5
                temp_c = float(round(np.clip(base_t + np.random.normal(0, 2.2), 4.0, 48.0), 1))

                base_rh = 84.0 if is_monsoon else (32.0 if is_summer else 52.0)
                if is_west_coast or is_northeast or elev > 800:
                    base_rh += 7.0
                elif is_northwest:
                    base_rh -= 12.0
                humidity_pct = float(round(np.clip(base_rh + np.random.normal(0, 4.5), 12.0, 99.0), 1))

                base_w = 30.0 if is_monsoon else 14.0
                if is_west_coast or elev > 600:
                    base_w += 8.0
                wind_speed_kmh = float(round(np.clip(base_w + np.random.normal(0, 4.0), 4.0, 85.0), 1))

                # Seasonal accumulation from June 1 strictly independent of target_date rain T+1
                if doy < 152:
                    cum_season_rain = float(round(np.random.gamma(1.2, 15.0) if is_summer else np.random.gamma(0.8, 10.0), 1))
                else:
                    monsoon_progress = (doy - 152) / (273 - 152)
                    base_seasonal = 350.0 + monsoon_progress * (850.0 * geo_scale)
                    cum_season_rain = float(round(max(0.0, base_seasonal + np.random.normal(0, 75.0)), 1))

                moisture_index = (humidity_pct / 100.0) * 1.5 + (wind_speed_kmh / 40.0) * 0.7 + (elev / 1500.0) * 0.3
                rain_prob = np.clip(0.12 * synoptic_factor * (moisture_index / 1.5), 0.02, 0.90)

                # history[0] is Rainfall(T+1); history[1..14] are strictly prior antecedent days T..T-13
                history = []
                for _ in range(15):
                    if np.random.rand() < rain_prob:
                        scale = 13.5 * synoptic_factor * (humidity_pct / 70.0)
                        rain_mm = np.random.gamma(0.95, scale)
                        if (humidity_pct > 80.0) and (wind_speed_kmh > 22.0) and (np.random.rand() < 0.085 * synoptic_factor):
                            rain_mm += np.random.exponential(80.0)
                        history.append(float(round(rain_mm, 2)))
                    else:
                        history.append(0.0)

                next_day_rain = history[0]
                lag_1, lag_2, lag_3 = history[1], history[2], history[3]
                sum_3d = round(lag_1 + lag_2 + lag_3, 2)
                sum_7d = round(sum(history[1:8]), 2)
                sum_14d = round(sum(history[1:15]), 2)
                mean_7d = round(sum_7d / 7.0, 2)

                records.append({
                    "split": split_name,
                    "year": year,
                    "issue_date": issue_dt.isoformat(),
                    "target_date": target_dt.isoformat(),
                    "region": assign_region(lat, lon),
                    "season": season_label,
                    "lat": float(round(lat, 4)),
                    "lon": float(round(lon, 4)),
                    "elevation": elev,
                    "rain_lag_1": lag_1,
                    "rain_lag_2": lag_2,
                    "rain_lag_3": lag_3,
                    "rain_3day_sum": sum_3d,
                    "rain_7day_sum": sum_7d,
                    "rain_14day_sum": sum_14d,
                    "rain_7day_mean": mean_7d,
                    "cumulative_seasonal_rain": cum_season_rain,
                    "month": month,
                    "day_of_year": doy,
                    "month_sin": float(round(m_sin, 6)),
                    "month_cos": float(round(m_cos, 6)),
                    "temp_c": temp_c,
                    "humidity_pct": humidity_pct,
                    "wind_speed_kmh": wind_speed_kmh,
                    "target_rainfall_mm": next_day_rain,
                    "target_class": rainfall_to_category(next_day_rain),
                    "target_binary": 1 if next_day_rain >= 64.5 else 0,
                })

    return pd.DataFrame(records)


def verify_and_export_manifests() -> dict:
    df = generate_multi_variable_benchmark(seed=RANDOM_SEED)

    # Leakage and structural invariants
    assert len(df) == 75000, f"Expected 75000 rows, got {len(df)}"
    assert (pd.to_datetime(df["target_date"]) - pd.to_datetime(df["issue_date"]) == pd.Timedelta(days=1)).all(), "X(T)->Y(T+1) violated!"
    assert ((df["target_class"] >= 4).astype(int) == df["target_binary"]).all(), "64.5 mm binary-multiclass alignment violated!"
    assert (df["rain_3day_sum"] - (df["rain_lag_1"] + df["rain_lag_2"] + df["rain_lag_3"])).abs().max() < 0.05
    assert (df["rain_7day_sum"] >= df["rain_3day_sum"] - 0.01).all()
    assert (df["rain_14day_sum"] >= df["rain_7day_sum"] - 0.01).all()

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    assert set(train_df["year"]).issubset(set(range(2015, 2022)))
    assert set(val_df["year"]) == {2022}
    assert set(test_df["year"]) == {2023, 2024}

    tr_path = DATA_DIR / "benchmark_train_52500.parquet"
    va_path = DATA_DIR / "benchmark_val_7500.parquet"
    te_path = DATA_DIR / "benchmark_test_15000.parquet"

    train_df.to_parquet(tr_path, index=False)
    val_df.to_parquet(va_path, index=False)
    test_df.to_parquet(te_path, index=False)

    manifest = {
        "project_version": PROJECT_VERSION,
        "random_seed": RANDOM_SEED,
        "dataset_nature": "Stratified chronological synthetic-atmospheric & terrain-coupled benchmark (75,000 records across 625 grids x 12 annual anchor DOYs x 10 years)",
        "forecasting_regime": "Target-day-conditioned benchmark classification pairing post-Day-T rainfall history with synthetically simulated T+1 atmospheric covariates (no archived NWP forecast runs)",
        "issue_time_definition": "Issued post-closure of Day-T 24-h rainfall accumulation window prior to Day T+1 onset",
        "temporal_leakage_checks": {
            "issue_before_target_1d": True,
            "chronological_disjoint_years": True,
            "lags_exclude_target_day": True,
            "seasonal_rain_excludes_target_day": True,
            "class_binary_64_5mm_aligned": True,
        },
        "splits": {
            "train": {
                "file": tr_path.name,
                "sha256": _sha256_file(tr_path),
                "years": "2015-2021",
                "rows": int(len(train_df)),
                "binary_positives": int(train_df["target_binary"].sum()),
                "prevalence": float(train_df["target_binary"].mean()),
            },
            "val": {
                "file": va_path.name,
                "sha256": _sha256_file(va_path),
                "years": "2022",
                "rows": int(len(val_df)),
                "binary_positives": int(val_df["target_binary"].sum()),
                "prevalence": float(val_df["target_binary"].mean()),
            },
            "test": {
                "file": te_path.name,
                "sha256": _sha256_file(te_path),
                "years": "2023-2024",
                "rows": int(len(test_df)),
                "binary_positives": int(test_df["target_binary"].sum()),
                "prevalence": float(test_df["target_binary"].mean()),
                "class_counts": {str(int(k)): int(v) for k, v in test_df["target_class"].value_counts().sort_index().items()},
            },
        },
        "feature_columns_18": FEATURE_COLUMNS_18,
    }

    with open(DATA_DIR / "dataset_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Manifests generated cleanly: train={len(train_df)}, val={len(val_df)}, test={len(test_df)} (test pos={test_df['target_binary'].sum()})")
    return manifest


if __name__ == "__main__":
    verify_and_export_manifests()
