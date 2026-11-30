"""
Synchronized 18-feature engineering, temporal leakage verification,
and meteorological consistency validation across training and inference.
"""

import math
from datetime import date, timedelta
import numpy as np
import pandas as pd

from config.project_config import (
    FEATURE_COLUMNS_18,
    FEATURE_COLUMNS_16,
    FEATURE_COLUMNS_13,
    assign_region,
    assign_season,
)

EXPECTED_FEATURE_COLUMNS = list(FEATURE_COLUMNS_18)


def estimate_elevation(lat: float, lon: float) -> float:
    """Topographical elevation estimator across the Indian subcontinent (meters)."""
    lat = float(lat)
    lon = float(lon)
    if lat >= 30.0:
        base = 800.0 + (lat - 30.0) * 450.0 + (lon - 74.0) * 35.0
        return float(round(np.clip(base, 500.0, 3600.0), 1))
    if lat >= 24.5 and lon >= 90.0:
        base = 600.0 + (lon - 90.0) * 120.0 + (lat - 24.5) * 80.0
        return float(round(np.clip(base, 100.0, 2200.0), 1))
    if 8.5 <= lat <= 21.0 and 73.2 <= lon <= 75.5:
        base = 650.0 + abs(18.0 - lat) * 35.0
        return float(round(np.clip(base, 350.0, 1950.0), 1))
    if 12.0 <= lat <= 25.0 and 75.5 < lon <= 82.5:
        base = 320.0 + (22.0 - lat) * 15.0 + (78.0 - lon) * 10.0
        return float(round(np.clip(base, 200.0, 850.0), 1))
    if 16.0 <= lat <= 21.5 and 82.0 <= lon <= 85.5:
        return float(round(np.clip(480.0, 150.0, 950.0), 1))
    if 24.0 <= lat <= 29.5 and 75.0 <= lon <= 89.0:
        elev = 220.0 - (lon - 75.0) * 13.0 - (lat - 24.0) * 5.0
        return float(round(np.clip(elev, 25.0, 260.0), 1))
    return float(round(np.clip(25.0 + (lat - 10.0) * 2.0, 5.0, 120.0), 1))


def estimate_cumulative_seasonal_rain(doy: int, sum_14d: float, lat: float, lon: float) -> float:
    """
    Hydrological seasonal rainfall accumulation prior to target date T+1 (from June 1 / DOY 152).
    Clamps monsoon progression cleanly at September 30 (DOY 273) so post-monsoon dates do not
    extrapolate unboundedly.
    """
    doy = int(doy)
    sum_14d = float(sum_14d)
    if doy < 152:
        return float(round(max(0.0, sum_14d * 0.75), 1))

    is_west_coast = (lon <= 74.5 and 8.5 <= lat <= 19.5)
    is_northeast = (lon >= 88.0 and 22.0 <= lat <= 28.0)
    geo_scale = 2.2 if (is_west_coast or is_northeast) else 1.0

    effective_doy = min(doy, 273)
    monsoon_progress = (effective_doy - 152) / (273 - 152)
    base = 250.0 + monsoon_progress * (700.0 * geo_scale) + sum_14d * 1.5
    return float(round(max(sum_14d, base), 1))


def calculate_seasonal_features(target_date: date) -> dict:
    """
    Computes exact calendar and Fourier cycle predictors for target prediction date (T+1),
    known deterministically at forecast issue date T = target_date - 1 day.
    """
    issue_date = target_date - timedelta(days=1)
    month = int(target_date.month)
    day_of_year = int(target_date.timetuple().tm_yday)
    month_sin = float(round(math.sin(2.0 * math.pi * month / 12.0), 6))
    month_cos = float(round(math.cos(2.0 * math.pi * month / 12.0), 6))
    return {
        "month": month,
        "day_of_year": day_of_year,
        "month_sin": month_sin,
        "month_cos": month_cos,
        "issue_date": issue_date.isoformat(),
        "target_date": target_date.isoformat(),
    }


def validate_meteorological_inputs(inputs: dict) -> tuple[bool, list[str]]:
    """
    Validates meteorological inputs against geographic bounds, non-negativity,
    mathematical consistency across rainfall rolling windows, physical plausibility,
    and causal X(T) -> Rainfall(T+1) constraints.
    """
    errors = []

    lat = inputs.get("lat")
    lon = inputs.get("lon")
    if lat is None or not np.isfinite(float(lat)):
        errors.append("Latitude value is required and must be finite.")
    elif not (6.0 <= float(lat) <= 38.0):
        errors.append(f"Latitude ({float(lat):.4f}°N) is outside India bounds (6.0°N to 38.0°N).")

    if lon is None or not np.isfinite(float(lon)):
        errors.append("Longitude value is required and must be finite.")
    elif not (68.0 <= float(lon) <= 98.0):
        errors.append(f"Longitude ({float(lon):.4f}°E) is outside India bounds (68.0°E to 98.0°E).")

    rainfall_keys = [
        ("rain_lag_1", "Rainfall on issue day T (rain_lag_1)"),
        ("rain_lag_2", "Rainfall 2 days before target (rain_lag_2)"),
        ("rain_lag_3", "Rainfall 3 days before target (rain_lag_3)"),
        ("rain_3day_sum", "3-day cumulative rainfall"),
        ("rain_7day_sum", "7-day cumulative rainfall"),
        ("rain_14day_sum", "14-day cumulative rainfall"),
        ("rain_7day_mean", "7-day average rainfall"),
    ]
    for key, label in rainfall_keys:
        val = inputs.get(key)
        if val is None or not np.isfinite(float(val)):
            errors.append(f"Missing or invalid parameter: {label} ({key}).")
        elif float(val) < 0.0:
            errors.append(f"{label} ({key}) cannot be negative (provided: {float(val):.2f} mm).")
        elif float(val) > 15000.0:
            errors.append(f"{label} ({key}) exceeds physical meteorological plausibility ({float(val):.1f} mm).")

    if errors:
        return False, errors

    lag1 = float(inputs["rain_lag_1"])
    lag2 = float(inputs["rain_lag_2"])
    lag3 = float(inputs["rain_lag_3"])
    sum_3d = float(inputs["rain_3day_sum"])
    sum_7d = float(inputs["rain_7day_sum"])
    sum_14d = float(inputs["rain_14day_sum"])
    mean_7d = float(inputs["rain_7day_mean"])

    # Physical plausibility caps on daily 24h precipitation (world record Indian 24h < 1500 mm)
    for nm, v in [("rain_lag_1", lag1), ("rain_lag_2", lag2), ("rain_lag_3", lag3)]:
        if v > 1500.0:
            errors.append(f"Daily rainfall {nm} ({v:.1f} mm) exceeds plausible 24h physical ceiling (1,500.0 mm).")

    expected_3d = lag1 + lag2 + lag3
    if abs(sum_3d - expected_3d) > 0.05:
        errors.append(
            f"Mathematical inconsistency: 3-day cumulative rainfall ({sum_3d:.2f} mm) != "
            f"Lag1 + Lag2 + Lag3 ({expected_3d:.2f} mm)."
        )

    if sum_7d < sum_3d - 0.01:
        errors.append(
            f"Physical inconsistency: 7-day cumulative rainfall ({sum_7d:.2f} mm) < 3-day sum ({sum_3d:.2f} mm)."
        )

    if sum_14d < sum_7d - 0.01:
        errors.append(
            f"Physical inconsistency: 14-day cumulative rainfall ({sum_14d:.2f} mm) < 7-day sum ({sum_7d:.2f} mm)."
        )

    expected_mean = sum_7d / 7.0
    if abs(mean_7d - expected_mean) > 0.05:
        errors.append(
            f"Mathematical inconsistency: 7-day mean ({mean_7d:.2f} mm) != sum_7d / 7 ({expected_mean:.2f} mm)."
        )

    if "elevation" in inputs and inputs["elevation"] is not None:
        elev = float(inputs["elevation"])
        if not np.isfinite(elev) or not (0.0 <= elev <= 8848.0):
            errors.append(f"Topographical elevation ({elev:.1f} m) must be between 0.0 m and 8,848.0 m.")

    if "cumulative_seasonal_rain" in inputs and inputs["cumulative_seasonal_rain"] is not None:
        csr = float(inputs["cumulative_seasonal_rain"])
        if not np.isfinite(csr) or csr < 0.0:
            errors.append(f"Cumulative seasonal rainfall ({csr:.2f} mm) cannot be negative.")

    if "temp_c" in inputs and inputs["temp_c"] is not None:
        temp = float(inputs["temp_c"])
        if not np.isfinite(temp) or not (-10.0 <= temp <= 55.0):
            errors.append(f"Temperature ({temp:.1f}°C) is outside atmospheric bounds (-10.0°C to 55.0°C).")

    if "humidity_pct" in inputs and inputs["humidity_pct"] is not None:
        humidity = float(inputs["humidity_pct"])
        if not np.isfinite(humidity) or not (0.0 <= humidity <= 100.0):
            errors.append(f"Relative humidity ({humidity:.1f}%) must be between 0.0% and 100.0%.")

    if "wind_speed_kmh" in inputs and inputs["wind_speed_kmh"] is not None:
        wind = float(inputs["wind_speed_kmh"])
        if not np.isfinite(wind) or not (0.0 <= wind <= 250.0):
            errors.append(f"Surface wind speed ({wind:.1f} km/h) must be between 0.0 and 250.0 km/h.")

    # Causal X(T) -> Y(T+1) check: if optional target leakage check keys or future-obs provenance passed, reject target leakage
    for forbidden in ("target_rainfall_mm", "target_binary", "target_class", "rain_day_0"):
        if forbidden in inputs:
            errors.append(f"Causal leakage violation: future target field '{forbidden}' must not be inside inference inputs.")

    if inputs.get("forecast_regime") == "operational" and inputs.get("atmospheric_source") == "future_observation_at_T+1":
        errors.append(
            "Issue-time availability violation: operational next-day forecasting at T requires calibrated NWP forecast covariates "
            "valid for T+1, never unforecasted Day T+1 surface observations."
        )

    return (len(errors) == 0), errors


def construct_feature_dataframe(inputs: dict, feature_columns: list[str], strict: bool = False) -> pd.DataFrame:
    """
    Constructs a single-row pandas DataFrame strictly conforming to the requested feature schema order.
    If strict=True, raises ValueError if any expected feature column is missing or None.
    """
    in_lat = float(inputs.get("lat", 20.0))
    in_lon = float(inputs.get("lon", 78.0))
    in_doy = int(inputs.get("day_of_year", 196))
    in_sum14 = float(inputs.get("rain_14day_sum", 0.0))

    defaults = {
        "lat": in_lat,
        "lon": in_lon,
        "elevation": estimate_elevation(in_lat, in_lon),
        "rain_lag_1": 0.0,
        "rain_lag_2": 0.0,
        "rain_lag_3": 0.0,
        "rain_3day_sum": 0.0,
        "rain_7day_sum": 0.0,
        "rain_14day_sum": in_sum14,
        "rain_7day_mean": 0.0,
        "cumulative_seasonal_rain": estimate_cumulative_seasonal_rain(in_doy, in_sum14, in_lat, in_lon),
        "month": int(inputs.get("month", 7)),
        "day_of_year": in_doy,
        "month_sin": float(inputs.get("month_sin", 0.0)),
        "month_cos": float(inputs.get("month_cos", -1.0)),
        "temp_c": 28.5,
        "humidity_pct": 82.0,
        "wind_speed_kmh": 24.0,
    }

    row = {}
    for col in feature_columns:
        if col in inputs and inputs[col] is not None:
            row[col] = [float(inputs[col])]
        elif strict:
            raise ValueError(f"Strict schema validation failed: missing feature '{col}'.")
        elif col in defaults:
            row[col] = [float(defaults[col])]
        else:
            row[col] = [0.0]

    df = pd.DataFrame(row)
    return df[list(feature_columns)]
