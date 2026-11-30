"""
Single-Source Model & Experiment Registry Loader (v2.0.0-sync).
Loads serialized estimators, manifests, and machine-readable evaluation results cleanly
from rainfall-risk-dashboard-revised/model/ and data/.
"""

import json
import shutil
import threading
import urllib.request
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from config.project_config import DEFAULT_BINARY_THRESHOLD, FEATURE_COLUMNS_18

CURRENT_FILE = Path(__file__).resolve()
BASE_DIR = CURRENT_FILE.parent.parent
MODEL_DIR = BASE_DIR / "model"
DATA_DIR = BASE_DIR / "data"

REQUIRED_FILES = {
    "binary_model": "xgboost_final.pkl",
    "threshold": "best_threshold.pkl",
    "features": "feature_columns.pkl",
    "metrics": "final_metrics.json",
    "regional": "regional_test_results.csv",
    "seasonal": "seasonal_test_results.csv",
    "multiclass_model": "xgboost_multiclass.pkl",
    "multiclass_features": "multiclass_feature_columns.pkl",
    "multiclass_metrics": "multiclass_metrics.json",
    "multiclass_calibrated_metrics": "multiclass_calibrated_metrics.json",
    "multiclass_mapping": "multiclass_class_mapping.json",
    "multiclass_tuning": "multiclass_tuning_experiments.json",
    "uncertainty_quantifier": "uncertainty_quantifier.pkl",
    "bootstrap_validation": "bootstrap_uq_validation.json",
    "jackknife_estimators": "jackknife_estimators.pkl",
    "feature_ablation": "feature_ablation_metrics.json",
    "shap_importance": "shap_and_importance.json",
    "experiment_registry": "experiment_registry.json",
    "archive_natural": "archive_natural_13feat.json",
}


UQ_RELEASE_BASE = "https://github.com/Tharunsaisiddha/INT395/releases/download/v2.0.0-sync"
UQ_RELEASE_PARTS = 5
_UQ_LOCK = threading.Lock()
_UQ_FETCH_FAILED = False


def _ensure_uncertainty_quantifier() -> bool:
    """Ensure uncertainty_quantifier.pkl is present locally, fetching split release parts if missing."""
    global _UQ_FETCH_FAILED
    fp = MODEL_DIR / REQUIRED_FILES["uncertainty_quantifier"]
    if fp.is_file() and fp.stat().st_size > 0:
        return True
    if _UQ_FETCH_FAILED:
        return False
    with _UQ_LOCK:
        if fp.is_file() and fp.stat().st_size > 0:
            return True
        if _UQ_FETCH_FAILED:
            return False
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        tmp_fp = fp.with_suffix(".pkl.tmp")
        try:
            with open(tmp_fp, "wb") as out_f:
                for idx in range(UQ_RELEASE_PARTS):
                    url = f"{UQ_RELEASE_BASE}/uncertainty_quantifier.pkl.part{idx}"
                    req = urllib.request.Request(url, headers={"User-Agent": "rainfall-risk-dashboard/2.0"})
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        shutil.copyfileobj(resp, out_f, length=1024 * 1024)
            tmp_fp.replace(fp)
            return True
        except Exception:
            _UQ_FETCH_FAILED = True
            if tmp_fp.exists():
                tmp_fp.unlink(missing_ok=True)
            return False


def check_artifact_status() -> dict:
    _ensure_uncertainty_quantifier()
    status = {}
    for key, filename in REQUIRED_FILES.items():
        fp = MODEL_DIR / filename
        exists = fp.is_file()
        status[key] = {
            "filename": filename,
            "path": str(fp),
            "exists": exists,
            "size_bytes": fp.stat().st_size if exists else 0,
        }
    return status


def _load_json_safe(path: Path):
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading production binary XGBoost model...")
def load_model():
    fp = MODEL_DIR / REQUIRED_FILES["binary_model"]
    return joblib.load(fp) if fp.exists() else None


@st.cache_resource(show_spinner="Loading calibrated decision threshold...")
def load_threshold() -> float:
    fp = MODEL_DIR / REQUIRED_FILES["threshold"]
    if not fp.exists():
        return float(DEFAULT_BINARY_THRESHOLD)
    try:
        val = joblib.load(fp)
        return float(val.item() if hasattr(val, "item") else val)
    except Exception:
        return float(DEFAULT_BINARY_THRESHOLD)


@st.cache_resource(show_spinner="Loading synchronized 18-feature schema...")
def load_feature_columns() -> list[str]:
    fp = MODEL_DIR / REQUIRED_FILES["features"]
    return list(joblib.load(fp)) if fp.exists() else list(FEATURE_COLUMNS_18)


@st.cache_data(show_spinner="Loading verified binary & benchmark metrics...")
def load_metrics():
    return _load_json_safe(MODEL_DIR / REQUIRED_FILES["metrics"])


@st.cache_data(show_spinner="Loading regional evaluation table...")
def load_regional_results():
    fp = MODEL_DIR / REQUIRED_FILES["regional"]
    return pd.read_csv(fp) if fp.exists() else pd.DataFrame()


@st.cache_data(show_spinner="Loading seasonal evaluation table...")
def load_seasonal_results():
    fp = MODEL_DIR / REQUIRED_FILES["seasonal"]
    return pd.read_csv(fp, na_values=["N/A"]) if fp.exists() else pd.DataFrame()


@st.cache_data(show_spinner="Loading archived 13-feature natural IMD CSVs...")
def load_archive_csvs():
    reg_p = MODEL_DIR / "archive_13feat" / "regional_test_results.csv"
    sea_p = MODEL_DIR / "archive_13feat" / "seasonal_test_results.csv"
    return (
        pd.read_csv(reg_p) if reg_p.exists() else pd.DataFrame(),
        pd.read_csv(sea_p) if sea_p.exists() else pd.DataFrame(),
    )


@st.cache_data(show_spinner="Loading exact feature gain & TreeSHAP attributions...")
def load_shap_and_importance():
    return _load_json_safe(MODEL_DIR / REQUIRED_FILES["shap_importance"])


@st.cache_data(show_spinner="Extracting XGBoost split gain importances...")
def get_model_feature_importance():
    shap_data = load_shap_and_importance()
    if shap_data and "features_by_gain" in shap_data:
        df = pd.DataFrame(shap_data["features_by_gain"])
        df = df.rename(columns={"feature": "Feature", "xgb_gain_importance": "Importance"})
        return df[["Feature", "Importance"]].sort_values("Importance", ascending=True)
    model = load_model()
    feats = load_feature_columns()
    if model is None or not hasattr(model, "feature_importances_"):
        return None
    return pd.DataFrame({"Feature": feats, "Importance": model.feature_importances_}).sort_values("Importance", ascending=True)


@st.cache_resource(show_spinner="Loading 7-class multiclass XGBoost model...")
def load_multiclass_model():
    fp = MODEL_DIR / REQUIRED_FILES["multiclass_model"]
    return joblib.load(fp) if fp.exists() else None


@st.cache_data(show_spinner="Loading raw softmax multiclass metrics...")
def load_multiclass_metrics():
    return _load_json_safe(MODEL_DIR / REQUIRED_FILES["multiclass_metrics"])


@st.cache_data(show_spinner="Loading validation-calibrated multiclass metrics...")
def load_multiclass_calibrated_metrics():
    return _load_json_safe(MODEL_DIR / REQUIRED_FILES["multiclass_calibrated_metrics"])


@st.cache_data(show_spinner="Loading IMD class definitions...")
def load_multiclass_class_mapping():
    return _load_json_safe(MODEL_DIR / REQUIRED_FILES["multiclass_mapping"])


@st.cache_resource(show_spinner="Loading multiclass feature schema...")
def load_multiclass_feature_columns() -> list[str]:
    fp = MODEL_DIR / REQUIRED_FILES["multiclass_features"]
    return list(joblib.load(fp)) if fp.exists() else load_feature_columns()


@st.cache_resource(show_spinner="Loading B=500 bootstrap uncertainty ensemble...")
def load_uncertainty_quantifier():
    _ensure_uncertainty_quantifier()
    fp = MODEL_DIR / REQUIRED_FILES["uncertainty_quantifier"]
    return joblib.load(fp) if fp.exists() else None


@st.cache_resource(show_spinner="Loading G=20 training-fold jackknife estimators...")
def load_jackknife_estimators():
    fp = MODEL_DIR / REQUIRED_FILES["jackknife_estimators"]
    return joblib.load(fp) if fp.exists() else None


@st.cache_data(show_spinner="Loading bootstrap UQ validation metrics...")
def load_bootstrap_validation():
    return _load_json_safe(MODEL_DIR / REQUIRED_FILES["bootstrap_validation"])


@st.cache_data(show_spinner="Loading common-manifest ablation results...")
def load_feature_ablation():
    return _load_json_safe(MODEL_DIR / REQUIRED_FILES["feature_ablation"])


@st.cache_data(show_spinner="Loading 18-feature multiclass tuning experiments...")
def load_multiclass_tuning():
    return _load_json_safe(MODEL_DIR / REQUIRED_FILES["multiclass_tuning"])


@st.cache_data(show_spinner="Loading dataset manifest & registry...")
def load_manifests():
    return (
        _load_json_safe(DATA_DIR / "dataset_manifest.json"),
        _load_json_safe(MODEL_DIR / REQUIRED_FILES["experiment_registry"]),
        _load_json_safe(MODEL_DIR / REQUIRED_FILES["archive_natural"]),
    )
