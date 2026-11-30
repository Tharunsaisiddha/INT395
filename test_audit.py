"""
Extended Automated Audit & Consistency Verification Suite (Phase 6).
Validates configuration, temporal leakage, frozen dataset SHA-256 manifests,
binary/multiclass schemas & inference, B=100 bootstrap uncertainty bounds,
regional/seasonal mutual exclusivity & totals, dashboard imports, and
Single-Source-of-Truth parity across models, UI, and paper JSONs.
"""

import ast
import hashlib
import json
import sys
import zipfile
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config.project_config import (
    BOOTSTRAP_N_ESTIMATORS,
    CI_ALERT_LOWER_GATE,
    FEATURE_COLUMNS_13,
    FEATURE_COLUMNS_18,
    assign_region,
    assign_season,
)
from utils.feature_engineering import (
    EXPECTED_FEATURE_COLUMNS,
    calculate_seasonal_features,
    construct_feature_dataframe,
    estimate_cumulative_seasonal_rain,
    estimate_elevation,
    validate_meteorological_inputs,
)
from utils.metrics_engine import compute_single_point_ci
from utils.model_loader import (
    check_artifact_status,
    load_bootstrap_validation,
    load_feature_ablation,
    load_feature_columns,
    load_jackknife_estimators,
    load_manifests,
    load_metrics,
    load_model,
    load_multiclass_calibrated_metrics,
    load_multiclass_class_mapping,
    load_multiclass_feature_columns,
    load_multiclass_metrics,
    load_multiclass_model,
    load_regional_results,
    load_seasonal_results,
    load_shap_and_importance,
    load_threshold,
    load_uncertainty_quantifier,
)


def run_all_tests():
    print("=== STARTING EXTENDED PROJECT AUDIT SUITE (v2.0.0-sync) ===")

    # 1. Dashboard module imports & AST undefined symbol scan
    import app  # noqa: F401
    import pages.overview  # noqa: F401
    import pages.prediction as pred_mod
    import pages.india_map  # noqa: F401
    import pages.analytics  # noqa: F401
    import pages.regional  # noqa: F401
    import pages.seasonal  # noqa: F401
    import pages.model_info  # noqa: F401
    from streamlit.testing.v1 import AppTest
    assert callable(getattr(pred_mod, "load_multiclass_calibrated_metrics", None))
    assert callable(getattr(pred_mod, "_resolve_feature_cols", None))
    ui_code = f"import sys\nsys.path.insert(0, {str(ROOT_DIR)!r})\nfrom pages.prediction import render_prediction\nrender_prediction()\n"
    at_pred = AppTest.from_string(ui_code, default_timeout=45)
    at_pred.run()
    assert not at_pred.exception, f"Prediction page init failed: {at_pred.exception}"
    at_pred.button[0].click().run()  # 7-class prediction
    assert not at_pred.exception and not at_pred.error, f"7-class UI prediction failed: {at_pred.exception} / {at_pred.error}"
    at_pred.radio[0].set_value(at_pred.radio[0].options[1]).run()
    at_pred.button[0].click().run()  # Binary prediction
    assert not at_pred.exception and not at_pred.error, f"Binary UI prediction failed: {at_pred.exception} / {at_pred.error}"
    assert len(at_pred.metric) == 4, f"Expected 4 UQ metrics after binary UI prediction, got {len(at_pred.metric)}"
    print("PASS [1/17]: All 7 dashboard pages, app.py, and live Binary/7-Class UI predictions verified cleanly.")

    # 2. Artifacts completeness check
    status = check_artifact_status()
    missing = [k for k, v in status.items() if not v["exists"]]
    assert not missing, f"Missing required artifacts: {missing}"
    assert (ROOT_DIR / "model" / "archive_13feat" / "xgboost_final.pkl").exists()
    print(f"PASS [2/17]: All {len(status)} Single-Source artifacts + archive_13feat baseline present.")

    # 3. Exact 18-feature ordering across config, loader, binary & multiclass models
    model_bin = load_model()
    model_multi = load_multiclass_model()
    fc_bin = load_feature_columns()
    fc_multi = load_multiclass_feature_columns()
    assert FEATURE_COLUMNS_18 == EXPECTED_FEATURE_COLUMNS == fc_bin == fc_multi
    assert list(model_bin.feature_names_in_) == FEATURE_COLUMNS_18
    assert list(model_multi.feature_names_in_) == FEATURE_COLUMNS_18
    print("PASS [3/17]: Exact 18-feature schema & column order verified across config, loaders, and models.")

    # 4. Dataset split integrity, SHA-256 verification, and 64.5 mm alignment
    ds_manifest, registry, arch_13 = load_manifests()
    assert ds_manifest is not None and registry is not None and arch_13 is not None
    for split_name, expected_n in [("train", 52500), ("val", 7500), ("test", 15000)]:
        sp = ds_manifest["splits"][split_name]
        fp = ROOT_DIR / "data" / sp["file"]
        assert fp.exists(), f"Missing frozen split: {fp}"
        digest = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert digest == sp["sha256"], f"SHA-256 mismatch on {split_name}"
        assert sp["rows"] == expected_n
    test_df = pd.read_parquet(ROOT_DIR / "data" / "benchmark_test_15000.parquet")
    val_df = pd.read_parquet(ROOT_DIR / "data" / "benchmark_val_7500.parquet")
    assert set(val_df["year"]) == {2022}
    assert set(test_df["year"]) == {2023, 2024}
    assert ((test_df["target_class"] >= 4).astype(int) == test_df["target_binary"]).all()
    print("PASS [4/17]: Dataset SHA-256 manifests, chronological years, and 64.5 mm class-binary alignment verified.")

    # 5. Temporal leakage & causal X(T) -> Rainfall(T+1) checks
    assert (pd.to_datetime(test_df["target_date"]) - pd.to_datetime(test_df["issue_date"]) == pd.Timedelta(days=1)).all()
    assert (test_df["rain_3day_sum"] - (test_df["rain_lag_1"] + test_df["rain_lag_2"] + test_df["rain_lag_3"])).abs().max() < 0.05
    assert (test_df["rain_7day_sum"] >= test_df["rain_3day_sum"] - 0.01).all()
    assert (test_df["rain_14day_sum"] >= test_df["rain_7day_sum"] - 0.01).all()
    assert ds_manifest["dataset_manifest_test_sha256"] if "dataset_manifest_test_sha256" in ds_manifest else ds_manifest["splits"]["test"]["sha256"] == registry["dataset_manifest_test_sha256"]
    print("PASS [5/17]: Causal X(T) -> Rainfall(T+1) ordering and lag-window invariants verified (0 leakage).")

    # 6. Strict input validation against invalid, missing, impossible, and leaky vectors
    base_seas = calculate_seasonal_features(date(2024, 7, 15))
    valid_vec = {
        "lat": 19.0760, "lon": 72.8777,
        "elevation": estimate_elevation(19.0760, 72.8777),
        "rain_lag_1": 78.4, "rain_lag_2": 52.0, "rain_lag_3": 44.6,
        "rain_3day_sum": 175.0, "rain_7day_sum": 310.5, "rain_14day_sum": 520.0,
        "rain_7day_mean": 44.36,
        "cumulative_seasonal_rain": estimate_cumulative_seasonal_rain(base_seas["day_of_year"], 520.0, 19.0760, 72.8777),
        "temp_c": 28.5, "humidity_pct": 89.0, "wind_speed_kmh": 34.0,
        **base_seas,
    }
    bad_cases = [
        ("negative_rain", {**valid_vec, "rain_lag_1": -5.0}),
        ("missing_param", {k: v for k, v in valid_vec.items() if k != "rain_lag_2"}),
        ("nan_value", {**valid_vec, "humidity_pct": float("nan")}),
        ("bad_humidity", {**valid_vec, "humidity_pct": 125.0}),
        ("bad_temp", {**valid_vec, "temp_c": 68.0}),
        ("bad_wind", {**valid_vec, "wind_speed_kmh": 350.0}),
        ("bad_lat", {**valid_vec, "lat": 48.0}),
        ("bad_elev", {**valid_vec, "elevation": 9500.0}),
        ("bad_sum_3d", {**valid_vec, "rain_3day_sum": 100.0}),
        ("bad_7_lt_3", {**valid_vec, "rain_7day_sum": 50.0}),
        ("bad_14_lt_7", {**valid_vec, "rain_14day_sum": 100.0}),
        ("bad_mean", {**valid_vec, "rain_7day_mean": 10.0}),
        ("forbidden_leakage", {**valid_vec, "target_rainfall_mm": 120.0}),
        ("bad_op_future_obs", {**valid_vec, "forecast_regime": "operational", "atmospheric_source": "future_observation_at_T+1"}),
    ]
    for name, vec in bad_cases:
        ok, errs = validate_meteorological_inputs(vec)
        assert not ok and len(errs) >= 1, f"Validation failed to reject '{name}'!"
    print(f"PASS [6/17]: All {len(bad_cases)} invalid, missing, physical-bound, and leakage cases rejected cleanly.")

    # 7. Binary model inference & exact reproducibility vs final_metrics.json
    thresh = load_threshold()
    m_bin = load_metrics()
    te_probs_live = model_bin.predict_proba(test_df[FEATURE_COLUMNS_18])[:, 1]
    acc_live = float(np.mean((te_probs_live >= thresh).astype(int) == test_df["target_binary"].values))
    assert abs(acc_live - m_bin["test_accuracy"]) < 1e-6, f"Live acc {acc_live} != saved {m_bin['test_accuracy']}"
    print(f"PASS [7/17]: Binary model live evaluation matches saved manifest exactly (Acc={acc_live:.2%}, Thresh={thresh:.4f}).")

    # 8. Binary Mumbai Monsoon vs Dry Delhi predictions
    ok_h, _ = validate_meteorological_inputs(valid_vec)
    assert ok_h
    df_high = construct_feature_dataframe(valid_vec, FEATURE_COLUMNS_18, strict=True)
    p_high = float(model_bin.predict_proba(df_high)[0, 1])

    dry_seas = calculate_seasonal_features(date(2024, 4, 20))
    dry_vec = {
        "lat": 28.6139, "lon": 77.2090, "elevation": 216.0,
        "rain_lag_1": 0.0, "rain_lag_2": 0.0, "rain_lag_3": 0.0,
        "rain_3day_sum": 0.0, "rain_7day_sum": 2.5, "rain_14day_sum": 4.0,
        "rain_7day_mean": 0.36, "cumulative_seasonal_rain": 4.0,
        "temp_c": 41.5, "humidity_pct": 22.0, "wind_speed_kmh": 12.0,
        **dry_seas,
    }
    ok_d, _ = validate_meteorological_inputs(dry_vec)
    assert ok_d
    df_low = construct_feature_dataframe(dry_vec, FEATURE_COLUMNS_18, strict=True)
    p_low = float(model_bin.predict_proba(df_low)[0, 1])
    assert p_high >= thresh and p_low < thresh
    print(f"PASS [8/17]: Scenario inference verified (Mumbai={p_high:.4f} >= {thresh:.4f}; Delhi={p_low:.4f} < {thresh:.4f}).")

    # 9. Multiclass probabilities, probability sum == 1, Raw vs Calibrated separation
    m_raw = load_multiclass_metrics()
    m_cal = load_multiclass_calibrated_metrics()
    mapping = load_multiclass_class_mapping()
    assert len(mapping) == 7
    assert m_raw["calibrated_multipliers"] == [1.0] * 7
    assert m_cal["calibrated_multipliers"] == [0.85, 1.25, 1.20, 1.15, 1.25, 1.35, 1.40]

    mp_high = model_multi.predict_proba(df_high)[0]
    mp_low = model_multi.predict_proba(df_low)[0]
    assert abs(np.sum(mp_high) - 1.0) < 1e-4 and abs(np.sum(mp_low) - 1.0) < 1e-4
    cal_pred_high = int(np.argmax(mp_high * np.array(m_cal["calibrated_multipliers"])))
    assert 4 <= cal_pred_high <= 6 and int(np.argmax(mp_low)) == 0
    print(f"PASS [9/17]: 7-class inference verified (probs sum=1.0; Calib Mumbai=C{cal_pred_high}, Delhi=C0).")

    # 10. Confusion matrix trace & support consistency
    cm = np.array(m_cal["confusion_matrix"])
    assert cm.shape == (7, 7) and int(cm.sum()) == 15000
    cm_acc = float(np.trace(cm) / cm.sum())
    assert abs(cm_acc - m_cal["overall_test_metrics"]["accuracy"]) < 1e-6
    c4_6_sup = sum(m_cal["per_class_metrics"][str(c)]["support"] for c in (4, 5, 6))
    assert c4_6_sup == 3269 == int(test_df["target_binary"].sum())
    print(f"PASS [10/17]: Confusion matrix trace ({int(np.trace(cm))}/15000={cm_acc:.4f}) & C4-C6 support (3,269) verified.")

    # 11. B=500 Bootstrap + G=20 training-jackknife BCa validity & alert-tier separation
    boot = load_uncertainty_quantifier()
    jk_est = load_jackknife_estimators()
    uq_val = load_bootstrap_validation()
    assert len(boot) == BOOTSTRAP_N_ESTIMATORS == 500
    assert jk_est is not None and len(jk_est) == 20
    b_high = [float(bm.predict_proba(df_high)[0, 1]) for bm in boot]
    j_high = [float(jm.predict_proba(df_high)[0, 1]) for jm in jk_est]
    ci_h = compute_single_point_ci(p_high, b_high, jackknife_probs=j_high)
    assert ci_h["has_jackknife_bca"] is True
    assert 0.0 <= ci_h["normal_low"] <= ci_h["normal_high"] <= 1.0
    assert 0.0 <= ci_h["percentile_low"] <= ci_h["percentile_high"] <= 1.0
    assert 0.0 <= ci_h["bca_low"] <= ci_h["bca_high"] <= 1.0
    assert ci_h["percentile_low"] >= CI_ALERT_LOWER_GATE
    assert "observed_outcome_calibration_bins" in uq_val and "bca_diagnostics" in uq_val
    pg = uq_val["tier_validation_percentile_gate"]
    assert pg["confirmed_alert"]["precision"] > pg["precautionary_watch"]["precision"]
    print(f"PASS [11/17]: B={BOOTSTRAP_N_ESTIMATORS} Bootstrap + G=20 Jackknife BCa & two-tier precision separation ({pg['confirmed_alert']['precision']:.2%} vs {pg['precautionary_watch']['precision']:.2%}) verified.")

    # 12. Mutually exclusive regional & seasonal counts, N/A zero-positive handling & totals
    df_reg = load_regional_results()
    df_sea = load_seasonal_results()
    assert len(df_reg) == 5 and len(df_sea) == 4
    assert int(df_reg["Observations"].sum()) == int(df_sea["Observations"].sum()) == 15000
    assert int(df_reg["Positive Events"].sum()) == int(df_sea["Positive Events"].sum()) == c4_6_sup == 3269
    sea_idx = df_sea.set_index("Season")
    pre_row = sea_idx.loc["Pre-Monsoon / Summer (Mar–May)"]
    assert int(pre_row["Positive Events"]) == 0
    for col_na in ("PR-AUC", "Precision", "Recall", "F2"):
        assert pd.isna(pre_row[col_na]), f"Expected NaN (N/A) for zero-positive Pre-Monsoon {col_na}"
    win_row = sea_idx.loc["Winter (Dec–Feb)"]
    assert int(win_row["Positive Events"]) == 1 and pd.isna(win_row["Precision"])
    # Verify grid mapping matches assign_region 100%
    unique_regions = {assign_region(lat, lon) for lat, lon in test_df[["lat", "lon"]].drop_duplicates().values}
    assert unique_regions == set(df_reg["Region"])
    print("PASS [12/17]: Mutually exclusive regions & seasons verified (exact 15,000 obs / 3,269 events; Pre-Monsoon N/A clean).")

    # 13. TreeSHAP & Gain importances match 18 features
    shap_imp = load_shap_and_importance()
    assert shap_imp["evaluated_rows"] == 15000
    assert len(shap_imp["features_by_gain"]) == len(shap_imp["features_by_shap"]) == 18
    assert shap_imp["features_by_gain"][0]["feature"] == "humidity_pct"
    assert shap_imp["features_by_shap"][0]["feature"] == "rain_14day_sum"
    print("PASS [13/17]: Exact TreeSHAP (15k rows) & Split Gain attributions verified.")

    # 14. Feature ablation & benchmark separation
    abl = load_feature_ablation()
    assert abl["common_manifest_test_rows"] == 15000
    for k in ["archive_13feat_natural_distribution", "archive_13feat_on_common_native_thresh", "indomain_13feat_common", "indomain_16feat_common", "indomain_18feat_common", "lag1_persistence_common", "random_forest_18feat_default_050"]:
        assert k in abl["models"]
    assert "fixed_threshold_050" in abl and "matched_val_recall_95" in abl
    assert "external_literature_reference" in m_bin and "direct_common_manifest_benchmarks" in m_bin
    print("PASS [14/17]: Common-manifest, fixed-cutoff, matched-recall ablations & literature separation verified.")

    # 15. Registry checksum booleans
    assert all(registry["checksums_verified"].values())
    print("PASS [15/17]: Experiment registry internal checksums all True.")

    # 16. AST check for zero undefined names across all project .py files
    import builtins
    bi = set(dir(builtins))
    for pyf in list(ROOT_DIR.glob("*.py")) + list((ROOT_DIR / "pages").glob("*.py")) + list((ROOT_DIR / "utils").glob("*.py")) + list((ROOT_DIR / "config").glob("*.py")):
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        loaded = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        stored = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
        funcs = {fn.name for fn in ast.walk(tree) if isinstance(fn, (ast.FunctionDef, ast.ClassDef))}
        args = {a.arg for a in ast.walk(tree) if isinstance(a, ast.arg)}
        imps = {a.asname or a.name.split(".")[0] for im in ast.walk(tree) if isinstance(im, (ast.Import, ast.ImportFrom)) for a in im.names}
        # Also allow 'except ... as name'
        exc_names = {h.name for h in ast.walk(tree) if isinstance(h, ast.ExceptHandler) and h.name}
        undef = loaded - stored - funcs - args - imps - exc_names - bi - {"__file__", "__name__"}
        assert not undef, f"Undefined names in {pyf.name}: {undef}"
    print("PASS [16/17]: AST static verification clean (0 undefined identifiers across codebase).")

    # 17. Final Audit IEEE Paper DOCX consistency check
    docx_p = ROOT_DIR / "paper" / "Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_FinalAudit.docx"
    if docx_p.exists():
        verify_paper_docx_consistency(docx_p)
        print("PASS [17/17]: Final Audit IEEE DOCX metrics, B=500, provenance, Table V & checksums verified against JSON/CSV Single Source.")
    else:
        print("INFO [17/17]: Final Audit IEEE DOCX not built yet; build paper then re-run test_audit.py for full paper parity check.")

    print("\n============================================================")
    print("ALL EXECUTED PROJECT VERIFICATION CHECKS PASSED CLEANLY!")
    print("============================================================")


def verify_paper_docx_consistency(docx_path: Path):
    """Verifies XML integrity, forbidden phrasing absence, and exact numerical parity between DOCX and JSON/CSV outputs."""
    WNS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    ns = {"w": WNS}
    with zipfile.ZipFile(docx_path) as zf:
        for nm in zf.namelist():
            if nm.endswith(".xml") or nm.endswith(".rels"):
                ET.fromstring(zf.read(nm))
        doc_root = ET.fromstring(zf.read("word/document.xml"))

    m_bin = load_metrics()
    m_cal = load_multiclass_calibrated_metrics()
    uq_v = load_bootstrap_validation()

    all_ps = ["".join(t.text or "" for t in p.findall(".//w:t", ns)) for p in doc_root.findall(".//w:p", ns)]
    full_text = "\n".join(all_ps)

    for bad_phrase in ("13 precipitation lags", "confirming unbiased centering", "18.13 million daily observations", "retrospective NWP-conditioned classification", "08:30 IST", "23:59", "Validation F-Beta Calibration"):
        assert bad_phrase.lower() not in full_text.lower(), f"Forbidden/stale phrase found in paper: {bad_phrase}"

    expected_tokens = [
        f"{m_bin['test_accuracy']:.2%}",
        f"{m_bin['validation_metrics']['accuracy']:.2%}",
        f"{m_bin['pr_auc']:.4f}",
        f"{m_bin['roc_auc']:.4f}",
        f"{m_bin['recall']:.2%}",
        f"{m_bin['precision']:.2%}",
        f"{m_cal['overall_test_metrics']['accuracy']:.2%}",
        f"{m_cal['validation_metrics']['accuracy_calibrated']:.2%}",
        f"{m_cal['overall_test_metrics']['heavy_rain_combined_recall']:.2%}",
        f"{m_cal['overall_test_metrics']['trace']:,}",
        f"B = {uq_v['n_estimators']}",
        "13 precipitation and calendar predictors",
        "synthetic physically coupled",
        "class-score reweighting",
        "N/A",
        "S. Tharun Sai",
        "12410865",
        "Shubank Bhatnagar",
        "12403816",
    ]
    for tok in expected_tokens:
        assert tok in full_text, f"Paper missing exact verified token: {tok}"


if __name__ == "__main__":
    run_all_tests()
