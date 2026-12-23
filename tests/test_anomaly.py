"""Tests for PyOD anomaly detection and SHAP explanation engine."""

import pytest

from src.anomaly import SUPPORTED_DETECTORS, detect_anomalies
from src.sample_data import generate_hr_payroll_dataset


@pytest.mark.parametrize("detector", SUPPORTED_DETECTORS)
def test_all_pyod_detectors_flag_injected_outliers(detector):
    df, gt = generate_hr_payroll_dataset(n_rows=200, anomaly_rate=0.05, seed=42)
    res = detect_anomalies(df, detector=detector, contamination=0.05, random_state=42)
    assert res.records_df.height == 200
    assert res.n_anomalies >= 1
    assert res.shap_values.shape == (200, len(res.feature_columns))

    # Overlap with true injected anomalies should be strongly above random
    true_set = set(gt["anomaly_indices"])
    pred_set = set(res.anomaly_indices)
    overlap = len(true_set & pred_set)
    assert overlap >= 3


def test_shap_plain_english_explanation():
    df, _ = generate_hr_payroll_dataset(n_rows=200, anomaly_rate=0.05, seed=42)
    res = detect_anomalies(df, detector="IForest", contamination=0.05)
    assert "SHAP" in res.explanation_method
    top_idx = res.anomaly_indices[0]
    detail = res.get_row_explanation(top_idx)
    assert detail["is_anomaly"] is True
    assert "Flagged" in detail["summary"]
    assert len(detail["contributions"]) == len(res.feature_columns)


def test_invalid_detector_and_contamination():
    df, _ = generate_hr_payroll_dataset(n_rows=30)
    with pytest.raises(ValueError, match="Unsupported detector"):
        detect_anomalies(df, detector="MagicNet")
    with pytest.raises(ValueError, match="contamination"):
        detect_anomalies(df, detector="IForest", contamination=0.9)
