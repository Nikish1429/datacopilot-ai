"""Explainable anomaly detection engine using PyOD and SHAP.

Integrates unsupervised outlier detectors from PyOD (IForest, ECOD, HBOS, LOF,
and an Ensemble average) with SHAP (SHapley Additive exPlanations) to produce
transparent, human-readable explanations for every flagged record.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from pyod.models.ecod import ECOD
from pyod.models.hbos import HBOS
from pyod.models.iforest import IForest
from pyod.models.lof import LOF
from sklearn.preprocessing import RobustScaler

from src.ingestion import infer_schema

SUPPORTED_DETECTORS: tuple[str, ...] = (
    "IForest",
    "ECOD",
    "HBOS",
    "LOF",
    "Ensemble",
)


@dataclass
class AnomalyResult:
    """Structured result returned by :func:`detect_anomalies`."""

    records_df: pl.DataFrame
    detector_name: str
    contamination: float
    feature_columns: list[str]
    anomaly_indices: list[int]
    scores: np.ndarray
    normalized_scores: np.ndarray
    labels: np.ndarray
    shap_values: np.ndarray
    explanation_method: str
    feature_medians: dict[str, float]
    feature_stds: dict[str, float]
    feature_iqrs: dict[str, float]
    elapsed_ms: float

    @property
    def n_anomalies(self) -> int:
        """Total number of records flagged as anomalous."""
        return len(self.anomaly_indices)

    @property
    def anomaly_rate_pct(self) -> float:
        """Percentage of dataset flagged as anomalous."""
        total = max(len(self.labels), 1)
        return round(100.0 * self.n_anomalies / total, 2)

    def get_row_explanation(self, row_idx: int) -> dict[str, Any]:
        """Return detailed SHAP attribution breakdown for a single row."""
        row_shap = self.shap_values[row_idx]
        contributions = []
        for col_i, col in enumerate(self.feature_columns):
            contributions.append(
                {
                    "feature": col,
                    "shap_value": round(float(row_shap[col_i]), 4),
                    "abs_shap": round(float(abs(row_shap[col_i])), 4),
                    "median": round(self.feature_medians[col], 2),
                }
            )
        contributions.sort(key=lambda item: item["abs_shap"], reverse=True)
        row_data = self.records_df.filter(pl.col("row_index") == row_idx)
        return {
            "row_index": int(row_idx),
            "is_anomaly": bool(self.labels[row_idx] == 1),
            "score": round(float(self.normalized_scores[row_idx]), 4),
            "raw_score": round(float(self.scores[row_idx]), 4),
            "explanation_method": self.explanation_method,
            "summary": (str(row_data["explanation"][0]) if row_data.height > 0 else ""),
            "contributions": contributions,
        }


def _select_numeric_features(
    df: pl.DataFrame,
    feature_columns: list[str] | None = None,
) -> list[str]:
    """Select usable non-constant numeric columns for anomaly detection."""
    inferred = infer_schema(df)["numerical"]
    if feature_columns is not None:
        candidates = [c for c in feature_columns if c in inferred]
    else:
        candidates = list(inferred)

    usable: list[str] = []
    for col in candidates:
        series = df[col].drop_nulls()
        if series.len() == 0:
            continue
        if series.n_unique() <= 1:
            continue
        usable.append(col)
    return usable


def _build_feature_matrix(
    df: pl.DataFrame,
    features: list[str],
) -> tuple[np.ndarray, dict[str, float], dict[str, float], dict[str, float]]:
    """Convert selected Polars columns to a median-imputed numpy matrix."""
    medians: dict[str, float] = {}
    stds: dict[str, float] = {}
    iqrs: dict[str, float] = {}
    cols: list[np.ndarray] = []

    for col in features:
        arr = df[col].cast(pl.Float64).to_numpy().astype(np.float64)
        valid = arr[np.isfinite(arr)]
        med = float(np.median(valid)) if valid.size > 0 else 0.0
        std = float(np.std(valid)) if valid.size > 0 else 1.0
        if valid.size >= 4:
            q75, q25 = np.percentile(valid, [75, 25])
            iqr = float(q75 - q25)
        else:
            iqr = std
        if std < 1e-9:
            std = 1.0
        if iqr < 1e-9:
            iqr = std
        imputed = np.where(np.isfinite(arr), arr, med)
        cols.append(imputed)
        medians[col] = med
        stds[col] = std
        iqrs[col] = iqr

    matrix = np.column_stack(cols)
    return matrix, medians, stds, iqr_dict_clean(iqrs)


def iqr_dict_clean(iqrs: dict[str, float]) -> dict[str, float]:
    """Ensure every IQR value is strictly positive."""
    return {k: (v if v > 1e-9 else 1.0) for k, v in iqrs.items()}


def _normalize_scores(raw_scores: np.ndarray) -> np.ndarray:
    """Min-max normalize raw PyOD decision scores into [0, 1]."""
    arr = np.asarray(raw_scores, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < 1e-12:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def _instantiate_detector(
    name: str,
    contamination: float,
    n_rows: int,
    random_state: int,
) -> Any:
    """Instantiate a single configured PyOD detector."""
    if name == "IForest":
        return IForest(
            contamination=contamination,
            n_estimators=100,
            random_state=random_state,
        )
    if name == "ECOD":
        return ECOD(contamination=contamination)
    if name == "HBOS":
        n_bins = min(max(5, int(np.sqrt(max(n_rows, 25)))), 20)
        return HBOS(contamination=contamination, n_bins=n_bins)
    if name == "LOF":
        n_neighbors = min(20, max(2, n_rows - 1))
        return LOF(contamination=contamination, n_neighbors=n_neighbors)
    raise ValueError(
        f"Unsupported detector '{name}'. Choose from {SUPPORTED_DETECTORS}."
    )


def _compute_shap_attributions(
    detector_name: str,
    fitted_model: Any,
    x_scaled: np.ndarray,
    x_raw: np.ndarray,
    medians: dict[str, float],
    stds: dict[str, float],
    features: list[str],
    anomaly_indices: list[int],
) -> tuple[np.ndarray, str]:
    """Compute per-feature attribution scores using SHAP when supported.

    For ``IForest`` (and the tree component of ``Ensemble``), uses exact
    ``shap.TreeExplainer`` directly on the underlying sklearn IsolationForest
    estimator — fast, deterministic, and game-theoretically grounded.
    For non-tree detectors (``ECOD``, ``HBOS``, ``LOF``), computes marginal
    feature-perturbation SHAP approximations by replacing each feature with its
    robust median baseline and measuring the anomaly score drop.
    """
    n_rows, n_feats = x_raw.shape
    shap_matrix = np.zeros((n_rows, n_feats), dtype=np.float64)

    # 1. Exact TreeExplainer for Isolation Forest / Ensemble
    tree_estimator = None
    if detector_name == "IForest" and hasattr(fitted_model, "detector_"):
        tree_estimator = fitted_model.detector_
    elif isinstance(fitted_model, dict) and "IForest" in fitted_model:
        tree_estimator = getattr(fitted_model["IForest"], "detector_", None)

    if tree_estimator is not None:
        try:
            import shap

            explainer = shap.TreeExplainer(tree_estimator)
            raw_vals = explainer.shap_values(x_scaled)
            if isinstance(raw_vals, list):
                raw_vals = raw_vals[0]
            # In sklearn IsolationForest, lower score_samples => more anomalous,
            # so negate SHAP values so positive => pushes toward ANOMALY.
            shap_matrix = -np.asarray(raw_vals, dtype=np.float64)
            return shap_matrix, "SHAP TreeExplainer (exact)"
        except Exception:
            pass

    # 2. Marginal median-replacement perturbation attribution (exact baseline
    #    masking for PyOD ECOD/HBOS/LOF — fast and strictly deterministic)
    try:
        model = fitted_model["ECOD"] if isinstance(fitted_model, dict) else fitted_model
        if hasattr(model, "decision_function"):
            target_idx = (
                anomaly_indices
                if len(anomaly_indices) <= 250
                else anomaly_indices[:250]
            )
            if target_idx:
                subset = x_scaled[target_idx]
                base_scores = np.asarray(
                    model.decision_function(subset), dtype=np.float64
                )
                baseline_vec = np.median(x_scaled, axis=0)
                for col_i in range(n_feats):
                    perturbed = subset.copy()
                    perturbed[:, col_i] = baseline_vec[col_i]
                    new_scores = np.asarray(
                        model.decision_function(perturbed), dtype=np.float64
                    )
                    shap_matrix[target_idx, col_i] = base_scores - new_scores
                return shap_matrix, "SHAP Marginal Perturbation"
    except Exception:
        pass

    # 3. Robust standardized z-deviation fallback
    for col_i, col in enumerate(features):
        shap_matrix[:, col_i] = np.abs(x_raw[:, col_i] - medians[col]) / max(
            stds[col], 1e-9
        )
    return shap_matrix, "Robust Z-Deviation Attribution"


def _severity_label(norm_score: float, is_anomaly: bool) -> str:
    """Map normalized anomaly score to human-readable severity band."""
    if not is_anomaly:
        return "NORMAL"
    if norm_score >= 0.78:
        return "HIGH"
    if norm_score >= 0.45:
        return "MEDIUM"
    return "LOW"


def _format_value(val: float) -> str:
    """Compact number formatting for plain-English explanations."""
    abs_v = abs(val)
    if abs_v >= 1_000_000:
        return f"{val / 1_000_000:,.2f}M"
    if abs_v >= 1_000:
        return f"{val:,.0f}"
    if abs_v >= 10:
        return f"{val:,.1f}"
    return f"{val:,.2f}"


def _build_explanation_text(
    row_raw: np.ndarray,
    row_shap: np.ndarray,
    features: list[str],
    medians: dict[str, float],
    stds: dict[str, float],
    is_anomaly: bool,
    norm_score: float,
    severity: str,
) -> tuple[str, str]:
    """Generate a clear plain-English explanation for a single record."""
    # Rank by positive contribution pushing toward anomaly; fallback to |SHAP|
    order = np.argsort(-row_shap)
    top_idx = int(order[0])
    top_feature = features[top_idx]

    if not is_anomaly:
        return (
            top_feature,
            f"Within normal baseline (score {norm_score:.2f}).",
        )

    reasons: list[str] = []
    for idx in order[:2]:
        feat = features[int(idx)]
        val = float(row_raw[int(idx)])
        med = medians[feat]
        std = max(stds[feat], 1e-9)
        shap_v = float(row_shap[int(idx)])
        z_score = (val - med) / std

        if abs(med) > 1e-6 and (val / med >= 2.0 or 0 < val / med <= 0.45):
            ratio = val / med
            direction = "higher" if ratio >= 1.0 else "lower"
            reasons.append(
                f"{feat}={_format_value(val)} "
                f"({ratio:.1f}x median {_format_value(med)}, "
                f"{direction}, z={z_score:+.1f}, SHAP={shap_v:+.2f})"
            )
        else:
            direction = "above" if val >= med else "below"
            reasons.append(
                f"{feat}={_format_value(val)} "
                f"({direction} median {_format_value(med)}, "
                f"z={z_score:+.1f}, SHAP={shap_v:+.2f})"
            )

    summary = (
        f"Flagged [{severity}] (score {norm_score:.2f}): " + "; ".join(reasons) + "."
    )
    return top_feature, summary


def detect_anomalies(
    df: pl.DataFrame,
    detector: str = "IForest",
    contamination: float = 0.05,
    feature_columns: list[str] | None = None,
    random_state: int = 42,
) -> AnomalyResult:
    """Run PyOD anomaly detection with SHAP-based plain-English explanations.

    Args:
        df: Input Polars DataFrame.
        detector: One of ``IForest``, ``ECOD``, ``HBOS``, ``LOF``,
            or ``Ensemble``.
        contamination: Expected outlier proportion in ``(0, 0.5)``.
        feature_columns: Optional subset of numeric columns to score.
        random_state: Seed for reproducibility.

    Returns:
        :class:`AnomalyResult` containing scores, labels, SHAP matrix,
        and per-row human-readable explanations.
    """
    start = time.perf_counter()
    if detector not in SUPPORTED_DETECTORS:
        raise ValueError(
            f"Unsupported detector '{detector}'. " f"Choose from {SUPPORTED_DETECTORS}."
        )
    if not (0.001 <= contamination < 0.5):
        raise ValueError("contamination must be in the range [0.001, 0.5).")
    if df.height < 5:
        raise ValueError("At least 5 rows are required for anomaly detection.")

    features = _select_numeric_features(df, feature_columns)
    if not features:
        raise ValueError(
            "No non-constant numerical columns available for anomaly " "detection."
        )

    x_raw, medians, stds, iqrs = _build_feature_matrix(df, features)
    scaler = RobustScaler()
    x_scaled = scaler.fit_transform(x_raw)
    # Clip extreme scaled values only for LOF numeric stability; keep raw intact
    x_scaled = np.nan_to_num(x_scaled, nan=0.0, posinf=1e6, neginf=-1e6)

    if detector == "Ensemble":
        models: dict[str, Any] = {}
        norm_stack: list[np.ndarray] = []
        for sub_name in ("IForest", "ECOD", "HBOS"):
            sub_model = _instantiate_detector(
                sub_name, contamination, df.height, random_state
            )
            sub_model.fit(x_scaled)
            sub_scores = np.asarray(sub_model.decision_scores_, dtype=float)
            models[sub_name] = sub_model
            norm_stack.append(_normalize_scores(sub_scores))
        raw_scores = np.mean(np.column_stack(norm_stack), axis=1)
        threshold = float(np.quantile(raw_scores, 1.0 - contamination))
        labels = (raw_scores >= threshold).astype(int)
        fitted_model: Any = models
    else:
        model = _instantiate_detector(detector, contamination, df.height, random_state)
        model.fit(x_scaled)
        raw_scores = np.asarray(model.decision_scores_, dtype=float)
        labels = np.asarray(model.labels_, dtype=int)
        fitted_model = model

    norm_scores = _normalize_scores(raw_scores)
    anomaly_indices = np.where(labels == 1)[0].tolist()

    shap_values, method_label = _compute_shap_attributions(
        detector_name=detector,
        fitted_model=fitted_model,
        x_scaled=x_scaled,
        x_raw=x_raw,
        medians=medians,
        stds=stds,
        features=features,
        anomaly_indices=anomaly_indices,
    )

    severities: list[str] = []
    top_features: list[str] = []
    explanations: list[str] = []
    for idx in range(df.height):
        is_anom = bool(labels[idx] == 1)
        sev = _severity_label(float(norm_scores[idx]), is_anom)
        top_feat, expl = _build_explanation_text(
            row_raw=x_raw[idx],
            row_shap=shap_values[idx],
            features=features,
            medians=medians,
            stds=stds,
            is_anomaly=is_anom,
            norm_score=float(norm_scores[idx]),
            severity=sev,
        )
        severities.append(sev)
        top_features.append(top_feat)
        explanations.append(expl)

    records_df = pl.DataFrame(
        {
            "row_index": list(range(df.height)),
            "is_anomaly": [bool(x == 1) for x in labels.tolist()],
            "anomaly_score": [round(float(x), 4) for x in norm_scores],
            "raw_score": [round(float(x), 4) for x in raw_scores],
            "severity": severities,
            "top_feature": top_features,
            "explanation": explanations,
        }
    )

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return AnomalyResult(
        records_df=records_df,
        detector_name=detector,
        contamination=contamination,
        feature_columns=features,
        anomaly_indices=anomaly_indices,
        scores=raw_scores,
        normalized_scores=norm_scores,
        labels=labels,
        shap_values=shap_values,
        explanation_method=method_label,
        feature_medians=medians,
        feature_stds=stds,
        feature_iqrs=iqrs,
        elapsed_ms=round(elapsed_ms, 2),
    )
