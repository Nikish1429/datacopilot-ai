"""Proposed data-cleaning actions and deterministic Polars execution.

Every proposed fix is represented as an immutable :class:`CleaningAction`
proposal so that human analysts can review, approve, or reject each change
before any mutation occurs on the underlying dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import polars as pl

from src.anomaly import AnomalyResult
from src.ingestion import infer_schema


@dataclass
class CleaningAction:
    """A single reviewable data-cleaning proposal."""

    action_id: str
    action_type: str
    column: str | None
    row_indices: list[int] = field(default_factory=list)
    parameters: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    severity: str = "MEDIUM"
    impact_summary: str = ""
    status: str = "PENDING"  # PENDING | APPROVED | REJECTED
    reviewer: str = ""
    reviewer_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize action proposal for audit logging and UI display."""
        return {
            "action_id": self.action_id,
            "action_type": self.action_type,
            "column": self.column or "ALL",
            "affected_rows": len(self.row_indices),
            "severity": self.severity,
            "rationale": self.rationale,
            "impact_summary": self.impact_summary,
            "status": self.status,
            "reviewer": self.reviewer,
            "reviewer_note": self.reviewer_note,
            "parameters": self.parameters,
        }


def propose_cleaning_actions(
    df: pl.DataFrame,
    anomaly_result: AnomalyResult | None = None,
) -> list[CleaningAction]:
    """Generate human-reviewable cleaning proposals from profiling & anomalies."""
    actions: list[CleaningAction] = []
    counter = 1
    schema_cats = infer_schema(df)

    # 1. Exact duplicate rows
    dup_count = int(df.height - df.unique().height) if df.height else 0
    if dup_count > 0:
        actions.append(
            CleaningAction(
                action_id=f"ACT-{counter:03d}",
                action_type="DROP_DUPLICATES",
                column=None,
                rationale=f"Detected {dup_count} exact duplicate row(s).",
                severity="MEDIUM",
                impact_summary=f"Removes {dup_count} duplicate record(s).",
            )
        )
        counter += 1

    # 2. Missing value imputation proposals
    for col in df.columns:
        null_ct = int(df[col].null_count())
        if null_ct == 0:
            continue
        null_pct = 100.0 * null_ct / max(df.height, 1)
        if col in schema_cats["numerical"]:
            med_val = df[col].drop_nulls().median()
            fill_val = float(med_val) if med_val is not None else 0.0
            actions.append(
                CleaningAction(
                    action_id=f"ACT-{counter:03d}",
                    action_type="IMPUTE_MEDIAN",
                    column=col,
                    parameters={"fill_value": round(fill_val, 4)},
                    rationale=(
                        f"Column '{col}' has {null_ct} null(s) " f"({null_pct:.1f}%)."
                    ),
                    severity="HIGH" if null_pct >= 10.0 else "LOW",
                    impact_summary=(
                        f"Fills {null_ct} null(s) with median " f"{fill_val:,.2f}."
                    ),
                )
            )
            counter += 1
        elif col in schema_cats["categorical"]:
            mode_series = df[col].drop_nulls().mode()
            fill_str = str(mode_series[0]) if mode_series.len() > 0 else "UNKNOWN"
            actions.append(
                CleaningAction(
                    action_id=f"ACT-{counter:03d}",
                    action_type="IMPUTE_MODE",
                    column=col,
                    parameters={"fill_value": fill_str},
                    rationale=(
                        f"Column '{col}' has {null_ct} null(s) " f"({null_pct:.1f}%)."
                    ),
                    severity="LOW",
                    impact_summary=(f"Fills {null_ct} null(s) with mode '{fill_str}'."),
                )
            )
            counter += 1

    # 3. Leading/trailing whitespace hygiene
    for col in schema_cats["categorical"]:
        if df[col].dtype in (pl.String, pl.Utf8):
            trimmed = df[col].str.strip_chars()
            changed = int((df[col] != trimmed).fill_null(False).sum())
            if changed > 0:
                actions.append(
                    CleaningAction(
                        action_id=f"ACT-{counter:03d}",
                        action_type="TRIM_WHITESPACE",
                        column=col,
                        rationale=(
                            f"Column '{col}' has {changed} value(s) with "
                            "leading/trailing whitespace."
                        ),
                        severity="LOW",
                        impact_summary=f"Trims whitespace in {changed} cell(s).",
                    )
                )
                counter += 1

    # 4. Anomaly-driven review proposals (from PyOD + SHAP)
    if anomaly_result is not None and anomaly_result.n_anomalies > 0:
        anom_df = anomaly_result.records_df.filter(pl.col("is_anomaly"))
        for row in anom_df.sort("anomaly_score", descending=True).iter_rows(named=True):
            r_idx = int(row["row_index"])
            top_col = str(row["top_feature"])
            med_val = anomaly_result.feature_medians.get(top_col, 0.0)
            iqr_val = anomaly_result.feature_iqrs.get(top_col, 1.0)
            upper_cap = med_val + 1.5 * iqr_val
            lower_cap = med_val - 1.5 * iqr_val
            raw_v = df[top_col][r_idx]
            cap_v = upper_cap
            if raw_v is not None:
                fv = float(raw_v)
                cap_v = upper_cap if fv > med_val else lower_cap

            actions.append(
                CleaningAction(
                    action_id=f"ACT-{counter:03d}",
                    action_type="CAP_OUTLIER",
                    column=top_col,
                    row_indices=[r_idx],
                    parameters={
                        "lower_cap": round(lower_cap, 2),
                        "upper_cap": round(upper_cap, 2),
                        "suggested_value": round(cap_v, 2),
                        "median": round(med_val, 2),
                    },
                    rationale=str(row["explanation"]),
                    severity=str(row["severity"]),
                    impact_summary=(
                        f"Winsorize row {r_idx} '{top_col}' "
                        f"from {raw_v} -> {cap_v:,.2f}."
                    ),
                )
            )
            counter += 1

    return actions


def apply_approved_actions(
    df: pl.DataFrame,
    actions: list[CleaningAction],
) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    """Apply ONLY actions whose status is explicitly ``'APPROVED'``.

    Returns:
        Tuple of ``(cleaned_df, execution_log)``.
    """
    working = df.clone()
    execution_log: list[dict[str, Any]] = []

    # Process non-row-dropping mutations first
    for act in actions:
        if act.status != "APPROVED":
            execution_log.append(
                {
                    "action_id": act.action_id,
                    "action_type": act.action_type,
                    "column": act.column or "ALL",
                    "applied": False,
                    "reason": f"Skipped (status={act.status})",
                }
            )
            continue

        if act.action_type == "IMPUTE_MEDIAN" and act.column in working.columns:
            fill_v = act.parameters["fill_value"]
            working = working.with_columns(pl.col(act.column).fill_null(fill_v))
            execution_log.append(
                {
                    "action_id": act.action_id,
                    "action_type": act.action_type,
                    "column": act.column,
                    "applied": True,
                    "reason": f"Imputed nulls with median {fill_v}",
                }
            )
        elif act.action_type == "IMPUTE_MODE" and act.column in working.columns:
            fill_s = act.parameters["fill_value"]
            working = working.with_columns(pl.col(act.column).fill_null(fill_s))
            execution_log.append(
                {
                    "action_id": act.action_id,
                    "action_type": act.action_type,
                    "column": act.column,
                    "applied": True,
                    "reason": f"Imputed nulls with mode '{fill_s}'",
                }
            )
        elif act.action_type == "TRIM_WHITESPACE" and act.column in working.columns:
            working = working.with_columns(pl.col(act.column).str.strip_chars())
            execution_log.append(
                {
                    "action_id": act.action_id,
                    "action_type": act.action_type,
                    "column": act.column,
                    "applied": True,
                    "reason": "Trimmed whitespace",
                }
            )
        elif act.action_type == "CAP_OUTLIER" and act.column in working.columns:
            col = act.column
            idx_set = set(act.row_indices)
            suggested = act.parameters["suggested_value"]
            dtype = working[col].dtype
            replacement = (
                int(round(suggested)) if dtype.is_integer() else float(suggested)
            )
            values = working[col].to_list()
            for r_idx in idx_set:
                if 0 <= r_idx < len(values):
                    values[r_idx] = replacement
            working = working.with_columns(pl.Series(col, values, dtype=dtype))
            execution_log.append(
                {
                    "action_id": act.action_id,
                    "action_type": act.action_type,
                    "column": col,
                    "applied": True,
                    "reason": (f"Winsorized row(s) {sorted(idx_set)} to {replacement}"),
                }
            )
        elif act.action_type == "DROP_ROWS" and act.row_indices:
            drop_set = set(act.row_indices)
            keep_mask = [i not in drop_set for i in range(working.height)]
            working = working.filter(pl.Series(keep_mask))
            execution_log.append(
                {
                    "action_id": act.action_id,
                    "action_type": act.action_type,
                    "column": "ALL",
                    "applied": True,
                    "reason": f"Quarantined {len(drop_set)} row(s)",
                }
            )
        elif act.action_type == "DROP_DUPLICATES":
            before = working.height
            working = working.unique(maintain_order=True)
            removed = before - working.height
            execution_log.append(
                {
                    "action_id": act.action_id,
                    "action_type": act.action_type,
                    "column": "ALL",
                    "applied": True,
                    "reason": f"Removed {removed} duplicate row(s)",
                }
            )
        else:
            execution_log.append(
                {
                    "action_id": act.action_id,
                    "action_type": act.action_type,
                    "column": act.column or "ALL",
                    "applied": False,
                    "reason": "Unsupported action or missing column",
                }
            )

    return working, execution_log
