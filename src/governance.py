"""Human-in-the-loop governance and tamper-evident audit logging.

Maintains a SHA-256 hash-chained SQLite audit trail recording every analyst
decision, dataset checksum transition, PII scrubbing summary, and Power BI
code approval for enterprise compliance (GDPR / DPDP / SOC 2 / HIPAA).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

import polars as pl

from src.cleaning import CleaningAction, apply_approved_actions
from src.ingestion import compute_dataframe_checksum


class AuditLogger:
    """Hash-chained SQLite audit logger for governance decisions."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._persistent_conn: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            # Streamlit executes reruns across worker threads; guard access with a lock.
            self._persistent_conn = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connect(self) -> tuple[sqlite3.Connection, bool]:
        if self._persistent_conn is not None:
            return self._persistent_conn, False
        return sqlite3.connect(self.db_path), True

    def _ensure_schema(self) -> None:
        conn, should_close = self._connect()
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    dataset_checksum_before TEXT,
                    dataset_checksum_after TEXT,
                    reviewer TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    action_id TEXT,
                    details_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL
                )
                """)
            conn.commit()
        finally:
            if should_close:
                conn.close()

    def _last_hash(self, conn: sqlite3.Connection) -> str:
        cur = conn.execute(
            "SELECT event_hash FROM audit_events ORDER BY id DESC LIMIT 1"
        )
        row = cur.fetchone()
        return str(row[0]) if row else "0" * 64

    @staticmethod
    def _compute_event_hash(
        prev_hash: str,
        timestamp_utc: str,
        event_type: str,
        reviewer: str,
        decision: str,
        action_id: str,
        details_json: str,
    ) -> str:
        payload = "|".join(
            [
                prev_hash,
                timestamp_utc,
                event_type,
                reviewer,
                decision,
                action_id,
                details_json,
            ]
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def log_event(
        self,
        event_type: str,
        reviewer: str,
        decision: str,
        details: dict[str, Any],
        action_id: str = "",
        checksum_before: str = "",
        checksum_after: str = "",
    ) -> str:
        """Append a hash-chained governance event and return its SHA-256."""
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        details_json = json.dumps(details, sort_keys=True, default=str)
        with self._lock:
            conn, should_close = self._connect()
            try:
                prev_hash = self._last_hash(conn)
                event_hash = self._compute_event_hash(
                    prev_hash=prev_hash,
                    timestamp_utc=ts,
                    event_type=event_type,
                    reviewer=reviewer,
                    decision=decision,
                    action_id=action_id,
                    details_json=details_json,
                )
                conn.execute(
                    """
                    INSERT INTO audit_events (
                        timestamp_utc, event_type, dataset_checksum_before,
                        dataset_checksum_after, reviewer, decision, action_id,
                        details_json, prev_hash, event_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts,
                        event_type,
                        checksum_before,
                        checksum_after,
                        reviewer,
                        decision,
                        action_id,
                        details_json,
                        prev_hash,
                        event_hash,
                    ),
                )
                conn.commit()
                return event_hash
            finally:
                if should_close:
                    conn.close()

    def fetch_events(self, limit: int = 200) -> list[dict[str, Any]]:
        """Return recent audit events ordered oldest-to-newest."""
        with self._lock:
            conn, should_close = self._connect()
            try:
                conn.row_factory = sqlite3.Row
                cur = conn.execute(
                    "SELECT * FROM audit_events ORDER BY id ASC LIMIT ?",
                    (limit,),
                )
                rows = []
                for row in cur.fetchall():
                    item = dict(row)
                    item["details"] = json.loads(item.pop("details_json"))
                    rows.append(item)
                return rows
            finally:
                if should_close:
                    conn.close()

    def verify_chain_integrity(self) -> tuple[bool, int]:
        """Recompute SHA-256 chain links to verify zero tampering."""
        with self._lock:
            conn, should_close = self._connect()
            try:
                cur = conn.execute(
                    "SELECT timestamp_utc, event_type, reviewer, decision, "
                    "action_id, details_json, prev_hash, event_hash "
                    "FROM audit_events ORDER BY id ASC"
                )
                expected_prev = "0" * 64
                count = 0
                for (
                    ts,
                    event_type,
                    reviewer,
                    decision,
                    action_id,
                    details_json,
                    prev_hash,
                    event_hash,
                ) in cur.fetchall():
                    if prev_hash != expected_prev:
                        return False, count
                    recomputed = self._compute_event_hash(
                        prev_hash=prev_hash,
                        timestamp_utc=ts,
                        event_type=event_type,
                        reviewer=reviewer,
                        decision=decision,
                        action_id=action_id or "",
                        details_json=details_json,
                    )
                    if recomputed != event_hash:
                        return False, count
                    expected_prev = event_hash
                    count += 1
                return True, count
            finally:
                if should_close:
                    conn.close()

    def export_markdown_report(self) -> str:
        """Render the audit trail as a compliance-ready Markdown report."""
        valid, count = self.verify_chain_integrity()
        events = self.fetch_events(limit=500)
        status = "VERIFIED (INTACT)" if valid else "TAMPER DETECTED"
        lines = [
            "# DataCopilot AI — Governance Audit Report",
            "",
            f"- **Chain Integrity:** {status}",
            f"- **Total Logged Events:** {count}",
            "",
            "| # | Timestamp (UTC) | Event | Action | Reviewer | Decision | Hash |",
            "|---|---|---|---|---|---|---|",
        ]
        for ev in events:
            lines.append(
                f"| {ev['id']} | {ev['timestamp_utc'][:19]} | "
                f"{ev['event_type']} | {ev['action_id'] or '-'} | "
                f"{ev['reviewer']} | {ev['decision']} | "
                f"`{ev['event_hash'][:10]}` |"
            )
        return "\n".join(lines)


def commit_approved_batch(
    df: pl.DataFrame,
    actions: list[CleaningAction],
    reviewer: str,
    audit_logger: AuditLogger,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Enforce HITL approval gate, apply approved fixes, and record audit."""
    clean_reviewer = reviewer.strip() or "Anonymous Analyst"
    before_hash = compute_dataframe_checksum(df)
    cleaned_df, exec_log = apply_approved_actions(df, actions)
    after_hash = compute_dataframe_checksum(cleaned_df)

    approved = [a for a in actions if a.status == "APPROVED"]
    rejected = [a for a in actions if a.status == "REJECTED"]
    pending = [a for a in actions if a.status == "PENDING"]

    for act in actions:
        if act.status in {"APPROVED", "REJECTED"}:
            audit_logger.log_event(
                event_type="HITL_ACTION_DECISION",
                reviewer=act.reviewer or clean_reviewer,
                decision=act.status,
                action_id=act.action_id,
                checksum_before=before_hash,
                checksum_after=after_hash if act.status == "APPROVED" else before_hash,
                details={
                    "action_type": act.action_type,
                    "column": act.column or "ALL",
                    "rationale": act.rationale,
                    "note": act.reviewer_note,
                },
            )

    batch_summary = {
        "reviewer": clean_reviewer,
        "checksum_before": before_hash,
        "checksum_after": after_hash,
        "rows_before": df.height,
        "rows_after": cleaned_df.height,
        "approved_count": len(approved),
        "rejected_count": len(rejected),
        "pending_count": len(pending),
        "execution_log": exec_log,
    }
    audit_logger.log_event(
        event_type="HITL_BATCH_COMMIT",
        reviewer=clean_reviewer,
        decision="COMMITTED",
        checksum_before=before_hash,
        checksum_after=after_hash,
        details={
            "approved": len(approved),
            "rejected": len(rejected),
            "pending": len(pending),
            "rows_before": df.height,
            "rows_after": cleaned_df.height,
        },
    )
    return cleaned_df, batch_summary
