"""Tests for cleaning proposals, HITL approval gates, and audit chain."""

import sqlite3

import polars as pl

from src.anomaly import detect_anomalies
from src.cleaning import apply_approved_actions, propose_cleaning_actions
from src.governance import AuditLogger, commit_approved_batch


def test_pending_and_rejected_actions_never_mutate():
    df = pl.DataFrame(
        {
            "id": [1, 2, 2, 3, 4, 5],
            "salary": [50000.0, 52000.0, 52000.0, None, 51000.0, 500000.0],
            "dept": ["IT", "HR", "HR", " IT ", "Ops", "IT"],
        }
    )
    anom = detect_anomalies(df, detector="IForest", contamination=0.17)
    actions = propose_cleaning_actions(df, anom)
    assert len(actions) >= 3

    # Leave all PENDING -> dataset must remain identical
    untouched, log = apply_approved_actions(df, actions)
    assert untouched.equals(df)
    assert all(not entry["applied"] for entry in log)

    # Mark all REJECTED -> still untouched
    for act in actions:
        act.status = "REJECTED"
    untouched2, _ = apply_approved_actions(df, actions)
    assert untouched2.equals(df)


def test_commit_approved_batch_and_hash_chain_integrity(tmp_path):
    db_file = tmp_path / "audit.sqlite"
    logger = AuditLogger(db_file)
    df = pl.DataFrame(
        {
            "id": [1, 2, 2, 3, 4, 5],
            "amount": [10.0, 12.0, 12.0, None, 11.0, 13.0],
            "name": [" a ", "b", "b", "c", "d", "e"],
        }
    )
    actions = propose_cleaning_actions(df)
    for act in actions:
        act.status = "APPROVED"

    cleaned, summary = commit_approved_batch(
        df=df, actions=actions, reviewer="Reviewer1", audit_logger=logger
    )
    assert cleaned.height == 5  # duplicate removed
    assert cleaned["amount"].null_count() == 0  # median imputed
    assert cleaned["name"][0] == "a"  # whitespace trimmed
    assert summary["checksum_before"] != summary["checksum_after"]

    intact, count = logger.verify_chain_integrity()
    assert intact is True
    assert count >= len(actions) + 1

    md = logger.export_markdown_report()
    assert "VERIFIED (INTACT)" in md

    # Tamper with one row and confirm detection!
    conn = sqlite3.connect(str(db_file))
    conn.execute("UPDATE audit_events SET decision = 'TAMPERED' WHERE id = 1")
    conn.commit()
    conn.close()

    intact_after, _ = logger.verify_chain_integrity()
    assert intact_after is False
