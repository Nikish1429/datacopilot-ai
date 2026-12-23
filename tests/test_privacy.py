"""Tests for air-gapped PII masking (Regex + Presidio dual layer)."""

import hashlib
import re

import polars as pl
import pytest

from src.privacy import (
    scrub_pii,
    scrub_pii_detailed,
    verify_no_pii_leak,
)
from src.sample_data import generate_banking_dataset, generate_hr_payroll_dataset

TAG_RE = re.compile(r"^<REDACTED_[A-Z_]+_[A-F0-9]{6}>$")


@pytest.mark.parametrize("mode", ["regex", "auto"])
def test_scrub_pii_synthetic_input(mode):
    name_val = "Alice Smith"
    email_val = "alice@example.com"
    phone_val = "555-123-4567"
    ssn_val = "219-09-8765"
    card_val = "4111111111111111"

    expected_name_hash = (
        hashlib.sha256(name_val.encode("utf-8")).hexdigest()[:6].upper()
    )
    expected_email_hash = (
        hashlib.sha256(email_val.encode("utf-8")).hexdigest()[:6].upper()
    )

    df = pl.DataFrame(
        {
            "customer_name": [name_val],
            "email": [email_val],
            "phone": [phone_val],
            "ssn": [ssn_val],
            "credit_card": [card_val],
        }
    )

    scrubbed_df, audit = scrub_pii(df, mode=mode)

    assert TAG_RE.match(scrubbed_df["customer_name"][0])
    assert scrubbed_df["customer_name"][0] == (
        f"<REDACTED_PERSON_{expected_name_hash}>"
    )
    assert scrubbed_df["email"][0] == (
        f"<REDACTED_EMAIL_ADDRESS_{expected_email_hash}>"
    )
    assert TAG_RE.match(scrubbed_df["phone"][0])
    assert TAG_RE.match(scrubbed_df["ssn"][0])
    assert TAG_RE.match(scrubbed_df["credit_card"][0])

    assert audit["customer_name"] == 1
    assert audit["email"] == 1
    assert audit["phone"] == 1
    assert audit["ssn"] == 1
    assert audit["credit_card"] == 1


def test_non_pii_columns_unmodified():
    df = pl.DataFrame(
        {
            "transaction_id": [101, 102, 103],
            "amount": [99.99, 150.00, 45.50],
            "is_active": [True, False, True],
            "notes": ["Standard order", "Processed clean", "No PII here"],
        }
    )
    scrubbed_df, audit = scrub_pii(df, mode="auto")
    assert scrubbed_df["transaction_id"].to_list() == [101, 102, 103]
    assert scrubbed_df["amount"].to_list() == [99.99, 150.00, 45.50]
    assert scrubbed_df["is_active"].to_list() == [True, False, True]
    assert scrubbed_df["notes"].to_list() == df["notes"].to_list()
    assert all(count == 0 for count in audit.values())


def test_deterministic_hashing_and_idempotency():
    df = pl.DataFrame({"email": ["bob@corp.org", "bob@corp.org"]})
    once, audit1 = scrub_pii(df, mode="regex")
    assert once["email"][0] == once["email"][1]
    assert audit1["email"] == 2

    twice, audit2 = scrub_pii(once, mode="regex")
    assert twice["email"].to_list() == once["email"].to_list()
    assert audit2["email"] == 0


def test_extended_entities_and_audit_report():
    bank_df, _ = generate_banking_dataset(n_rows=20, seed=7)
    scrubbed, report = scrub_pii_detailed(
        bank_df, mode="regex", include_extended=True, store_vault=True
    )
    assert report.counts_per_column["iban"] == 20
    assert report.counts_per_column["source_ip"] == 20
    assert report.counts_per_column["card_number"] == 20
    assert report.total_masked >= 100
    assert len(report.token_vault) > 0
    assert not verify_no_pii_leak(scrubbed.write_csv())


def test_hr_benchmark_zero_leak_after_scrub():
    hr_df, _ = generate_hr_payroll_dataset(n_rows=40, seed=42)
    scrubbed, report = scrub_pii_detailed(hr_df, mode="regex")
    assert report.counts_per_column["employee_name"] == 40
    assert report.counts_per_column["email"] == 40
    assert report.counts_per_column["phone"] == 40
    assert report.counts_per_column["ssn"] == 40
    assert report.counts_per_column["salary"] == 0
    assert not verify_no_pii_leak(scrubbed.write_csv())


def test_invalid_mode_raises():
    df = pl.DataFrame({"a": ["x"]})
    with pytest.raises(ValueError, match="Invalid PII mode"):
        scrub_pii(df, mode="cloud-api")
