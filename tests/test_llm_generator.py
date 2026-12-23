"""Tests for air-gapped Ollama NL -> DAX & Power Query M generator."""

import io
import json
import zipfile
from unittest.mock import MagicMock, patch

import pytest

from src.config import AirGapViolationError, assert_airgapped_url
from src.llm_generator import (
    export_power_bi_bundle,
    generate_power_bi_assets,
    serialize_schema,
    validate_dax,
    validate_power_query_m,
)
from src.privacy import scrub_pii, verify_no_pii_leak
from src.sample_data import (
    generate_hr_payroll_dataset,
    generate_retail_sales_dataset,
)


def test_airgap_guard_blocks_external_urls():
    assert assert_airgapped_url("http://localhost:11434") == ("http://localhost:11434")
    assert assert_airgapped_url("http://127.0.0.1:11434/") == ("http://127.0.0.1:11434")
    assert assert_airgapped_url("http://ollama:11434") == "http://ollama:11434"

    with pytest.raises(AirGapViolationError):
        assert_airgapped_url("https://api.openai.com/v1/chat/completions")
    with pytest.raises(AirGapViolationError):
        assert_airgapped_url("https://generativelanguage.googleapis.com")


def test_schema_serialization_contains_zero_raw_pii():
    hr_df, _ = generate_hr_payroll_dataset(n_rows=30, seed=42)
    scrubbed, _ = scrub_pii(hr_df, mode="regex")
    schema_text = serialize_schema(scrubbed, table_name="HR_Payroll")
    assert "Table Name: 'HR_Payroll'" in schema_text
    assert "salary" in schema_text
    assert not verify_no_pii_leak(schema_text)


@pytest.mark.parametrize(
    "question",
    [
        "What is the total revenue by category?",
        "Show average unit price per region",
        "Revenue YTD over order_date",
        "Year-over-year growth % for revenue",
        "Top 5 category by total revenue",
        "Percentage share of revenue by region",
        "Count anomalous quantity orders",
    ],
)
def test_deterministic_synthesizer_produces_valid_dax_and_m(question):
    retail_df, _ = generate_retail_sales_dataset(n_rows=40, seed=123)
    res = generate_power_bi_assets(
        question=question,
        df=retail_df,
        table_name="RetailSales",
        use_ollama=False,
    )
    assert res.dax_validation.valid is True, res.dax_validation.errors
    assert res.m_validation.valid is True, res.m_validation.errors
    assert not res.dax_validation.pii_leaks
    assert not res.m_validation.pii_leaks


def test_ollama_repair_loop_recovers_from_bad_first_attempt():
    retail_df, _ = generate_retail_sales_dataset(n_rows=20, seed=1)
    bad_payload = json.dumps(
        {
            "dax": "Bad Measure = SUM('RetailSales'[revenue]",  # missing )
            "power_query_m": "Table.RowCount(Source)",  # missing let..in
            "explanation": "broken first draft",
        }
    )
    good_payload = json.dumps(
        {
            "dax": "Total Revenue = SUM('RetailSales'[revenue])",
            "power_query_m": (
                'let\n  Source = Excel.CurrentWorkbook(){[Name="RetailSales"]}'
                "[Content]\nin\n  Source"
            ),
            "explanation": "fixed on retry",
        }
    )
    mock_resp1 = MagicMock()
    mock_resp1.json.return_value = {"response": bad_payload}
    mock_resp1.raise_for_status.return_value = None
    mock_resp2 = MagicMock()
    mock_resp2.json.return_value = {"response": good_payload}
    mock_resp2.raise_for_status.return_value = None

    with patch("src.llm_generator.requests.post", side_effect=[mock_resp1, mock_resp2]):
        res = generate_power_bi_assets(
            question="Total revenue?",
            df=retail_df,
            table_name="RetailSales",
            use_ollama=True,
            max_retries=2,
        )
    assert res.attempts == 2
    assert "Ollama Local LLM" in res.engine_used
    assert res.dax_validation.valid is True
    assert res.m_validation.valid is True


def test_validators_catch_syntax_errors():
    hr_df, _ = generate_hr_payroll_dataset(n_rows=10)
    bad_dax = validate_dax("SUM('HR'[salary]", hr_df)
    assert bad_dax.valid is False
    bad_m = validate_power_query_m("Source = 123", hr_df)
    assert bad_m.valid is False


def test_export_power_bi_bundle_zip():
    hr_df, _ = generate_hr_payroll_dataset(n_rows=20)
    gen = generate_power_bi_assets(
        "Total salary by department", hr_df, "HR_Payroll", use_ollama=False
    )
    bundle = export_power_bi_bundle([gen], dataset_name="HR_Payroll")
    with zipfile.ZipFile(io.BytesIO(bundle), "r") as zf:
        names = set(zf.namelist())
        assert "measures.dax" in names
        assert "queries.pq" in names
        assert "model_spec.json" in names
        assert "POWERBI_IMPORT_GUIDE.md" in names
