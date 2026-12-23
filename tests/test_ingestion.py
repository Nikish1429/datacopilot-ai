"""Tests for Polars ingestion, schema inference, and data profiling."""

import datetime
import io
import sqlite3

import polars as pl
import pytest

from src.ingestion import (
    compute_dataframe_checksum,
    detect_file_type,
    infer_schema,
    list_sqlite_tables,
    load_data,
    load_data_with_metrics,
    profile_dataframe,
)


def test_load_data_csv(tmp_path):
    csv_file = tmp_path / "sales.csv"
    csv_file.write_text("id,name,amount\n1,Alice,100.5\n2,Bob,200.0\n")
    df = load_data(str(csv_file), "csv")
    assert df.shape == (2, 3)
    assert df.columns == ["id", "name", "amount"]


def test_load_data_csv_latin1(tmp_path):
    csv_file = tmp_path / "latin1.csv"
    csv_file.write_bytes("id,city\n1,München\n2,Zürich\n".encode("latin-1"))
    df = load_data(str(csv_file), "csv")
    assert df.shape == (2, 2)


def test_load_data_tsv_bytes():
    raw = b"id\tdept\n1\tFinance\n2\tHR\n"
    df = load_data(raw, "tsv")
    assert df.shape == (2, 2)
    assert df["dept"].to_list() == ["Finance", "HR"]


def test_load_data_xlsx(tmp_path):
    xlsx = tmp_path / "sample.xlsx"
    pl.DataFrame({"cat": ["A", "B"], "val": [10, 20]}).write_excel(str(xlsx))
    df = load_data(str(xlsx), "xlsx")
    assert df.shape == (2, 2)
    assert df.columns == ["cat", "val"]


def test_load_data_parquet(tmp_path):
    pq = tmp_path / "sample.parquet"
    pl.DataFrame({"x": [1, 2, 3], "y": [4.0, 5.0, 6.0]}).write_parquet(str(pq))
    df = load_data(str(pq), "parquet")
    assert df.shape == (3, 2)


def test_load_data_json_buffer():
    payload = b'[{"a": 1, "b": "hi"}, {"a": 2, "b": "bye"}]'
    df = load_data(io.BytesIO(payload), "json")
    assert df.shape == (2, 2)


def test_load_data_sqlite_and_list_tables(tmp_path):
    db = tmp_path / "enterprise.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE alpha (id INT, val REAL)")
    conn.execute("INSERT INTO alpha VALUES (1, 9.5), (2, 11.2)")
    conn.execute("CREATE TABLE beta (name TEXT)")
    conn.execute("INSERT INTO beta VALUES ('x')")
    conn.commit()
    conn.close()

    tables = list_sqlite_tables(db)
    assert tables == ["alpha", "beta"]
    df = load_data((db, "alpha"), "sqlite")
    assert df.shape == (2, 2)
    assert df.columns == ["id", "val"]


def test_load_data_invalid_type():
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_data("data.avro", "avro")


def test_detect_file_type():
    assert detect_file_type("report.xlsx") == "xlsx"
    assert detect_file_type("data.db") == "sqlite"
    assert detect_file_type("export.CSV") == "csv"
    with pytest.raises(ValueError):
        detect_file_type("archive.zip")


def test_infer_schema_and_profile():
    df = pl.DataFrame(
        {
            "id": [1, 2, 2],
            "salary": [50000.0, 60000.0, 60000.0],
            "dept": ["HR", "IT", None],
            "hired": [
                datetime.date(2024, 1, 1),
                datetime.date(2024, 2, 1),
                datetime.date(2024, 2, 1),
            ],
        }
    )
    schema = infer_schema(df)
    assert schema["numerical"] == ["id", "salary"]
    assert schema["categorical"] == ["dept"]
    assert schema["datetime"] == ["hired"]

    prof = profile_dataframe(df)
    assert prof["rows"] == 3
    assert prof["total_nulls"] == 1
    assert len(compute_dataframe_checksum(df)) == 16


def test_load_data_with_metrics(tmp_path):
    csv_file = tmp_path / "m.csv"
    csv_file.write_text("a,b\n1,2\n3,4\n")
    df, metrics = load_data_with_metrics(csv_file, "csv")
    assert df.shape == (2, 2)
    assert metrics["rows"] == 2
    assert metrics["elapsed_ms"] >= 0.0
