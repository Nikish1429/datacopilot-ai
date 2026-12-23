"""Data ingestion, schema inference, and profiling module.

Uses Polars as the multi-threaded columnar execution engine for CSV, XLSX,
Parquet, JSON, and SQLite sources, with graceful encoding fallback and
automated data quality profiling.
"""

from __future__ import annotations

import hashlib
import io
import sqlite3
import time
from pathlib import Path
from typing import Any, BinaryIO, TextIO, Union

import polars as pl

SourceType = Union[str, Path, bytes, BinaryIO, TextIO]
InputSource = Union[
    str, Path, bytes, BinaryIO, TextIO, sqlite3.Connection, tuple[Any, str]
]

SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    "csv",
    "tsv",
    "xlsx",
    "xls",
    "excel",
    "parquet",
    "json",
    "sqlite",
    "sqlite3",
    "db",
)


def detect_file_type(filename: str | Path) -> str:
    """Infer normalized file type string from a filename extension."""
    ext = Path(filename).suffix.lstrip(".").lower()
    mapping = {
        "csv": "csv",
        "tsv": "tsv",
        "txt": "csv",
        "xlsx": "xlsx",
        "xls": "xlsx",
        "xlsm": "xlsx",
        "parquet": "parquet",
        "pq": "parquet",
        "json": "json",
        "ndjson": "json",
        "sqlite": "sqlite",
        "sqlite3": "sqlite",
        "db": "sqlite",
    }
    if ext not in mapping:
        raise ValueError(f"Unsupported file extension: '.{ext}'")
    return mapping[ext]


def list_sqlite_tables(
    source: Union[str, Path, sqlite3.Connection],
) -> list[str]:
    """Return user-defined table names from a SQLite database."""
    close_conn = False
    if isinstance(source, sqlite3.Connection):
        conn = source
    else:
        conn = sqlite3.connect(str(source))
        close_conn = True

    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name;"
        )
        return [row[0] for row in cursor.fetchall()]
    finally:
        if close_conn:
            conn.close()


def load_data(
    file_path_or_buffer: InputSource,
    file_type: str,
) -> pl.DataFrame:
    """Load data from CSV, TSV, XLSX, Parquet, JSON, or SQLite into Polars.

    Args:
        file_path_or_buffer: File path, buffer, raw bytes, SQLite connection,
            or ``(db_path_or_conn, table_name)`` tuple.
        file_type: File format ('csv', 'tsv', 'xlsx', 'parquet', 'json',
            'sqlite', 'db').

    Returns:
        polars.DataFrame: Clean loaded Polars DataFrame.

    Raises:
        ValueError: If ``file_type`` is unsupported or source fails to load.
    """
    ft_clean = str(file_type).strip().lower().lstrip(".")

    if ft_clean in ("csv", "text"):
        return _load_csv(file_path_or_buffer, separator=",")  # type: ignore
    if ft_clean == "tsv":
        return _load_csv(file_path_or_buffer, separator="\t")  # type: ignore
    if ft_clean in ("xlsx", "excel", "xls"):
        return _load_excel(file_path_or_buffer)  # type: ignore
    if ft_clean == "parquet":
        return _load_parquet(file_path_or_buffer)  # type: ignore
    if ft_clean in ("json", "ndjson"):
        return _load_json(file_path_or_buffer)  # type: ignore
    if ft_clean in ("sqlite", "sqlite3", "db"):
        return _load_sqlite(file_path_or_buffer)  # type: ignore
    raise ValueError(f"Unsupported file type: {file_type}")


def load_data_with_metrics(
    file_path_or_buffer: InputSource,
    file_type: str,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Load data and return both the DataFrame and ingestion telemetry."""
    start = time.perf_counter()
    df = load_data(file_path_or_buffer, file_type)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    metrics = {
        "file_type": str(file_type).strip().lower(),
        "rows": df.height,
        "columns": df.width,
        "elapsed_ms": round(elapsed_ms, 2),
        "memory_kb": round(df.estimated_size("kb"), 2),
        "checksum": compute_dataframe_checksum(df),
    }
    return df, metrics


def _load_csv(source: SourceType, separator: str = ",") -> pl.DataFrame:
    """Load CSV/TSV with multi-encoding fallback for enterprise exports."""
    if isinstance(source, (str, Path)):
        file_path = str(source)
        try:
            return pl.read_csv(
                file_path,
                encoding="utf-8",
                separator=separator,
                infer_schema_length=10000,
                ignore_errors=False,
            )
        except Exception:
            try:
                with open(file_path, "rb") as fh:
                    content_bytes = fh.read()
                return _load_csv_from_bytes(content_bytes, separator=separator)
            except Exception:
                return pl.read_csv(
                    file_path,
                    encoding="utf8-lossy",
                    separator=separator,
                    ignore_errors=True,
                )
    if isinstance(source, bytes):
        return _load_csv_from_bytes(source, separator=separator)
    if isinstance(source, io.BytesIO):
        raw = source.getvalue()
        return _load_csv_from_bytes(raw, separator=separator)
    if isinstance(source, io.StringIO):
        raw_str = source.getvalue()
        return pl.read_csv(
            io.StringIO(raw_str),
            separator=separator,
            infer_schema_length=10000,
        )
    # Generic file-like object (e.g., Streamlit UploadedFile)
    if hasattr(source, "read"):
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            payload = source.read()
            if isinstance(payload, bytes):
                return _load_csv_from_bytes(payload, separator=separator)
            if isinstance(payload, str):
                return pl.read_csv(
                    io.StringIO(payload),
                    separator=separator,
                    infer_schema_length=10000,
                )
        except Exception as err:
            raise ValueError(
                f"Unable to load CSV data from provided source: {err}"
            ) from err
    raise ValueError("Unable to load CSV data from provided source.")


def _load_csv_from_bytes(data: bytes, separator: str = ",") -> pl.DataFrame:
    """Decode raw bytes trying UTF-8, UTF-8-SIG, Latin-1, and CP1252."""
    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            text = data.decode(enc)
            return pl.read_csv(
                io.StringIO(text),
                separator=separator,
                infer_schema_length=10000,
            )
        except Exception:
            continue
    text = data.decode("utf-8", errors="replace")
    return pl.read_csv(
        io.StringIO(text),
        separator=separator,
        ignore_errors=True,
    )


def _load_excel(source: Union[str, Path, bytes, BinaryIO]) -> pl.DataFrame:
    """Load Excel workbook using calamine engine with openpyxl fallback."""
    buf: Any = io.BytesIO(source) if isinstance(source, bytes) else source
    if hasattr(buf, "seek"):
        buf.seek(0)
    try:
        return pl.read_excel(buf, engine="calamine")
    except Exception:
        if hasattr(buf, "seek"):
            buf.seek(0)
        try:
            return pl.read_excel(buf, engine="openpyxl")
        except Exception as err:
            raise ValueError(f"Failed to load Excel file: {err}") from err


def _load_parquet(source: Union[str, Path, bytes, BinaryIO]) -> pl.DataFrame:
    """Load Apache Parquet file or buffer into a Polars DataFrame."""
    buf: Any = io.BytesIO(source) if isinstance(source, bytes) else source
    if hasattr(buf, "seek"):
        buf.seek(0)
    try:
        return pl.read_parquet(buf)
    except Exception as err:
        raise ValueError(f"Failed to load Parquet file: {err}") from err


def _load_json(source: Union[str, Path, bytes, BinaryIO]) -> pl.DataFrame:
    """Load JSON or NDJSON file/buffer into a Polars DataFrame."""
    buf: Any = io.BytesIO(source) if isinstance(source, bytes) else source
    if hasattr(buf, "seek"):
        buf.seek(0)
    try:
        return pl.read_json(buf)
    except Exception:
        if hasattr(buf, "seek"):
            buf.seek(0)
        try:
            return pl.read_ndjson(buf)
        except Exception as err:
            raise ValueError(f"Failed to load JSON file: {err}") from err


def _load_sqlite(
    source: Union[str, Path, sqlite3.Connection, tuple[Any, str]],
) -> pl.DataFrame:
    """Load a table from a SQLite database into a Polars DataFrame."""
    conn: sqlite3.Connection | None = None
    table_name: str | None = None
    close_conn = False

    if isinstance(source, tuple) and len(source) == 2:
        source_db, table_name = source
    else:
        source_db = source

    if isinstance(source_db, sqlite3.Connection):
        conn = source_db
    elif isinstance(source_db, (str, Path)):
        conn = sqlite3.connect(str(source_db))
        close_conn = True
    else:
        raise ValueError("Invalid SQLite source. Expected path or Connection.")

    try:
        if not table_name:
            tables = list_sqlite_tables(conn)
            if not tables:
                raise ValueError("No user tables found in SQLite database.")
            table_name = tables[0]

        safe_table = table_name.replace('"', '""')
        query = f'SELECT * FROM "{safe_table}"'
        return pl.read_database(query=query, connection=conn)
    finally:
        if close_conn and conn is not None:
            conn.close()


def infer_schema(df: pl.DataFrame) -> dict[str, list[str]]:
    """Categorize DataFrame columns into numerical, categorical, and datetime.

    Args:
        df: Input Polars DataFrame.

    Returns:
        dict: Mapping category names to lists of column names.
    """
    categories: dict[str, list[str]] = {
        "numerical": [],
        "categorical": [],
        "datetime": [],
    }

    for col_name, dtype in zip(df.columns, df.dtypes):
        if dtype.is_numeric():
            categories["numerical"].append(col_name)
        elif dtype.is_temporal():
            categories["datetime"].append(col_name)
        else:
            categories["categorical"].append(col_name)

    return categories


def compute_dataframe_checksum(df: pl.DataFrame) -> str:
    """Compute a deterministic SHA-256 checksum (16 hex chars) for a DataFrame."""
    hasher = hashlib.sha256()
    hasher.update(str(df.schema).encode("utf-8"))
    if df.height > 0:
        # Hash deterministic CSV serialization (bounded slice for huge tables)
        sample = df if df.height <= 50_000 else df.head(50_000)
        hasher.update(sample.write_csv().encode("utf-8", errors="replace"))
    hasher.update(f"|shape={df.height}x{df.width}".encode("utf-8"))
    return hasher.hexdigest()[:16].upper()


def profile_dataframe(df: pl.DataFrame) -> dict[str, Any]:
    """Generate a concise data quality profile for a Polars DataFrame."""
    schema_cats = infer_schema(df)
    total_cells = max(df.height * df.width, 1)
    null_counts = {col: int(df[col].null_count()) for col in df.columns}
    total_nulls = sum(null_counts.values())
    duplicate_rows = int(df.height - df.unique().height) if df.height else 0

    col_profiles: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        dtype = series.dtype
        null_ct = null_counts[col]
        n_unique = int(series.n_unique())
        entry: dict[str, Any] = {
            "column": col,
            "dtype": str(dtype),
            "category": (
                "numerical"
                if col in schema_cats["numerical"]
                else ("datetime" if col in schema_cats["datetime"] else "categorical")
            ),
            "null_count": null_ct,
            "null_pct": round(100.0 * null_ct / max(df.height, 1), 2),
            "unique_count": n_unique,
        }
        if dtype.is_numeric() and df.height > 0 and null_ct < df.height:
            clean = series.drop_nulls()
            mean_v = clean.mean()
            med_v = clean.median()
            min_v = clean.min()
            max_v = clean.max()
            std_v = clean.std()
            entry.update(
                {
                    "min": (round(float(min_v), 2) if min_v is not None else None),
                    "median": (round(float(med_v), 2) if med_v is not None else None),
                    "mean": (round(float(mean_v), 2) if mean_v is not None else None),
                    "max": (round(float(max_v), 2) if max_v is not None else None),
                    "std": (round(float(std_v), 2) if std_v is not None else None),
                }
            )
        col_profiles.append(entry)

    return {
        "rows": df.height,
        "columns": df.width,
        "memory_kb": round(df.estimated_size("kb"), 2),
        "total_nulls": total_nulls,
        "null_pct": round(100.0 * total_nulls / total_cells, 2),
        "duplicate_rows": duplicate_rows,
        "completeness_pct": round(100.0 * (1.0 - total_nulls / total_cells), 2),
        "schema_categories": schema_cats,
        "checksum": compute_dataframe_checksum(df),
        "column_profiles": col_profiles,
    }
