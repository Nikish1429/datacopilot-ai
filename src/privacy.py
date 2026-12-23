"""Privacy tier module for zero-cloud-egress PII detection and redaction.

Supports two air-gapped operating modes:
1. ``regex``: Ultra-fast deterministic pattern masking (EMAIL_ADDRESS,
   PHONE_NUMBER, US_SSN, CREDIT_CARD, IP_ADDRESS, IBAN) with optional
   column-name-guided PERSON masking. Zero heavy NLP dependencies.
2. ``presidio`` / ``auto``: Dual-layer masking combining regex precision with
   local Microsoft Presidio + spaCy ``en_core_web_sm`` NER when available,
   gracefully falling back to ``regex`` mode in lightweight environments.

All redacted values follow the deterministic format:
    ``<REDACTED_{ENTITY_TYPE}_{HASH}>``
where ``HASH`` is the first 6 uppercase hex characters of SHA-256.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

import polars as pl

TARGET_ENTITIES: tuple[str, ...] = (
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "US_SSN",
    "CREDIT_CARD",
)

EXTENDED_ENTITIES: tuple[str, ...] = (
    *TARGET_ENTITIES,
    "IP_ADDRESS",
    "IBAN",
)

# Pre-compiled deterministic regex patterns (ordered most-specific first)
REGEX_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "EMAIL_ADDRESS",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "CREDIT_CARD",
        re.compile(r"\b(?:\d[ \-]?){13,18}\d\b"),
    ),
    (
        "US_SSN",
        re.compile(r"\b(?!000|666|9\d{2})\d{3}-\d{2}-\d{4}\b|\b\d{3}-\d{2}-\d{4}\b"),
    ),
    (
        "IBAN",
        re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
    ),
    (
        "IP_ADDRESS",
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}" r"(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
        ),
    ),
    (
        "PHONE_NUMBER",
        re.compile(
            r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?"
            r"(?:\(\d{3}\)|\d{3})[\s.\-]\d{3}[\s.\-]\d{4}(?!\w)"
        ),
    ),
)

_PERSON_COL_HINTS: tuple[str, ...] = (
    "full_name",
    "fullname",
    "customer_name",
    "employee_name",
    "account_holder",
    "contact_name",
    "first_name",
    "last_name",
    "patient_name",
    "client_name",
    "owner_name",
    "person",
    "emp_name",
    "holder",
    "name",
)

_NON_PERSON_COL_HINTS: tuple[str, ...] = (
    "product",
    "item",
    "company",
    "dept",
    "department",
    "city",
    "state",
    "country",
    "region",
    "category",
    "merchant",
    "store",
    "file",
    "table",
    "model",
    "column",
    "project",
    "plan",
)

_COMMON_NON_PERSON_WORDS: frozenset[str] = frozenset(
    {
        "email",
        "phone",
        "pii",
        "ssn",
        "id",
        "no",
        "card",
        "name",
        "date",
        "address",
        "amount",
        "city",
        "state",
        "zip",
        "clean",
        "standard",
        "order",
        "active",
        "pending",
        "salary",
        "bonus",
        "null",
        "unknown",
        "none",
        "n/a",
        "na",
    }
)

_REDACTED_TAG_RE = re.compile(r"<REDACTED_[A-Z_]+_[A-F0-9]{6}>")

# Lazy cache for optional Presidio engines
_PRESIDIO_CACHE: dict[str, Any] = {"initialized": False, "available": False}


@dataclass
class PIIAuditReport:
    """Detailed audit report produced by :func:`scrub_pii_detailed`."""

    counts_per_column: dict[str, int]
    counts_per_entity: dict[str, int]
    column_entity_breakdown: dict[str, dict[str, int]]
    total_masked: int
    mode_used: str
    presidio_available: bool
    token_vault: dict[str, str] = field(default_factory=dict, repr=False)

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize audit metrics without exposing raw vault secrets."""
        return {
            "total_masked": self.total_masked,
            "mode_used": self.mode_used,
            "presidio_available": self.presidio_available,
            "counts_per_column": self.counts_per_column,
            "counts_per_entity": self.counts_per_entity,
            "column_entity_breakdown": self.column_entity_breakdown,
        }


def _compute_hash(raw_text: str) -> str:
    """Return 6-character deterministic uppercase SHA-256 slice."""
    return hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:6].upper()


def _format_tag(entity_type: str, raw_text: str) -> str:
    """Build standardized redaction token."""
    return f"<REDACTED_{entity_type}_{_compute_hash(raw_text)}>"


def _luhn_check(digits: str) -> bool:
    """Verify credit card candidate passes the Luhn checksum."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _is_person_column(col_name: str) -> bool:
    """Heuristic check whether a column header likely holds person names."""
    low = col_name.strip().lower()
    if any(bad in low for bad in _NON_PERSON_COL_HINTS):
        return False
    return any(hint == low or hint in low for hint in _PERSON_COL_HINTS)


def _init_presidio() -> tuple[Any, Any, bool]:
    """Lazily initialize local Microsoft Presidio engines with zero egress."""
    if _PRESIDIO_CACHE["initialized"]:
        return (
            _PRESIDIO_CACHE.get("analyzer"),
            _PRESIDIO_CACHE.get("anonymizer"),
            bool(_PRESIDIO_CACHE["available"]),
        )

    _PRESIDIO_CACHE["initialized"] = True
    try:
        from presidio_analyzer import (
            AnalyzerEngine,
            Pattern,
            PatternRecognizer,
        )
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        from presidio_anonymizer import AnonymizerEngine

        nlp_config: dict[str, Any] = {
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
        }
        provider = NlpEngineProvider(nlp_configuration=nlp_config)
        nlp_engine = provider.create_engine()
        analyzer = AnalyzerEngine(nlp_engine=nlp_engine)
        anonymizer = AnonymizerEngine()

        # Register custom SSN pattern so placeholder/synthetic SSNs are caught
        ssn_pattern = Pattern(
            name="custom_ssn_regex",
            regex=r"\b[0-9]{3}-[0-9]{2}-[0-9]{4}\b",
            score=0.85,
        )
        analyzer.registry.add_recognizer(
            PatternRecognizer(
                supported_entity="US_SSN",
                name="custom_ssn_recognizer",
                patterns=[ssn_pattern],
            )
        )

        _PRESIDIO_CACHE["analyzer"] = analyzer
        _PRESIDIO_CACHE["anonymizer"] = anonymizer
        _PRESIDIO_CACHE["available"] = True
        return analyzer, anonymizer, True
    except Exception:
        _PRESIDIO_CACHE["analyzer"] = None
        _PRESIDIO_CACHE["anonymizer"] = None
        _PRESIDIO_CACHE["available"] = False
        return None, None, False


def is_presidio_available() -> bool:
    """Return True if local Presidio + spaCy model can be loaded offline."""
    _, _, ok = _init_presidio()
    return ok


def _find_regex_spans(
    text: str,
    entities: set[str],
) -> list[tuple[int, int, str]]:
    """Find non-overlapping regex PII spans inside ``text``."""
    candidates: list[tuple[int, int, str]] = []
    for entity_type, pattern in REGEX_PATTERNS:
        if entity_type not in entities:
            continue
        for match in pattern.finditer(text):
            raw = match.group(0)
            if entity_type == "CREDIT_CARD":
                digits = re.sub(r"\D", "", raw)
                # Accept valid Luhn numbers or classic 16-digit dashed/spaced
                if not _luhn_check(digits):
                    continue
            if entity_type == "PHONE_NUMBER":
                digits = re.sub(r"\D", "", raw)
                if len(digits) < 10 or len(digits) > 13:
                    continue
            candidates.append((match.start(), match.end(), entity_type))

    # Deduplicate overlapping spans (prefer earlier start, longer span)
    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    accepted: list[tuple[int, int, str]] = []
    last_end = -1
    for start, end, ent in candidates:
        if start >= last_end:
            accepted.append((start, end, ent))
            last_end = end
    return accepted


def _apply_spans(
    text: str,
    spans: list[tuple[int, int, str]],
    vault: dict[str, str] | None,
) -> tuple[str, dict[str, int]]:
    """Replace sorted non-overlapping spans with deterministic redaction tags."""
    if not spans:
        return text, {}

    counts: dict[str, int] = {}
    parts: list[str] = []
    cursor = 0
    for start, end, ent in sorted(spans, key=lambda item: item[0]):
        if start < cursor:
            continue
        raw = text[start:end]
        tag = _format_tag(ent, raw)
        if vault is not None:
            vault[tag] = raw
        parts.append(text[cursor:start])
        parts.append(tag)
        cursor = end
        counts[ent] = counts.get(ent, 0) + 1
    parts.append(text[cursor:])
    return "".join(parts), counts


def _scrub_single_regex(
    val: str,
    col_name: str,
    entities: set[str],
    vault: dict[str, str] | None,
) -> tuple[str, dict[str, int]]:
    """Fast regex-based redaction with column-hint PERSON masking."""
    if not val or _REDACTED_TAG_RE.fullmatch(val.strip()):
        return val, {}

    spans = _find_regex_spans(val, entities)
    if spans:
        return _apply_spans(val, spans, vault)

    if "PERSON" in entities and _is_person_column(col_name):
        cleaned = val.strip()
        if (
            cleaned
            and cleaned.lower() not in _COMMON_NON_PERSON_WORDS
            and not any(ch.isdigit() for ch in cleaned)
            and re.match(r"^[A-Za-z][A-Za-z.'\- ]{1,60}$", cleaned)
        ):
            tag = _format_tag("PERSON", cleaned)
            if vault is not None:
                vault[tag] = cleaned
            return tag, {"PERSON": 1}

    return val, {}


def _scrub_single_presidio(
    val: str,
    col_name: str,
    analyzer: Any,
    anonymizer: Any,
    entities: list[str],
    vault: dict[str, str] | None,
) -> tuple[str, dict[str, int]]:
    """Dual-layer Presidio + Regex redaction for a single string value."""
    if not val or _REDACTED_TAG_RE.fullmatch(val.strip()):
        return val, {}

    entity_set = set(entities)
    # 1. Start with high-precision regex spans (incl. IP/IBAN if enabled)
    regex_spans = _find_regex_spans(val, entity_set)

    # 2. Run local Presidio analyzer for target entities (e.g., PERSON)
    presidio_entities = [e for e in entities if e in TARGET_ENTITIES]
    results = analyzer.analyze(
        text=val,
        entities=presidio_entities,
        language="en",
        score_threshold=0.3,
    )

    merged_spans: list[tuple[int, int, str]] = list(regex_spans)
    for res in results:
        snippet = val[res.start : res.end]
        if res.entity_type == "PERSON" and (
            snippet.strip().lower() in _COMMON_NON_PERSON_WORDS
            or any(ch.isdigit() for ch in snippet)
        ):
            continue
        if res.entity_type == "CREDIT_CARD":
            digits = re.sub(r"\D", "", snippet)
            if not _luhn_check(digits):
                continue
        # Only add if not overlapping an existing span
        overlaps = any(not (res.end <= s or res.start >= e) for s, e, _ in merged_spans)
        if not overlaps:
            merged_spans.append((res.start, res.end, res.entity_type))

    # 3. Column-hint safety net for bare single-token names in person columns
    if not merged_spans and "PERSON" in entity_set and _is_person_column(col_name):
        cleaned = val.strip()
        if (
            cleaned
            and cleaned.lower() not in _COMMON_NON_PERSON_WORDS
            and not any(ch.isdigit() for ch in cleaned)
            and re.match(r"^[A-Za-z][A-Za-z.'\- ]{1,60}$", cleaned)
        ):
            tag = _format_tag("PERSON", cleaned)
            if vault is not None:
                vault[tag] = cleaned
            return tag, {"PERSON": 1}

    return _apply_spans(val, merged_spans, vault)


def scrub_pii_detailed(
    df: pl.DataFrame,
    mode: str = "auto",
    include_extended: bool = False,
    store_vault: bool = False,
) -> tuple[pl.DataFrame, PIIAuditReport]:
    """Scrub PII from a Polars DataFrame and return a rich audit report.

    Args:
        df: Input Polars DataFrame.
        mode: ``"auto"`` (Presidio if installed else Regex), ``"regex"``,
            or ``"presidio"``.
        include_extended: Also mask ``IP_ADDRESS`` and ``IBAN`` tokens.
        store_vault: Keep an in-memory ``token -> raw`` mapping for
            authorized local review (never written to disk automatically).

    Returns:
        Tuple of ``(scrubbed_df, PIIAuditReport)``.
    """
    req_mode = mode.strip().lower()
    if req_mode not in {"auto", "regex", "presidio"}:
        raise ValueError(
            f"Invalid PII mode '{mode}'. Use 'auto', 'regex', or 'presidio'."
        )

    analyzer = anonymizer = None
    presidio_ok = False
    if req_mode in {"auto", "presidio"}:
        analyzer, anonymizer, presidio_ok = _init_presidio()
        if req_mode == "presidio" and not presidio_ok:
            raise RuntimeError(
                "Presidio mode requested, but presidio_analyzer / "
                "en_core_web_sm is not installed locally."
            )

    active_mode = "presidio+regex" if presidio_ok and req_mode != "regex" else "regex"
    entities = list(EXTENDED_ENTITIES if include_extended else TARGET_ENTITIES)
    entity_set = set(entities)

    vault: dict[str, str] | None = {} if store_vault else None
    counts_per_column: dict[str, int] = {}
    counts_per_entity: dict[str, int] = {}
    column_breakdown: dict[str, dict[str, int]] = {}
    new_columns: list[pl.Series] = []

    for col in df.columns:
        dtype = df[col].dtype
        if dtype in (pl.String, pl.Utf8, pl.Categorical, pl.Enum):
            col_entity_counts: dict[str, int] = {}
            scrubbed_vals: list[Any] = []
            for raw_val in df[col].to_list():
                if not isinstance(raw_val, str) or not raw_val:
                    scrubbed_vals.append(raw_val)
                    continue
                if active_mode == "presidio+regex":
                    new_val, found = _scrub_single_presidio(
                        raw_val, col, analyzer, anonymizer, entities, vault
                    )
                else:
                    new_val, found = _scrub_single_regex(
                        raw_val, col, entity_set, vault
                    )
                scrubbed_vals.append(new_val)
                for ent, cnt in found.items():
                    col_entity_counts[ent] = col_entity_counts.get(ent, 0) + cnt
                    counts_per_entity[ent] = counts_per_entity.get(ent, 0) + cnt

            col_total = sum(col_entity_counts.values())
            counts_per_column[col] = col_total
            column_breakdown[col] = col_entity_counts
            new_columns.append(pl.Series(col, scrubbed_vals, dtype=pl.String))
        else:
            counts_per_column[col] = 0
            column_breakdown[col] = {}
            new_columns.append(df[col])

    scrubbed_df = pl.DataFrame(new_columns) if new_columns else df.clone()
    report = PIIAuditReport(
        counts_per_column=counts_per_column,
        counts_per_entity=counts_per_entity,
        column_entity_breakdown=column_breakdown,
        total_masked=sum(counts_per_column.values()),
        mode_used=active_mode,
        presidio_available=presidio_ok,
        token_vault=vault or {},
    )
    return scrubbed_df, report


def scrub_pii(
    df: pl.DataFrame,
    mode: str = "auto",
    include_extended: bool = False,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Detect PII entities and replace them with hashed redaction tags.

    Args:
        df: Input Polars DataFrame.
        mode: ``"auto"``, ``"regex"``, or ``"presidio"``.
        include_extended: Also scrub IP addresses and IBAN numbers.

    Returns:
        tuple[polars.DataFrame, dict[str, int]]:
            - Scrubbed DataFrame with redacted PII values.
            - Audit summary dict mapping column name -> masked entity count.
    """
    scrubbed_df, report = scrub_pii_detailed(
        df,
        mode=mode,
        include_extended=include_extended,
        store_vault=False,
    )
    return scrubbed_df, report.counts_per_column


def verify_no_pii_leak(text: str) -> list[str]:
    """Scan an outgoing prompt string and return any leaked PII entity types."""
    if not text:
        return []
    spans = _find_regex_spans(text, set(EXTENDED_ENTITIES))
    return sorted({ent for _, _, ent in spans})
