"""Local LLM Power BI generator (DAX & Power Query M).

Implements the LLM-driven natural-language-to-query lifecycle surveyed by
Liu et al. (IEEE TKDE, 2025):
    1. Privacy-safe schema serialization (no raw PII values — MaskSQL style).
    2. Schema-aware few-shot prompting tailored to DAX & Power Query M.
    3. Strictly air-gapped local Ollama execution (loopback/internal hosts).
    4. Automated static syntax & schema validation with self-repair retries.
    5. Deterministic offline rule-based synthesizer fallback when Ollama is
       unavailable, ensuring verifiable output in CI and CPU-only demos.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from typing import Any

import polars as pl
import requests

from src.config import assert_airgapped_url
from src.ingestion import infer_schema
from src.privacy import verify_no_pii_leak

DEFAULT_OLLAMA_MODELS: tuple[str, ...] = (
    "llama3",
    "llama3.1",
    "mistral",
    "codellama",
    "qwen2.5-coder",
)

KNOWN_DAX_FUNCTIONS: frozenset[str] = frozenset(
    {
        "SUM",
        "SUMX",
        "AVERAGE",
        "AVERAGEX",
        "COUNT",
        "COUNTA",
        "COUNTROWS",
        "DISTINCTCOUNT",
        "MIN",
        "MINX",
        "MAX",
        "MAXX",
        "CALCULATE",
        "FILTER",
        "ALL",
        "ALLEXCEPT",
        "VALUES",
        "DISTINCT",
        "DIVIDE",
        "IF",
        "IFERROR",
        "SWITCH",
        "AND",
        "OR",
        "NOT",
        "BLANK",
        "ISBLANK",
        "TOTALYTD",
        "TOTALQTD",
        "TOTALMTD",
        "SAMEPERIODLASTYEAR",
        "DATEADD",
        "DATESYTD",
        "DATEDIFF",
        "YEAR",
        "MONTH",
        "DAY",
        "FORMAT",
        "RANKX",
        "TOPN",
        "SUMMARIZE",
        "ADDCOLUMNS",
        "SELECTEDVALUE",
        "VAR",
        "RETURN",
        "TRUE",
        "FALSE",
        "PERCENTILEX.INC",
        "MEDIAN",
        "STDEV.S",
        "COALESCE",
    }
)


@dataclass
class ValidationReport:
    """Result of static syntax and schema validation on generated BI code."""

    valid: bool
    language: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    referenced_columns: list[str] = field(default_factory=list)
    pii_leaks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "language": self.language,
            "errors": self.errors,
            "warnings": self.warnings,
            "referenced_columns": self.referenced_columns,
            "pii_leaks": self.pii_leaks,
        }


@dataclass
class GenerationResult:
    """Structured output of a natural-language-to-Power-BI generation."""

    question: str
    table_name: str
    dax_code: str
    power_query_m: str
    explanation: str
    prompt_used: str
    engine_used: str
    attempts: int
    dax_validation: ValidationReport
    m_validation: ValidationReport
    approved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "table_name": self.table_name,
            "dax_code": self.dax_code,
            "power_query_m": self.power_query_m,
            "explanation": self.explanation,
            "engine_used": self.engine_used,
            "attempts": self.attempts,
            "dax_validation": self.dax_validation.to_dict(),
            "m_validation": self.m_validation.to_dict(),
            "approved": self.approved,
        }


def serialize_schema(
    df: pl.DataFrame,
    table_name: str = "EnterpriseData",
    include_safe_categories: bool = True,
) -> str:
    """Serialize DataFrame schema into a PII-free prompt block.

    Follows MaskSQL (Abedini et al., 2025) & Liu et al. (2025): sends only
    column names, logical types, and low-cardinality non-PII labels — never
    raw enterprise rows or unmasked PII values.
    """
    cats = infer_schema(df)
    lines = [
        f"Table Name: '{table_name}'",
        f"Row Count: {df.height}",
        "Columns:",
    ]
    for col, dtype in zip(df.columns, df.dtypes):
        role = (
            "numerical"
            if col in cats["numerical"]
            else "datetime" if col in cats["datetime"] else "categorical"
        )
        line = f"  - {col} ({dtype}, role={role})"
        if (
            include_safe_categories
            and role == "categorical"
            and df.height > 0
            and df[col].n_unique() <= 8
        ):
            vals = [
                str(v)
                for v in df[col].drop_nulls().unique().head(6).to_list()
                if "<REDACTED_" not in str(v)
            ]
            # Never include values that look like PII
            safe_vals = [v for v in vals if not verify_no_pii_leak(v)]
            if safe_vals:
                line += f" | values: {', '.join(safe_vals)}"
        lines.append(line)
    return "\n".join(lines)


def build_prompt(
    question: str,
    df: pl.DataFrame,
    table_name: str = "EnterpriseData",
    error_feedback: str = "",
) -> str:
    """Build a schema-aware few-shot prompt for local Ollama inference."""
    schema_block = serialize_schema(df, table_name=table_name)
    prompt = (
        "You are an expert Microsoft Power BI architect running offline.\n"
        "Translate the user's English analytics question into:\n"
        "1. A valid DAX measure (prefer DIVIDE() to avoid divide-by-zero).\n"
        "2. A valid Power Query M script (starting with 'let' and ending with "
        "'in').\n"
        "Use ONLY columns listed in the schema below. Return STRICT JSON with "
        'keys: "dax", "power_query_m", "explanation".\n\n'
        f"Schema:\n{schema_block}\n\n"
        "Example Output Format:\n"
        "{\n"
        '  "dax": "Total Amount = SUM(\'Sales\'[amount])",\n'
        '  "power_query_m": "let\\n  Source = Excel.CurrentWorkbook(){[Name='
        '\\"Sales\\"]}[Content],\\n  Result = Table.Group(Source, '
        '{\\"region\\"}, {{\\"Total\\", each List.Sum([amount]), type number}}'
        ')\\nin\\n  Result",\n'
        '  "explanation": "Sums the amount column and groups by region."\n'
        "}\n\n"
        f"User Question: {question}\n"
    )
    if error_feedback:
        prompt += (
            "\nPrevious attempt failed validation. Fix ALL errors below:\n"
            f"{error_feedback}\n"
        )
    return prompt


def check_ollama_status(
    base_url: str = "http://127.0.0.1:11434",
    airgap_strict: bool = True,
    timeout: float = 1.5,
) -> dict[str, Any]:
    """Probe a local Ollama daemon without ever contacting external hosts."""
    safe_url = assert_airgapped_url(base_url, airgap_strict=airgap_strict)
    try:
        resp = requests.get(f"{safe_url}/api/tags", timeout=timeout)
        if resp.status_code == 200:
            payload = resp.json()
            models = [m.get("name", "") for m in payload.get("models", [])]
            return {
                "online": True,
                "url": safe_url,
                "models": [m for m in models if m],
                "error": "",
            }
        return {
            "online": False,
            "url": safe_url,
            "models": [],
            "error": f"HTTP {resp.status_code}",
        }
    except Exception as err:
        return {
            "online": False,
            "url": safe_url,
            "models": [],
            "error": str(err),
        }


def _check_balanced_delimiters(code: str) -> list[str]:
    """Verify (), [], and {} are balanced outside string literals."""
    errors: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    in_str = False
    i = 0
    while i < len(code):
        ch = code[i]
        if ch == '"':
            if in_str and i + 1 < len(code) and code[i + 1] == '"':
                i += 2
                continue
            in_str = not in_str
        elif not in_str:
            if ch in "([{":
                stack.append(ch)
            elif ch in ")]}":
                if not stack or stack[-1] != pairs[ch]:
                    errors.append(f"Unbalanced delimiter '{ch}'.")
                    return errors
                stack.pop()
        i += 1
    if in_str:
        errors.append("Unterminated double-quoted string literal.")
    if stack:
        errors.append(f"Unclosed delimiter(s): {''.join(stack)}.")
    return errors


def validate_dax(
    dax_code: str,
    df: pl.DataFrame,
    table_name: str = "EnterpriseData",
) -> ValidationReport:
    """Validate generated DAX syntax, schema references, and PII safety."""
    errors: list[str] = []
    warnings: list[str] = []
    code = (dax_code or "").strip()
    if not code:
        return ValidationReport(False, "DAX", errors=["Empty DAX expression."])

    if "=" not in code:
        errors.append("DAX measure should follow 'Measure Name = <expression>'.")

    errors.extend(_check_balanced_delimiters(code))

    # Extract [Column] references and verify they exist in the schema
    col_refs = re.findall(r"\[([^\[\]]+)\]", code)
    known_cols = set(df.columns)
    valid_refs: list[str] = []
    for ref in col_refs:
        if ref in known_cols:
            valid_refs.append(ref)
        else:
            # Skip Power BI measure self-references like [Total Revenue]
            if ref in code.split("=")[0]:
                continue
            warnings.append(
                f"Bracketed reference '[{ref}]' not found in table columns "
                "(ensure it is an existing measure or column)."
            )

    # Check function tokens look valid
    fn_calls = re.findall(r"\b([A-Z][A-Z0-9_.]+)\s*\(", code)
    unknown_fns = [
        fn
        for fn in fn_calls
        if fn not in KNOWN_DAX_FUNCTIONS and not fn.startswith("VAR")
    ]
    if unknown_fns:
        warnings.append(
            f"Unrecognized DAX function(s): {', '.join(sorted(set(unknown_fns)))}"
        )

    if "/" in code and "DIVIDE(" not in code.upper():
        warnings.append(
            "Consider using DIVIDE(numerator, denominator) to guard against "
            "division by zero."
        )

    if table_name and "'" in code:
        table_refs = re.findall(r"'([^']+)'\[", code)
        for tref in table_refs:
            if tref != table_name:
                warnings.append(
                    f"Table reference '{tref}' differs from active table "
                    f"'{table_name}'."
                )

    pii_leaks = verify_no_pii_leak(code)
    if pii_leaks:
        errors.append(f"Potential PII leak in DAX code: {pii_leaks}")

    return ValidationReport(
        valid=len(errors) == 0,
        language="DAX",
        errors=errors,
        warnings=warnings,
        referenced_columns=sorted(set(valid_refs)),
        pii_leaks=pii_leaks,
    )


def validate_power_query_m(
    m_code: str,
    df: pl.DataFrame,
) -> ValidationReport:
    """Validate generated Power Query M script syntax and PII safety."""
    errors: list[str] = []
    warnings: list[str] = []
    code = (m_code or "").strip()
    if not code:
        return ValidationReport(
            False, "Power Query M", errors=["Empty Power Query M script."]
        )

    if not re.search(r"\blet\b", code):
        errors.append("Power Query M script must contain a 'let' block.")
    if not re.search(r"\bin\b", code):
        errors.append("Power Query M script must contain an 'in' expression.")
    if "let" in code and "in" in code and code.find("let") > code.rfind("in"):
        errors.append("'let' block must appear before final 'in' clause.")

    errors.extend(_check_balanced_delimiters(code))

    # Verify referenced [col] fields
    col_refs = re.findall(r"\[([A-Za-z_][A-Za-z0-9_ ]*)\]", code)
    known_cols = set(df.columns)
    valid_refs = [ref for ref in col_refs if ref in known_cols]

    if "Source" not in code:
        warnings.append("Script does not define a standard 'Source' step.")

    pii_leaks = verify_no_pii_leak(code)
    if pii_leaks:
        errors.append(f"Potential PII leak in M script: {pii_leaks}")

    return ValidationReport(
        valid=len(errors) == 0,
        language="Power Query M",
        errors=errors,
        warnings=warnings,
        referenced_columns=sorted(set(valid_refs)),
        pii_leaks=pii_leaks,
    )


def _match_column(
    question_low: str,
    candidates: list[str],
    default: str | None = None,
) -> str | None:
    """Pick the best-matching column name referenced in an English query."""
    # Exact or space-normalized substring match (longest first)
    for col in sorted(candidates, key=len, reverse=True):
        col_low = col.lower()
        if col_low in question_low or col_low.replace("_", " ") in question_low:
            return col
    # Token overlap fallback
    q_tokens = set(re.findall(r"[a-z]+", question_low))
    best_col = None
    best_score = 0
    for col in candidates:
        c_tokens = set(re.findall(r"[a-z]+", col.lower()))
        score = len(q_tokens & c_tokens)
        if score > best_score:
            best_score = score
            best_col = col
    if best_col:
        return best_col
    # Synonym hints
    synonyms = {
        "pay": ["salary", "amount", "revenue", "price"],
        "earn": ["salary", "revenue", "bonus", "amount"],
        "income": ["salary", "revenue", "amount"],
        "sales": ["revenue", "amount", "quantity", "price"],
        "spend": ["amount", "cost", "revenue", "shipping_cost"],
        "total": ["revenue", "salary", "amount", "bonus", "quantity"],
        "cost": ["shipping_cost", "amount", "unit_price", "salary"],
        "team": ["department", "sales_channel", "category"],
        "branch": ["region", "country", "department"],
        "location": ["region", "country", "city"],
        "date": ["order_date", "hire_date", "timestamp", "created_at"],
    }
    for key, opts in synonyms.items():
        if key in question_low:
            for opt in opts:
                if opt in candidates:
                    return opt
    return default


def _deterministic_synthesize(
    question: str,
    df: pl.DataFrame,
    table_name: str,
) -> tuple[str, str, str]:
    """Schema-aware offline NL -> DAX + Power Query M compiler."""
    q_low = question.strip().lower()
    cats = infer_schema(df)
    num_cols = cats["numerical"]
    cat_cols = [
        c
        for c in cats["categorical"]
        if not any(
            h in c.lower() for h in ("email", "phone", "ssn", "card", "iban", "ip")
        )
    ]
    group_candidates = [
        c for c in cat_cols if not c.lower().endswith("_id")
    ] or cat_cols
    dt_cols = cats["datetime"]

    # Pick numeric measure column
    measure_col = _match_column(
        q_low, num_cols, default=num_cols[0] if num_cols else None
    )
    # Pick grouping/category column (prefer non-ID dimensions)
    group_col = _match_column(
        q_low,
        group_candidates,
        default=group_candidates[0] if group_candidates else None,
    )
    date_col = _match_column(q_low, dt_cols, default=dt_cols[0] if dt_cols else None)

    pretty_col = (measure_col or "Records").replace("_", " ").title()

    # Determine aggregation intent
    if any(k in q_low for k in ("average", "avg", "mean")):
        agg_fn, m_agg, agg_label = "AVERAGE", "List.Average", "Average"
    elif any(k in q_low for k in ("median", "typical")):
        agg_fn, m_agg, agg_label = "MEDIAN", "List.Median", "Median"
    elif any(k in q_low for k in ("maximum", "max", "highest", "peak")):
        agg_fn, m_agg, agg_label = "MAX", "List.Max", "Max"
    elif any(k in q_low for k in ("minimum", "min", "lowest")):
        agg_fn, m_agg, agg_label = "MIN", "List.Min", "Min"
    elif any(k in q_low for k in ("distinct", "unique count")):
        agg_fn, m_agg, agg_label = (
            "DISTINCTCOUNT",
            "List.Count",
            "Distinct",
        )
    elif any(k in q_low for k in ("how many", "count", "number of")):
        agg_fn, m_agg, agg_label = "COUNTROWS", "List.Count", "Count"
    else:
        agg_fn, m_agg, agg_label = "SUM", "List.Sum", "Total"

    # Check specialized DAX patterns
    if not measure_col or agg_fn == "COUNTROWS":
        dax_code = f"Total Records = COUNTROWS('{table_name}')"
        explanation = f"Counts the total number of records in '{table_name}'."
    elif "ytd" in q_low or "year to date" in q_low:
        if date_col:
            dax_code = (
                f"{pretty_col} YTD = TOTALYTD(\n"
                f"    SUM('{table_name}'[{measure_col}]),\n"
                f"    '{table_name}'[{date_col}]\n"
                ")"
            )
            explanation = (
                f"Computes year-to-date running total of [{measure_col}] "
                f"over [{date_col}]."
            )
        else:
            dax_code = f"{agg_label} {pretty_col} = SUM('{table_name}'[{measure_col}])"
            explanation = (
                f"No datetime column found for YTD; returns total " f"[{measure_col}]."
            )
    elif (
        any(k in q_low for k in ("yoy", "year over year", "year-over-year", "growth"))
        and date_col
    ):
        dax_code = (
            f"{pretty_col} YoY Growth % =\n"
            f"VAR CurrentVal = SUM('{table_name}'[{measure_col}])\n"
            f"VAR PriorVal = CALCULATE(\n"
            f"    SUM('{table_name}'[{measure_col}]),\n"
            f"    SAMEPERIODLASTYEAR('{table_name}'[{date_col}])\n"
            ")\n"
            "RETURN\n"
            "    DIVIDE(CurrentVal - PriorVal, PriorVal, BLANK())"
        )
        explanation = (
            f"Computes Year-over-Year growth percentage for [{measure_col}] "
            f"using [{date_col}] and safe DIVIDE()."
        )
    elif any(k in q_low for k in ("share", "percent", "percentage", "%", "ratio")):
        if group_col:
            dax_code = (
                f"{pretty_col} Share % = DIVIDE(\n"
                f"    SUM('{table_name}'[{measure_col}]),\n"
                f"    CALCULATE(SUM('{table_name}'[{measure_col}]), "
                f"ALL('{table_name}'[{group_col}])),\n"
                "    0\n"
                ")"
            )
            explanation = (
                f"Calculates each [{group_col}] share of total [{measure_col}] "
                "safely using DIVIDE()."
            )
        else:
            dax_code = (
                f"{pretty_col} Share % = DIVIDE(\n"
                f"    SUM('{table_name}'[{measure_col}]),\n"
                f"    CALCULATE(SUM('{table_name}'[{measure_col}]), "
                f"ALL('{table_name}')),\n"
                "    0\n"
                ")"
            )
            explanation = (
                f"Calculates percentage share of [{measure_col}] safely with "
                "DIVIDE()."
            )
    elif any(k in q_low for k in ("outlier", "anomal", "flagged", "unusual")):
        dax_code = (
            f"High {pretty_col} Outliers =\n"
            f"VAR MedianVal = MEDIAN('{table_name}'[{measure_col}])\n"
            "RETURN\n"
            "    COUNTROWS(\n"
            f"        FILTER('{table_name}', "
            f"'{table_name}'[{measure_col}] > MedianVal * 3)\n"
            "    )"
        )
        explanation = f"Counts rows where [{measure_col}] exceeds 3x the median value."
    elif any(k in q_low for k in ("top ", "best ", "leading")) and group_col:
        top_n_match = re.search(r"top\s+(\d+)", q_low)
        top_n = int(top_n_match.group(1)) if top_n_match else 5
        dax_code = (
            f"Top {top_n} {pretty_col} =\n"
            "CALCULATE(\n"
            f"    {agg_fn}('{table_name}'[{measure_col}]),\n"
            f"    TOPN({top_n}, VALUES('{table_name}'[{group_col}]), "
            f"{agg_fn}('{table_name}'[{measure_col}]), DESC)\n"
            ")"
        )
        explanation = (
            f"Returns {agg_label.lower()} [{measure_col}] across the top "
            f"{top_n} [{group_col}] values."
        )
    else:
        target_col = (
            group_col if agg_fn == "DISTINCTCOUNT" and group_col else measure_col
        )
        target_pretty = (target_col or "Value").replace("_", " ").title()
        dax_code = (
            f"{agg_label} {target_pretty} = " f"{agg_fn}('{table_name}'[{target_col}])"
        )
        explanation = (
            f"Computes {agg_label.lower()} of [{target_col}] in "
            f"'{table_name}'"
            + (f", ready to slice by [{group_col}]." if group_col else ".")
        )

    # Build clean Power Query M transformation script
    if group_col and measure_col:
        m_code = (
            "let\n"
            f'    Source = Excel.CurrentWorkbook(){{[Name="{table_name}"]}}'
            "[Content],\n"
            '    #"Trimmed Clean" = Table.TransformColumns(Source, {}, '
            "Text.Trim),\n"
            f'    #"Grouped Summary" = Table.Group(\n'
            f'        #"Trimmed Clean",\n'
            f'        {{"{group_col}"}},\n'
            f'        {{{{"{agg_label} {pretty_col}", '
            f"each {m_agg}(List.RemoveNulls([{measure_col}])), type number}}}}\n"
            "    ),\n"
            f'    #"Sorted Rows" = Table.Sort(\n'
            f'        #"Grouped Summary",\n'
            f'        {{{{"{agg_label} {pretty_col}", Order.Descending}}}}\n'
            "    )\n"
            "in\n"
            '    #"Sorted Rows"'
        )
    else:
        m_code = (
            "let\n"
            f'    Source = Excel.CurrentWorkbook(){{[Name="{table_name}"]}}'
            "[Content],\n"
            '    #"Removed Duplicates" = Table.Distinct(Source),\n'
            f'    #"Row Count" = Table.RowCount(#"Removed Duplicates")\n'
            "in\n"
            '    #"Row Count"'
        )

    return dax_code, m_code, explanation


def _parse_llm_json(raw_text: str) -> dict[str, str]:
    """Extract JSON payload from an LLM response (handling markdown fences)."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    data = json.loads(cleaned)
    return {
        "dax": str(data.get("dax", "")).strip(),
        "power_query_m": str(data.get("power_query_m", "")).strip(),
        "explanation": str(data.get("explanation", "")).strip(),
    }


def _call_ollama(
    prompt: str,
    model: str,
    base_url: str,
    airgap_strict: bool,
    timeout: float = 45.0,
) -> str:
    """Send a strictly local inference request to the Ollama HTTP daemon."""
    safe_url = assert_airgapped_url(base_url, airgap_strict=airgap_strict)
    resp = requests.post(
        f"{safe_url}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return str(resp.json().get("response", ""))


def generate_power_bi_assets(
    question: str,
    df: pl.DataFrame,
    table_name: str = "EnterpriseData",
    ollama_url: str = "http://127.0.0.1:11434",
    model: str = "llama3",
    airgap_strict: bool = True,
    max_retries: int = 2,
    use_ollama: bool = True,
) -> GenerationResult:
    """Translate an English analytics prompt into validated DAX & Power Query M.

    Enforces the air-gap URL guard and automatically validates & retries when
    using local Ollama. Falls back transparently to the deterministic offline
    synthesizer if Ollama is unreachable.
    """
    if not question or not question.strip():
        raise ValueError("Analytics question cannot be empty.")

    # Always validate URL before any network probe
    safe_url = assert_airgapped_url(ollama_url, airgap_strict=airgap_strict)

    prompt = build_prompt(question, df, table_name=table_name)
    attempts = 0
    engine_used = "Deterministic Offline Synthesizer"
    dax_code = ""
    m_code = ""
    explanation = ""
    dax_val = ValidationReport(False, "DAX")
    m_val = ValidationReport(False, "Power Query M")

    if use_ollama:
        feedback = ""
        for attempt in range(1, max_retries + 1):
            attempts = attempt
            cur_prompt = build_prompt(
                question, df, table_name=table_name, error_feedback=feedback
            )
            try:
                raw = _call_ollama(
                    cur_prompt,
                    model=model,
                    base_url=safe_url,
                    airgap_strict=airgap_strict,
                )
                parsed = _parse_llm_json(raw)
                dax_code = parsed["dax"]
                m_code = parsed["power_query_m"]
                explanation = parsed["explanation"]
                dax_val = validate_dax(dax_code, df, table_name=table_name)
                m_val = validate_power_query_m(m_code, df)
                engine_used = f"Ollama Local LLM ({model})"
                prompt = cur_prompt
                if dax_val.valid and m_val.valid:
                    break
                all_errs = [*dax_val.errors, *m_val.errors]
                feedback = "\n".join(f"- {e}" for e in all_errs)
            except Exception:
                # Ollama unavailable — break immediately to fallback
                break

    if not dax_code or not m_code or not (dax_val.valid and m_val.valid):
        if engine_used.startswith("Ollama"):
            engine_used = (
                f"Deterministic Offline Synthesizer (fallback after {model} "
                "validation error)"
            )
        attempts = max(attempts, 1)
        dax_code, m_code, explanation = _deterministic_synthesize(
            question, df, table_name
        )
        dax_val = validate_dax(dax_code, df, table_name=table_name)
        m_val = validate_power_query_m(m_code, df)

    return GenerationResult(
        question=question.strip(),
        table_name=table_name,
        dax_code=dax_code,
        power_query_m=m_code,
        explanation=explanation,
        prompt_used=prompt,
        engine_used=engine_used,
        attempts=attempts,
        dax_validation=dax_val,
        m_validation=m_val,
    )


def export_power_bi_bundle(
    results: list[GenerationResult],
    dataset_name: str = "EnterpriseData",
) -> bytes:
    """Package approved DAX measures, Power Query M scripts & guide as a ZIP."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        dax_parts = [f"// DataCopilot AI — Approved DAX Measures ({dataset_name})\n"]
        m_parts = [f"// DataCopilot AI — Power Query M Scripts ({dataset_name})\n"]
        spec_items = []
        for idx, res in enumerate(results, start=1):
            dax_parts.append(
                f"// Q{idx}: {res.question}\n// Engine: {res.engine_used}\n"
                f"{res.dax_code}\n"
            )
            m_parts.append(
                f"// Q{idx}: {res.question}\n// Engine: {res.engine_used}\n"
                f"{res.power_query_m}\n"
            )
            spec_items.append(res.to_dict())

        zf.writestr("measures.dax", "\n".join(dax_parts))
        zf.writestr("queries.pq", "\n".join(m_parts))
        zf.writestr(
            "model_spec.json",
            json.dumps({"dataset": dataset_name, "assets": spec_items}, indent=2),
        )
        guide = (
            "# Importing into Power BI Desktop\n\n"
            "1. Open Power BI Desktop and load your scrubbed CSV/XLSX.\n"
            "2. **Power Query M**: Home -> Transform Data -> New Source -> "
            "Blank Query -> Advanced Editor -> paste from `queries.pq`.\n"
            "3. **DAX Measures**: Modeling -> New Measure -> paste each measure "
            "from `measures.dax`.\n"
            "4. Verify lineage against `model_spec.json`.\n"
        )
        zf.writestr("POWERBI_IMPORT_GUIDE.md", guide)
    return buf.getvalue()
