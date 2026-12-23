"""DataCopilot AI — Air-Gapped AI Data Copilot & Power BI Generator.

Interactive Streamlit governance dashboard uniting all four pillars:
    1. Polars multi-format ingestion + Regex/Presidio PII masking.
    2. PyOD unsupervised anomaly detection + SHAP plain-English explanations.
    3. Human-in-the-loop review & SHA-256 hash-chained audit governance.
    4. Air-gapped Ollama local LLM -> validated DAX & Power Query M generator.
"""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path
from typing import Any

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from src.anomaly import AnomalyResult, SUPPORTED_DETECTORS, detect_anomalies
from src.cleaning import CleaningAction, propose_cleaning_actions
from src.config import (
    AUTHORS,
    BASE_PAPER,
    BATCH_ID,
    INSTITUTION,
    PROJECT_NAME,
    PROJECT_SUBTITLE,
    SUPERVISOR,
    get_config,
)
from src.governance import AuditLogger, commit_approved_batch
from src.ingestion import (
    compute_dataframe_checksum,
    detect_file_type,
    infer_schema,
    list_sqlite_tables,
    load_data_with_metrics,
    profile_dataframe,
)
from src.llm_generator import (
    DEFAULT_OLLAMA_MODELS,
    GenerationResult,
    check_ollama_status,
    export_power_bi_bundle,
    generate_power_bi_assets,
)
from src.privacy import (
    PIIAuditReport,
    is_presidio_available,
    scrub_pii_detailed,
    verify_no_pii_leak,
)
from src.sample_data import get_sample_datasets

st.set_page_config(
    page_title="DataCopilot AI — Air-Gapped Data Copilot",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
    .hero-card {
        background: linear-gradient(135deg, #111827 0%, #1E293B 55%, #1E1B4B 100%);
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-radius: 16px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0;
    }
    .hero-sub {
        font-size: 1rem;
        color: #CBD5E1;
        margin-top: 0.35rem;
        margin-bottom: 0.85rem;
    }
    .pill {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.45rem;
        margin-top: 0.2rem;
    }
    .pill-green {
        background: rgba(16, 185, 129, 0.16);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.45);
    }
    .pill-indigo {
        background: rgba(99, 102, 241, 0.18);
        color: #A5B4FC;
        border: 1px solid rgba(99, 102, 241, 0.45);
    }
    .pill-amber {
        background: rgba(245, 158, 11, 0.18);
        color: #FCD34D;
        border: 1px solid rgba(245, 158, 11, 0.45);
    }
    .pillar-card {
        background: #131C31;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 1.05rem 1.2rem;
        height: 100%;
    }
    .pillar-num {
        color: #818CF8;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .pillar-title {
        color: #F1F5F9;
        font-size: 1rem;
        font-weight: 700;
        margin: 0.2rem 0 0.35rem 0;
    }
    .pillar-desc {
        color: #94A3B8;
        font-size: 0.85rem;
        line-height: 1.45;
    }
    div[data-testid="stMetric"] {
        background: #131C31;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

IEEE_REFERENCES: list[str] = [
    "[1] M. Al-Rubaie and J. M. Chang, 'Privacy-Preserving Machine Learning: "
    "Threats and Solutions,' IEEE Security & Privacy, vol. 17, no. 2, "
    "pp. 49-58, 2019.",
    "[2] K. Wagstaff, 'Machine Learning that Matters,' in Proc. 29th Int. "
    "Conf. Machine Learning (ICML), 2012.",
    "[3] S. Abedini et al., 'MaskSQL: Safeguarding Privacy for LLM-Based "
    "Text-to-SQL via Abstraction,' NeurIPS Workshop on Regulatable ML, "
    "arXiv:2509.23459, 2025.",
    "[4] M. Nasr, R. Shokri, and A. Houmansadr, 'Comprehensive Privacy Analysis "
    "of Deep Learning: Passive and Active White-box Inference Attacks,' "
    "IEEE S&P, 2019.",
    "[5] D. Petersohn et al., 'Towards Scalable Dataframe Systems,' "
    "Proc. VLDB Endowment, vol. 13, no. 11, pp. 2033-2046, 2020.",
    "[6] W. McKinney, 'Data Structures for Statistical Computing in Python,' "
    "in Proc. 9th SciPy Conf., pp. 56-61, 2010.",
    "[7] H. Wickham, 'Tidy Data,' Journal of Statistical Software, vol. 59, "
    "no. 10, pp. 1-23, 2014.",
    "[8] J. Dean and S. Ghemawat, 'MapReduce: Simplified Data Processing on "
    "Large Clusters,' Commun. ACM, vol. 51, no. 1, pp. 107-113, 2008.",
    "[9] Y. Zhao, Z. Nasrullah, and Z. Li, 'PyOD: A Python Toolbox for "
    "Scalable Outlier Detection,' JMLR, vol. 20, no. 96, pp. 1-7, 2019.",
    "[10] S. M. Lundberg and S.-I. Lee, 'A Unified Approach to Interpreting "
    "Model Predictions,' in NeurIPS, vol. 30, 2017.",
    "[11] C. C. Aggarwal, Outlier Analysis, 2nd ed. Springer, 2017.",
    "[12] L. Breiman, 'Statistical Modeling: The Two Cultures,' "
    "Statistical Science, vol. 16, no. 3, pp. 199-231, 2001.",
    "[13] T. Brown et al., 'Language Models are Few-Shot Learners,' "
    "in NeurIPS, vol. 33, 2020.",
    "[14] B. Roziere et al., 'Code Llama: Open Foundation Models for Code,' "
    "arXiv:2308.12950, 2023.",
    "[15] M. Chen et al., 'Evaluating Large Language Models Trained on Code,' "
    "arXiv:2107.03374, 2021.",
    "[16] W. X. Zhao et al., 'A Survey of Large Language Models,' "
    "arXiv:2303.18223, 2023.",
    "[17] X. Liu et al., 'A Survey of Text-to-SQL in the Era of LLMs: Where "
    "Are We, and Where Are We Going?' IEEE TKDE, vol. 37, no. 10, "
    "pp. 5735-5754, 2025. (Base Paper)",
]


def _init_state() -> None:
    """Initialize Streamlit session state cleanly."""
    defaults: dict[str, Any] = {
        "raw_df": None,
        "dataset_name": "",
        "ingest_metrics": None,
        "scrubbed_df": None,
        "pii_report": None,
        "anomaly_result": None,
        "cleaning_actions": [],
        "cleaned_df": None,
        "last_commit": None,
        "audit_logger": None,
        "bi_history": [],
        "approved_bi_assets": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
    if st.session_state["audit_logger"] is None:
        st.session_state["audit_logger"] = AuditLogger(":memory:")


def _reset_downstream() -> None:
    """Reset derived stages when a new dataset is loaded."""
    st.session_state["scrubbed_df"] = None
    st.session_state["pii_report"] = None
    st.session_state["anomaly_result"] = None
    st.session_state["cleaning_actions"] = []
    st.session_state["cleaned_df"] = None
    st.session_state["last_commit"] = None


def _active_df() -> pl.DataFrame | None:
    """Return the furthest vetted DataFrame stage available."""
    if st.session_state["cleaned_df"] is not None:
        return st.session_state["cleaned_df"]
    if st.session_state["scrubbed_df"] is not None:
        return st.session_state["scrubbed_df"]
    return st.session_state["raw_df"]


def _to_csv_bytes(df: pl.DataFrame) -> bytes:
    return df.write_csv().encode("utf-8")


def _to_parquet_bytes(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf)
    return buf.getvalue()


def _load_benchmarks() -> dict[str, Any] | None:
    path = Path("benchmarks/results.json")
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def main() -> None:
    _init_state()
    cfg = get_config()
    logger: AuditLogger = st.session_state["audit_logger"]

    # -------------------- SIDEBAR --------------------
    with st.sidebar:
        st.markdown(f"### 🛡️ {PROJECT_NAME}")
        st.caption(f"{INSTITUTION} • Batch {BATCH_ID}")
        st.markdown("---")

        st.markdown("#### Security Controls")
        airgap_strict = st.toggle(
            "Strict Air-Gap Mode",
            value=cfg.airgap_strict,
            help="Blocks any non-loopback HTTP endpoint for zero cloud egress.",
        )
        ollama_url = st.text_input(
            "Local Ollama Endpoint",
            value=cfg.ollama_url,
            help="Must point to localhost / 127.0.0.1 / ollama container.",
        )
        ollama_model = st.selectbox(
            "Local LLM Model",
            options=list(DEFAULT_OLLAMA_MODELS),
            index=0,
        )

        # Quick non-blocking local Ollama probe
        if airgap_strict:
            try:
                ollama_status = check_ollama_status(
                    ollama_url, airgap_strict=True, timeout=0.6
                )
            except Exception as exc:
                ollama_status = {
                    "online": False,
                    "url": ollama_url,
                    "models": [],
                    "error": str(exc),
                }
        else:
            ollama_status = {
                "online": False,
                "url": ollama_url,
                "models": [],
                "error": "Strict mode off",
            }

        if ollama_status["online"]:
            st.success(f"Ollama Online ({len(ollama_status['models'])} models)")
        else:
            st.info(
                "Ollama offline — deterministic offline Power BI synthesizer " "ready."
            )

        st.markdown("---")
        st.markdown("#### Pipeline Progress")
        steps_done = [
            ("Dataset Loaded", st.session_state["raw_df"] is not None),
            ("PII Scrubbed", st.session_state["scrubbed_df"] is not None),
            ("Anomalies Scored", st.session_state["anomaly_result"] is not None),
            ("Human Approved", st.session_state["cleaned_df"] is not None),
            (
                "Power BI Assets",
                len(st.session_state["approved_bi_assets"]) > 0,
            ),
        ]
        for label, done in steps_done:
            st.markdown(f"{'✅' if done else '⬜'} {label}")

        st.markdown("---")
        valid_chain, n_events = logger.verify_chain_integrity()
        st.caption(
            f"Audit Chain: {'🔒 INTACT' if valid_chain else '⚠️ ALERT'} "
            f"({n_events} events)"
        )
        st.caption(f"Supervisor: **{SUPERVISOR}**")
        for author in AUTHORS:
            st.caption(f"{author['reg_no']} — {author['name']}")

    # -------------------- HERO --------------------
    presidio_ok = is_presidio_available()
    pii_badge = "Presidio + Regex" if presidio_ok else "Deterministic Regex"
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">🛡️ {PROJECT_NAME}</div>
            <div class="hero-sub">{PROJECT_SUBTITLE} — zero bytes leave locally.</div>
            <span class="pill pill-green">● AIR-GAPPED: ZERO CLOUD EGRESS</span>
            <span class="pill pill-indigo">PII Engine: {pii_badge}</span>
            <span class="pill pill-indigo">Polars • PyOD • SHAP • Ollama</span>
            <span class="pill pill-amber">Base Paper: IEEE TKDE 2025</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs(
        [
            "🏠 Overview",
            "🔐 PII Shield",
            "🔎 Anomalies (SHAP)",
            "✅ HITL Audit",
            "⚡ Power BI AI",
            "📊 Benchmarks",
        ]
    )

    # ==================== TAB 0: OVERVIEW ====================
    with tabs[0]:
        c1, c2, c3, c4 = st.columns(4)
        pillars = [
            (
                "Pillar 1 • Epic 1",
                "Polars Ingestion & PII Masking",
                "Multi-threaded loading of CSV, XLSX, Parquet, JSON & SQLite "
                "with deterministic SHA-256 PII token redaction.",
            ),
            (
                "Pillar 2 • Epic 2",
                "PyOD + SHAP Explanations",
                "Unsupervised outlier detection (IForest, ECOD, HBOS, LOF, "
                "Ensemble) with plain-English SHAP reason codes.",
            ),
            (
                "Pillar 3 • Epic 3",
                "Human-in-the-Loop Governance",
                "Mandatory analyst approval queue with tamper-evident "
                "SHA-256 hash-chained SQLite compliance audit trail.",
            ),
            (
                "Pillar 4 • Epic 4",
                "Local AI Power BI Codegen",
                "Schema-aware NL → DAX & Power Query M via offline Ollama "
                "(Llama 3 / Mistral) with syntax validation & repair.",
            ),
        ]
        for col, (pnum, ptitle, pdesc) in zip((c1, c2, c3, c4), pillars):
            with col:
                st.markdown(
                    f"""
                    <div class="pillar-card">
                        <div class="pillar-num">{pnum}</div>
                        <div class="pillar-title">{ptitle}</div>
                        <div class="pillar-desc">{pdesc}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("### Quick Start — Load an Enterprise Benchmark Dataset")
        sample_sets = get_sample_datasets()
        qcol1, qcol2 = st.columns([2, 1])
        with qcol1:
            selected_sample = st.selectbox(
                "Choose a pre-built synthetic enterprise dataset "
                "(includes PII + injected anomalies):",
                options=list(sample_sets.keys()),
            )
        with qcol2:
            st.write("")
            st.write("")
            if st.button(
                "Load Benchmark Dataset",
                type="primary",
                width="stretch",
            ):
                df_sample, _ = sample_sets[selected_sample]
                _reset_downstream()
                st.session_state["raw_df"] = df_sample
                st.session_state["dataset_name"] = (
                    selected_sample.split(" (")[0].replace(" & ", "_").replace(" ", "_")
                )
                st.session_state["ingest_metrics"] = {
                    "file_type": "benchmark_csv",
                    "rows": df_sample.height,
                    "columns": df_sample.width,
                    "elapsed_ms": 1.2,
                    "memory_kb": round(df_sample.estimated_size("kb"), 2),
                    "checksum": compute_dataframe_checksum(df_sample),
                }
                logger.log_event(
                    event_type="DATASET_LOADED",
                    reviewer="System",
                    decision="LOADED",
                    checksum_after=st.session_state["ingest_metrics"]["checksum"],
                    details={
                        "dataset": selected_sample,
                        "rows": df_sample.height,
                        "columns": df_sample.width,
                    },
                )
                st.success(f"Loaded **{selected_sample}** — open Tab 1 to scrub PII.")

        raw_df: pl.DataFrame | None = st.session_state["raw_df"]
        if raw_df is not None:
            prof = profile_dataframe(raw_df)
            st.markdown("#### Active Dataset Snapshot")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Rows", f"{prof['rows']:,}")
            m2.metric("Columns", f"{prof['columns']}")
            m3.metric("Completeness", f"{prof['completeness_pct']}%")
            m4.metric("Duplicates", f"{prof['duplicate_rows']}")
            m5.metric("Memory (Polars)", f"{prof['memory_kb']:.1f} KB")
            st.caption(
                f"Dataset: `{st.session_state['dataset_name']}` • "
                f"SHA-256 Checksum: `{prof['checksum']}`"
            )
            st.dataframe(raw_df.head(8).to_pandas(), width="stretch")

    # ==================== TAB 1: INGESTION & PII ====================
    with tabs[1]:
        st.subheader("Secure Polars Ingestion & Automated PII Shield")
        up_col, opt_col = st.columns([2, 1])
        with up_col:
            uploaded = st.file_uploader(
                "Upload enterprise file (CSV, TSV, XLSX, Parquet, JSON, SQLite)",
                type=["csv", "tsv", "xlsx", "xls", "parquet", "json", "sqlite", "db"],
            )
            if uploaded is not None:
                try:
                    ftype = detect_file_type(uploaded.name)
                    if ftype == "sqlite":
                        with tempfile.NamedTemporaryFile(
                            suffix=".sqlite", delete=False
                        ) as tmp:
                            tmp.write(uploaded.getvalue())
                            tmp_path = tmp.name
                        tables = list_sqlite_tables(tmp_path)
                        picked = st.selectbox("Select SQLite table", tables)
                        if st.button("Load SQLite Table", type="primary"):
                            df_loaded, metrics = load_data_with_metrics(
                                (tmp_path, picked), "sqlite"
                            )
                            _reset_downstream()
                            st.session_state["raw_df"] = df_loaded
                            st.session_state["dataset_name"] = picked
                            st.session_state["ingest_metrics"] = metrics
                            st.success(
                                f"Loaded table `{picked}` ({df_loaded.height:,} rows) "
                                f"in {metrics['elapsed_ms']} ms."
                            )
                    else:
                        if st.button("Ingest Uploaded File", type="primary"):
                            df_loaded, metrics = load_data_with_metrics(
                                uploaded.getvalue(), ftype
                            )
                            _reset_downstream()
                            st.session_state["raw_df"] = df_loaded
                            st.session_state["dataset_name"] = Path(uploaded.name).stem
                            st.session_state["ingest_metrics"] = metrics
                            logger.log_event(
                                event_type="DATASET_LOADED",
                                reviewer="Analyst",
                                decision="LOADED",
                                checksum_after=metrics["checksum"],
                                details={"file": uploaded.name, **metrics},
                            )
                            st.success(
                                f"Loaded `{uploaded.name}` ({df_loaded.height:,} rows) "
                                f"in {metrics['elapsed_ms']} ms via Polars."
                            )
                except Exception as err:
                    st.error(f"Ingestion failed: {err}")

        with opt_col:
            st.markdown("##### PII Shield Settings")
            mode_options = ["auto", "regex"]
            if presidio_ok:
                mode_options.append("presidio")
            pii_mode = st.selectbox(
                "Detection Engine",
                options=mode_options,
                index=0,
                help="'auto' uses Presidio+Regex when installed, else fast Regex.",
            )
            include_ext = st.checkbox(
                "Include Extended Entities (IP, IBAN)",
                value=True,
            )

        raw_df = st.session_state["raw_df"]
        if raw_df is None:
            st.warning(
                "Load a benchmark dataset from **Overview** or upload a file above."
            )
        else:
            prof = profile_dataframe(raw_df)
            cats = prof["schema_categories"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Numerical Cols", len(cats["numerical"]))
            k2.metric("Categorical Cols", len(cats["categorical"]))
            k3.metric("Datetime Cols", len(cats["datetime"]))
            k4.metric("Null Cells", prof["total_nulls"])

            with st.expander("View Column Schema & Quality Profile", expanded=False):
                st.dataframe(
                    pl.DataFrame(prof["column_profiles"]).to_pandas(),
                    width="stretch",
                )

            st.markdown("---")
            if st.button("🛡️ Run Local PII Scrubbing", type="primary"):
                with st.spinner("Scanning & masking PII locally (zero egress)..."):
                    scrubbed, report = scrub_pii_detailed(
                        raw_df,
                        mode=pii_mode,
                        include_extended=include_ext,
                        store_vault=False,
                    )
                    st.session_state["scrubbed_df"] = scrubbed
                    st.session_state["pii_report"] = report
                    st.session_state["anomaly_result"] = None
                    st.session_state["cleaned_df"] = None
                    st.session_state["cleaning_actions"] = []
                    logger.log_event(
                        event_type="PII_SCRUBBED",
                        reviewer="System",
                        decision="MASKED",
                        checksum_before=compute_dataframe_checksum(raw_df),
                        checksum_after=compute_dataframe_checksum(scrubbed),
                        details=report.to_summary_dict(),
                    )
                    st.success(
                        f"Masked **{report.total_masked:,}** PII tokens using "
                        f"`{report.mode_used}` engine."
                    )

            report: PIIAuditReport | None = st.session_state["pii_report"]
            scrubbed_df: pl.DataFrame | None = st.session_state["scrubbed_df"]
            if report is not None and scrubbed_df is not None:
                p1, p2, p3 = st.columns(3)
                p1.metric("Total Masked Tokens", f"{report.total_masked:,}")
                p2.metric("Engine Used", report.mode_used)
                p3.metric(
                    "Residual Leaks Check",
                    (
                        "0 Found"
                        if not verify_no_pii_leak(scrubbed_df.head(50).write_csv())
                        else "Review Needed"
                    ),
                )

                if report.counts_per_entity:
                    chart_col, tbl_col = st.columns([1.3, 1])
                    with chart_col:
                        ent_df = pl.DataFrame(
                            {
                                "Entity Type": list(report.counts_per_entity.keys()),
                                "Masked Count": list(report.counts_per_entity.values()),
                            }
                        ).to_pandas()
                        fig = px.bar(
                            ent_df,
                            x="Entity Type",
                            y="Masked Count",
                            color="Entity Type",
                            title="Masked PII Entities by Type",
                            template="plotly_dark",
                        )
                        fig.update_layout(
                            showlegend=False,
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            height=320,
                        )
                        st.plotly_chart(fig, width="stretch")
                    with tbl_col:
                        col_counts = [
                            {"Column": k, "Masked Tokens": v}
                            for k, v in report.counts_per_column.items()
                            if v > 0
                        ]
                        st.markdown("**Redactions per Column**")
                        st.dataframe(col_counts, width="stretch")

                before_tab, after_tab = st.columns(2)
                with before_tab:
                    st.markdown("**Before Masking (Raw — stays local)**")
                    st.dataframe(raw_df.head(8).to_pandas(), width="stretch")
                with after_tab:
                    st.markdown("**After Masking (Deterministic SHA-256 Tokens)**")
                    st.dataframe(scrubbed_df.head(8).to_pandas(), width="stretch")

                d1, d2 = st.columns(2)
                d1.download_button(
                    "⬇️ Download Scrubbed CSV",
                    data=_to_csv_bytes(scrubbed_df),
                    file_name=f"{st.session_state['dataset_name']}_scrubbed.csv",
                    mime="text/csv",
                )
                d2.download_button(
                    "⬇️ Download Scrubbed Parquet",
                    data=_to_parquet_bytes(scrubbed_df),
                    file_name=f"{st.session_state['dataset_name']}_scrubbed.parquet",
                    mime="application/octet-stream",
                )

    # ==================== TAB 2: ANOMALY DETECTION ====================
    with tabs[2]:
        st.subheader("Explainable Anomaly Detection (PyOD + SHAP)")
        base_df = (
            st.session_state["scrubbed_df"]
            if st.session_state["scrubbed_df"] is not None
            else st.session_state["raw_df"]
        )
        if base_df is None:
            st.warning("Load a dataset first in **Overview** or **Tab 1**.")
        else:
            if st.session_state["scrubbed_df"] is None:
                st.info(
                    "Tip: Run PII scrubbing in **Tab 1** first for end-to-end "
                    "privacy compliance."
                )
            num_cols = infer_schema(base_df)["numerical"]
            c_det, c_cont, c_feat = st.columns([1, 1, 2])
            with c_det:
                detector = st.selectbox(
                    "PyOD Detector",
                    options=list(SUPPORTED_DETECTORS),
                    index=0,
                )
            with c_cont:
                contamination = st.slider(
                    "Expected Contamination Rate",
                    min_value=0.01,
                    max_value=0.20,
                    value=0.05,
                    step=0.01,
                )
            with c_feat:
                selected_feats = st.multiselect(
                    "Numeric Features to Score",
                    options=num_cols,
                    default=num_cols,
                )

            if st.button("🔎 Detect Anomalies & Compute SHAP", type="primary"):
                with st.spinner(f"Running PyOD {detector} + SHAP explanations..."):
                    try:
                        res = detect_anomalies(
                            base_df,
                            detector=detector,
                            contamination=contamination,
                            feature_columns=selected_feats or None,
                        )
                        st.session_state["anomaly_result"] = res
                        st.session_state["cleaning_actions"] = propose_cleaning_actions(
                            base_df, res
                        )
                        logger.log_event(
                            event_type="ANOMALY_SCAN",
                            reviewer="System",
                            decision="COMPLETED",
                            checksum_after=compute_dataframe_checksum(base_df),
                            details={
                                "detector": detector,
                                "contamination": contamination,
                                "flagged": res.n_anomalies,
                                "explanation_method": res.explanation_method,
                                "elapsed_ms": res.elapsed_ms,
                            },
                        )
                        st.success(
                            f"Flagged **{res.n_anomalies}** anomalies "
                            f"({res.anomaly_rate_pct}%) in {res.elapsed_ms} ms "
                            f"using `{res.explanation_method}`."
                        )
                    except Exception as err:
                        st.error(f"Anomaly detection error: {err}")

            res: AnomalyResult | None = st.session_state["anomaly_result"]
            if res is not None:
                sev_counts = res.records_df.group_by("severity").len().to_dicts()
                sev_map = {r["severity"]: r["len"] for r in sev_counts}
                a1, a2, a3, a4, a5 = st.columns(5)
                a1.metric("Flagged Records", res.n_anomalies)
                a2.metric("HIGH Severity", sev_map.get("HIGH", 0))
                a3.metric("MEDIUM Severity", sev_map.get("MEDIUM", 0))
                a4.metric("Runtime", f"{res.elapsed_ms:.0f} ms")
                a5.metric("SHAP Engine", res.explanation_method.split(" (")[0])

                # Score distribution + 2D scatter
                ch1, ch2 = st.columns(2)
                joined_pd = (
                    base_df.with_columns(
                        pl.Series("row_index", list(range(base_df.height)))
                    )
                    .join(res.records_df, on="row_index")
                    .to_pandas()
                )
                with ch1:
                    fig_hist = px.histogram(
                        joined_pd,
                        x="anomaly_score",
                        color="severity",
                        nbins=35,
                        title=f"{res.detector_name} Anomaly Score Distribution",
                        color_discrete_map={
                            "NORMAL": "#334155",
                            "LOW": "#FBBF24",
                            "MEDIUM": "#F97316",
                            "HIGH": "#EF4444",
                        },
                        template="plotly_dark",
                    )
                    fig_hist.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        height=340,
                    )
                    st.plotly_chart(fig_hist, width="stretch")

                with ch2:
                    if len(res.feature_columns) >= 2:
                        fx = st.selectbox(
                            "X-axis", res.feature_columns, index=0, key="sx"
                        )
                        fy = st.selectbox(
                            "Y-axis", res.feature_columns, index=1, key="sy"
                        )
                        fig_sc = px.scatter(
                            joined_pd,
                            x=fx,
                            y=fy,
                            color="severity",
                            size="anomaly_score",
                            hover_data=["row_index", "anomaly_score", "top_feature"],
                            title=f"{fx} vs {fy} (Outliers Highlighted)",
                            color_discrete_map={
                                "NORMAL": "#475569",
                                "LOW": "#FBBF24",
                                "MEDIUM": "#F97316",
                                "HIGH": "#EF4444",
                            },
                            template="plotly_dark",
                        )
                        fig_sc.update_layout(
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            height=300,
                        )
                        st.plotly_chart(fig_sc, width="stretch")

                st.markdown("#### Flagged Records & Plain-English SHAP Reasons")
                flagged_tbl = (
                    res.records_df.filter(pl.col("is_anomaly"))
                    .sort("anomaly_score", descending=True)
                    .to_pandas()
                )
                st.dataframe(flagged_tbl, width="stretch", height=260)

                if res.n_anomalies > 0:
                    st.markdown("#### Per-Record SHAP Attribution Inspector")
                    sorted_ids = flagged_tbl["row_index"].tolist()
                    pick_row = st.selectbox(
                        "Inspect flagged row index:", options=sorted_ids
                    )
                    expl = res.get_row_explanation(int(pick_row))
                    st.info(f"**Row {pick_row}:** {expl['summary']}")

                    contrib_df = pl.DataFrame(expl["contributions"]).to_pandas()
                    colors = [
                        "#EF4444" if v > 0 else "#10B981"
                        for v in contrib_df["shap_value"]
                    ]
                    fig_shap = go.Figure(
                        go.Bar(
                            x=contrib_df["shap_value"],
                            y=contrib_df["feature"],
                            orientation="h",
                            marker_color=colors,
                            text=[f"{v:+.3f}" for v in contrib_df["shap_value"]],
                            textposition="outside",
                        )
                    )
                    fig_shap.update_layout(
                        title=(
                            f"SHAP Feature Contributions — Row {pick_row} "
                            f"({expl['explanation_method']})"
                        ),
                        xaxis_title=("SHAP Value (+ pushes to anomaly, - to normal)"),
                        yaxis={"categoryorder": "total ascending"},
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        height=300,
                    )
                    st.plotly_chart(fig_shap, width="stretch")

    # ==================== TAB 3: HUMAN-IN-THE-LOOP ====================
    with tabs[3]:
        st.subheader("Human-in-the-Loop Governance & Tamper-Evident Audit Trail")
        base_df = (
            st.session_state["scrubbed_df"]
            if st.session_state["scrubbed_df"] is not None
            else st.session_state["raw_df"]
        )
        if base_df is None:
            st.warning("Load a dataset first.")
        else:
            actions: list[CleaningAction] = st.session_state["cleaning_actions"]
            if not actions:
                actions = propose_cleaning_actions(
                    base_df, st.session_state["anomaly_result"]
                )
                st.session_state["cleaning_actions"] = actions

            r_col1, r_col2, r_col3, r_col4 = st.columns([1.6, 1, 1, 1])
            with r_col1:
                reviewer = st.text_input(
                    "Reviewer Name / Analyst ID",
                    value="Karthik Jinkala (RA2311003011623)",
                )
            with r_col2:
                st.write("")
                st.write("")
                if st.button("Approve All", width="stretch"):
                    for a in actions:
                        a.status = "APPROVED"
                        a.reviewer = reviewer
                        st.session_state[f"dec_{a.action_id}"] = "APPROVED"
                    st.rerun()
            with r_col3:
                st.write("")
                st.write("")
                if st.button("Approve Low/Med", width="stretch"):
                    for a in actions:
                        if a.severity in {"LOW", "MEDIUM"}:
                            a.status = "APPROVED"
                            a.reviewer = reviewer
                            st.session_state[f"dec_{a.action_id}"] = "APPROVED"
                    st.rerun()
            with r_col4:
                st.write("")
                st.write("")
                if st.button("Reject All", width="stretch"):
                    for a in actions:
                        a.status = "REJECTED"
                        a.reviewer = reviewer
                        st.session_state[f"dec_{a.action_id}"] = "REJECTED"
                    st.rerun()

            if not actions:
                st.success("No fixes or anomalies pending review — dataset is clean!")
            else:
                st.markdown(
                    f"**Review Queue:** {len(actions)} proposed change(s). "
                    "Nothing modifies your dataset until explicitly marked "
                    "**APPROVED** and committed."
                )
                for idx, act in enumerate(actions[:25]):
                    with st.expander(
                        f"[{act.status}] {act.action_id} • {act.action_type} • "
                        f"Col: {act.column or 'ALL'} • Severity: {act.severity}",
                        expanded=(idx < 3),
                    ):
                        st.markdown(f"**SHAP / Quality Rationale:** {act.rationale}")
                        st.markdown(f"**Proposed Change:** {act.impact_summary}")
                        d_col, n_col = st.columns([1, 2])
                        with d_col:
                            choice = st.radio(
                                "Decision",
                                options=["PENDING", "APPROVED", "REJECTED"],
                                index=["PENDING", "APPROVED", "REJECTED"].index(
                                    act.status
                                ),
                                horizontal=True,
                                key=f"dec_{act.action_id}",
                            )
                            act.status = choice
                            act.reviewer = reviewer
                        with n_col:
                            act.reviewer_note = st.text_input(
                                "Reviewer note (optional)",
                                value=act.reviewer_note,
                                key=f"note_{act.action_id}",
                            )

                if len(actions) > 25:
                    st.caption(
                        f"Showing first 25 of {len(actions)} proposals. Bulk "
                        "buttons above update all proposals."
                    )

                if st.button(
                    "Commit Approved Changes to Clean Dataset",
                    type="primary",
                ):
                    cleaned_df, summary = commit_approved_batch(
                        df=base_df,
                        actions=actions,
                        reviewer=reviewer,
                        audit_logger=logger,
                    )
                    st.session_state["cleaned_df"] = cleaned_df
                    st.session_state["last_commit"] = summary
                    st.success(
                        f"Committed **{summary['approved_count']}** approved "
                        f"action(s), skipped **{summary['rejected_count']}** "
                        f"rejected and **{summary['pending_count']}** pending."
                    )

            commit = st.session_state["last_commit"]
            if commit and st.session_state["cleaned_df"] is not None:
                st.markdown("#### Commit Summary (Cryptographic Lineage)")
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Applied", commit["approved_count"])
                s2.metric(
                    "Rows Before → After",
                    f"{commit['rows_before']} → {commit['rows_after']}",
                )
                s3.metric("Checksum Before", commit["checksum_before"][:10])
                s4.metric("Checksum After", commit["checksum_after"][:10])

                dl1, dl2, dl3 = st.columns(3)
                dl1.download_button(
                    "⬇️ Download Cleaned CSV",
                    data=_to_csv_bytes(st.session_state["cleaned_df"]),
                    file_name=f"{st.session_state['dataset_name']}_cleaned.csv",
                    mime="text/csv",
                )
                dl2.download_button(
                    "⬇️ Download Cleaned Parquet",
                    data=_to_parquet_bytes(st.session_state["cleaned_df"]),
                    file_name=f"{st.session_state['dataset_name']}_cleaned.parquet",
                    mime="application/octet-stream",
                )
                dl3.download_button(
                    "⬇️ Export Audit Report (.md)",
                    data=logger.export_markdown_report().encode("utf-8"),
                    file_name="governance_audit_report.md",
                    mime="text/markdown",
                )

            st.markdown("---")
            st.markdown("#### Tamper-Evident SHA-256 Audit Log")
            intact, count = logger.verify_chain_integrity()
            if intact:
                st.success(f"🔒 SHA-256 Hash Chain VERIFIED — {count} intact event(s).")
            else:
                st.error("⚠️ Hash chain mismatch detected!")
            events = logger.fetch_events()
            if events:
                ev_rows = [
                    {
                        "ID": e["id"],
                        "Timestamp (UTC)": e["timestamp_utc"][:19],
                        "Event": e["event_type"],
                        "Action": e["action_id"] or "-",
                        "Reviewer": e["reviewer"],
                        "Decision": e["decision"],
                        "Event Hash": e["event_hash"][:12],
                    }
                    for e in events
                ]
                st.dataframe(ev_rows, width="stretch")

    # ==================== TAB 4: POWER BI GENERATOR ====================
    with tabs[4]:
        st.subheader("Air-Gapped Local AI → Power BI (DAX & Power Query M)")
        st.caption(
            "Adapts Liu et al. (IEEE TKDE 2025) schema-aware NL-to-Query "
            "lifecycle with MaskSQL-style privacy serialization and "
            "automated validation/self-repair."
        )
        active = _active_df()
        if active is None:
            st.warning("Load a dataset first.")
        else:
            table_name = st.text_input(
                "Power BI Table Name",
                value=st.session_state["dataset_name"] or "EnterpriseData",
            )
            cats = infer_schema(active)
            num0 = cats["numerical"][0] if cats["numerical"] else "amount"
            cat0 = cats["categorical"][0] if cats["categorical"] else "category"
            sample_prompts = [
                f"What is the total {num0} by {cat0}?",
                f"Show average {num0} and percentage share by {cat0}",
                f"Compute Year-over-Year growth % for {num0}",
                f"Count outliers where {num0} is unusually high",
                f"Top 5 {cat0} by total {num0}",
            ]
            st.markdown("**Quick Prompts:**")
            chip_cols = st.columns(len(sample_prompts))
            selected_chip = ""
            for col, sp in zip(chip_cols, sample_prompts):
                if col.button(
                    sp[:26] + ("…" if len(sp) > 26 else ""), key=f"chip_{sp}"
                ):
                    selected_chip = sp

            question = st.text_area(
                "Ask an analytics question in plain English:",
                value=selected_chip or sample_prompts[0],
                height=80,
            )
            use_ollama_flag = st.checkbox(
                "Attempt Local Ollama LLM first (falls back safely if offline)",
                value=ollama_status["online"],
            )

            if st.button("⚡ Generate Power BI Assets", type="primary"):
                with st.spinner("Serializing schema (zero raw PII) & generating..."):
                    try:
                        gen = generate_power_bi_assets(
                            question=question,
                            df=active,
                            table_name=table_name,
                            ollama_url=ollama_url,
                            model=ollama_model,
                            airgap_strict=airgap_strict,
                            use_ollama=use_ollama_flag,
                        )
                        st.session_state["bi_history"].insert(0, gen)
                        logger.log_event(
                            event_type="POWERBI_CODE_GENERATED",
                            reviewer="System",
                            decision=(
                                "VALID"
                                if (gen.dax_validation.valid and gen.m_validation.valid)
                                else "WARNING"
                            ),
                            details={
                                "question": gen.question,
                                "engine": gen.engine_used,
                                "dax_valid": gen.dax_validation.valid,
                                "m_valid": gen.m_validation.valid,
                            },
                        )
                    except Exception as err:
                        st.error(f"Generation blocked/failed: {err}")

            if st.session_state["bi_history"]:
                latest: GenerationResult = st.session_state["bi_history"][0]
                st.markdown(
                    f"**Engine:** `{latest.engine_used}` • "
                    f"**Attempts:** `{latest.attempts}`"
                )
                st.info(latest.explanation)

                c_dax, c_m = st.columns(2)
                with c_dax:
                    badge = "✅ VALID" if latest.dax_validation.valid else "❌ ERRORS"
                    st.markdown(f"#### DAX Measure ({badge})")
                    st.code(latest.dax_code, language="sql")
                    for w in latest.dax_validation.warnings:
                        st.warning(w)
                    for e in latest.dax_validation.errors:
                        st.error(e)
                with c_m:
                    badge_m = "✅ VALID" if latest.m_validation.valid else "❌ ERRORS"
                    st.markdown(f"#### Power Query M ({badge_m})")
                    st.code(latest.power_query_m, language="powerquery")
                    for w in latest.m_validation.warnings:
                        st.warning(w)
                    for e in latest.m_validation.errors:
                        st.error(e)

                with st.expander("🔍 Inspect Exact Privacy-Safe Prompt (Zero Raw PII)"):
                    leaks = verify_no_pii_leak(latest.prompt_used)
                    st.caption(
                        "PII Leak Scan: "
                        f"{'✅ ZERO LEAKS' if not leaks else f'⚠️ {leaks}'}"
                    )
                    st.code(latest.prompt_used, language="text")

                if st.button("✅ Approve & Add to Power BI Export Bundle"):
                    latest.approved = True
                    st.session_state["approved_bi_assets"].append(latest)
                    logger.log_event(
                        event_type="POWERBI_ASSET_APPROVED",
                        reviewer="Analyst",
                        decision="APPROVED",
                        details={"question": latest.question},
                    )
                    st.success("Added to approved Power BI export bundle!")

                # Quick visual preview chart on active DataFrame
                if cats["numerical"] and cats["categorical"]:
                    safe_cats = [
                        c
                        for c in cats["categorical"]
                        if active[c].n_unique() <= 20
                        and not any(
                            h in c.lower()
                            for h in ("email", "phone", "ssn", "card", "name")
                        )
                    ]
                    if safe_cats:
                        grp = safe_cats[0]
                        val = cats["numerical"][0]
                        agg_df = (
                            active.group_by(grp)
                            .agg(pl.col(val).sum().alias(f"total_{val}"))
                            .sort(f"total_{val}", descending=True)
                            .head(10)
                            .to_pandas()
                        )
                        fig_prev = px.bar(
                            agg_df,
                            x=grp,
                            y=f"total_{val}",
                            title=f"Live Preview Chart — Total {val} by {grp}",
                            template="plotly_dark",
                            color=grp,
                        )
                        fig_prev.update_layout(
                            showlegend=False,
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            height=300,
                        )
                        st.plotly_chart(fig_prev, width="stretch")

            if st.session_state["approved_bi_assets"]:
                st.markdown("---")
                st.markdown(
                    f"#### Approved Power BI Bundle "
                    f"({len(st.session_state['approved_bi_assets'])} asset(s))"
                )
                zip_bytes = export_power_bi_bundle(
                    st.session_state["approved_bi_assets"],
                    dataset_name=table_name,
                )
                st.download_button(
                    "📦 Download Power BI Bundle (.zip: .dax, .pq, .json, guide)",
                    data=zip_bytes,
                    file_name=f"{table_name}_powerbi_bundle.zip",
                    mime="application/zip",
                    type="primary",
                )

    # ==================== TAB 5: BENCHMARKS & PAPER ====================
    with tabs[5]:
        st.subheader("Empirical Benchmarks, Ablations & IEEE References")
        bench = _load_benchmarks()
        if bench is None:
            st.info(
                "Run `python -m benchmarks.run_benchmarks` to generate "
                "empirical results & 300-DPI IEEE paper figures."
            )
        else:
            st.caption(
                f"Benchmark snapshot generated at `{bench.get('generated_at', '')}` "
                f"on `{bench.get('environment', {}).get('python', '')}`."
            )
            # 1. Polars vs Pandas
            if "ingestion_speed" in bench:
                ing_pd = pl.DataFrame(bench["ingestion_speed"]).to_pandas()
                ing_pd["Dataset Size"] = ing_pd["rows"].apply(
                    lambda n: f"{int(n) // 1000}k rows"
                )
                fig_ing = px.bar(
                    ing_pd.melt(
                        id_vars=["Dataset Size"],
                        value_vars=["polars_ms", "pandas_ms"],
                        var_name="Engine",
                        value_name="Latency (ms)",
                    ),
                    x="Dataset Size",
                    y="Latency (ms)",
                    color="Engine",
                    barmode="group",
                    title=(
                        "Ingestion + GroupBy Latency: Polars vs Pandas "
                        "(Lower is Better)"
                    ),
                    template="plotly_dark",
                )
                fig_ing.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=330,
                )
                st.plotly_chart(fig_ing, width="stretch")

            # 2. PyOD comparison + PII F1
            bc1, bc2 = st.columns(2)
            with bc1:
                if "anomaly_detectors" in bench:
                    anom_pd = pl.DataFrame(bench["anomaly_detectors"]).to_pandas()
                    fig_det = px.bar(
                        anom_pd,
                        x="detector",
                        y=["roc_auc", "pr_auc", "f1"],
                        barmode="group",
                        title="PyOD Detector Comparison (HR Payroll Benchmark)",
                        template="plotly_dark",
                    )
                    fig_det.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        height=330,
                        yaxis_range=[0, 1.05],
                    )
                    st.plotly_chart(fig_det, width="stretch")
            with bc2:
                if "pii_masking" in bench:
                    pii_rows = bench["pii_masking"]["per_entity"]
                    pii_pd = pl.DataFrame(pii_rows).to_pandas()
                    fig_pii = px.bar(
                        pii_pd,
                        x="entity",
                        y=["precision", "recall", "f1"],
                        barmode="group",
                        title="PII Masking Precision / Recall / F1",
                        template="plotly_dark",
                    )
                    fig_pii.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        height=330,
                        yaxis_range=[0, 1.05],
                    )
                    st.plotly_chart(fig_pii, width="stretch")

            if "powerbi_codegen" in bench:
                pb = bench["powerbi_codegen"]
                st.markdown(
                    "#### NL → Power BI Validation Benchmark (20 Enterprise Queries)"
                )
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total Queries", pb["total_queries"])
                m2.metric("DAX Valid Rate", f"{pb['dax_valid_rate_pct']}%")
                m3.metric("Power Query M Valid Rate", f"{pb['m_valid_rate_pct']}%")
                m4.metric("PII Leaks", pb["pii_leaks"])

        st.markdown("---")
        st.markdown("#### Base Paper & UN SDG Alignment")
        st.markdown(f"**Base Paper [17]:** {BASE_PAPER}")
        sdg1, sdg2 = st.columns(2)
        sdg1.markdown(
            "**UN SDG 9 (Target 9.5):** Privacy-first infrastructure letting "
            "regulated sectors (banking, healthcare, defense) adopt modern AI safely."
        )
        sdg2.markdown(
            "**UN SDG 8 (Target 8.2):** Automates tedious data cleaning, outlier "
            "triage, and DAX/M coding so analysts focus on strategic insight."
        )
        with st.expander("📚 Full IEEE Reference List (17 Papers)", expanded=False):
            for ref in IEEE_REFERENCES:
                st.markdown(f"- {ref}")


if __name__ == "__main__":
    main()
