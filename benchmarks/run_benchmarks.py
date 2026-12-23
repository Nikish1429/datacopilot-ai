"""Run reproducible benchmarks for DataCopilot AI and export IEEE figures.

Measures:
    1. Polars vs Pandas CSV ingestion + aggregation latency across dataset sizes.
    2. PII masking precision, recall, F1, and throughput per entity type.
    3. PyOD anomaly detector comparison (IForest, ECOD, HBOS, LOF, Ensemble):
       ROC-AUC, PR-AUC, F1, Precision@K, and latency.
    4. NL -> DAX & Power Query M validation pass rate & PII-leak rate across
       a 20-query enterprise evaluation suite.
"""

from __future__ import annotations

import datetime
import json
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from src.anomaly import SUPPORTED_DETECTORS, detect_anomalies  # noqa: E402
from src.llm_generator import generate_power_bi_assets  # noqa: E402
from src.privacy import scrub_pii_detailed  # noqa: E402
from src.sample_data import (  # noqa: E402
    generate_banking_dataset,
    generate_hr_payroll_dataset,
    generate_retail_sales_dataset,
    save_benchmark_datasets,
)

FIG_DIR = Path("paper/figures")
RESULTS_PATH = Path("benchmarks/results.json")


def _bench_ingestion() -> list[dict[str, Any]]:
    """Compare Polars vs Pandas CSV read + GroupBy latency."""
    sizes = [10_000, 50_000, 100_000, 250_000]
    rng = np.random.default_rng(42)
    depts = np.array(["Engineering", "Finance", "Sales", "Ops", "HR"])
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for n in sizes:
            csv_path = Path(tmpdir) / f"bench_{n}.csv"
            tmp_df = pl.DataFrame(
                {
                    "id": np.arange(n),
                    "department": rng.choice(depts, size=n),
                    "salary": rng.normal(75000, 15000, size=n).round(2),
                    "bonus": rng.uniform(1000, 20000, size=n).round(2),
                }
            )
            tmp_df.write_csv(csv_path)

            # Warmup once for first size
            if n == sizes[0]:
                pl.read_csv(csv_path).group_by("department").agg(
                    pl.col("salary").mean()
                )
                pd.read_csv(csv_path).groupby("department")["salary"].mean()

            # Polars timing (avg of 3 runs)
            pl_times = []
            for _ in range(3):
                t0 = time.perf_counter()
                df_pl = pl.read_csv(csv_path)
                _ = df_pl.group_by("department").agg(pl.col("salary").mean())
                pl_times.append((time.perf_counter() - t0) * 1000.0)

            # Pandas timing (avg of 3 runs)
            pd_times = []
            for _ in range(3):
                t0 = time.perf_counter()
                df_pd = pd.read_csv(csv_path)
                _ = df_pd.groupby("department")["salary"].mean()
                pd_times.append((time.perf_counter() - t0) * 1000.0)

            pl_ms = float(np.median(pl_times))
            pd_ms = float(np.median(pd_times))
            speedup = pd_ms / max(pl_ms, 0.01)
            rows.append(
                {
                    "rows": n,
                    "polars_ms": round(pl_ms, 2),
                    "pandas_ms": round(pd_ms, 2),
                    "speedup_x": round(speedup, 2),
                }
            )
    return rows


def _bench_pii() -> dict[str, Any]:
    """Evaluate PII masking precision, recall, F1 across all entity types."""
    hr_df, hr_gt = generate_hr_payroll_dataset(n_rows=200, seed=42)
    bank_df, bank_gt = generate_banking_dataset(n_rows=200, seed=99)

    t0 = time.perf_counter()
    hr_scrubbed, hr_rep = scrub_pii_detailed(hr_df, mode="regex", include_extended=True)
    bank_scrubbed, bank_rep = scrub_pii_detailed(
        bank_df, mode="regex", include_extended=True
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Compute exact entity-level Precision, Recall, F1 across known columns
    stats: dict[str, dict[str, int]] = {}
    for df_raw, df_scr, gt in (
        (hr_df, hr_scrubbed, hr_gt),
        (bank_df, bank_scrubbed, bank_gt),
    ):
        pii_cols = gt["pii_columns"]
        for col in df_raw.columns:
            if col in pii_cols:
                ent = pii_cols[col]
                bucket = stats.setdefault(ent, {"tp": 0, "fp": 0, "fn": 0})
                for val in df_scr[col].to_list():
                    tag = f"<REDACTED_{ent}_"
                    if isinstance(val, str) and tag in val:
                        bucket["tp"] += 1
                    else:
                        bucket["fn"] += 1
            else:
                for val in df_scr[col].to_list():
                    if isinstance(val, str) and "<REDACTED_" in val:
                        ent_hit = val.split("<REDACTED_")[1].split("_")[0]
                        bucket = stats.setdefault(ent_hit, {"tp": 0, "fp": 0, "fn": 0})
                        bucket["fp"] += 1

    per_entity = []
    for ent, s in sorted(stats.items()):
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        per_entity.append(
            {
                "entity": ent,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )

    total_tp = sum(s["tp"] for s in stats.values())
    total_fp = sum(s["fp"] for s in stats.values())
    total_fn = sum(s["fn"] for s in stats.values())
    macro_f1 = float(np.mean([r["f1"] for r in per_entity]))
    micro_p = total_tp / max(total_tp + total_fp, 1)
    micro_r = total_tp / max(total_tp + total_fn, 1)
    micro_f1 = 2 * micro_p * micro_r / max(micro_p + micro_r, 1e-9)

    return {
        "mode": hr_rep.mode_used,
        "rows_evaluated": hr_df.height + bank_df.height,
        "elapsed_ms": round(elapsed_ms, 2),
        "rows_per_sec": round(
            (hr_df.height + bank_df.height) / max(elapsed_ms / 1000.0, 1e-6),
            1,
        ),
        "total_masked": hr_rep.total_masked + bank_rep.total_masked,
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "per_entity": per_entity,
    }


def _bench_anomaly_detectors() -> list[dict[str, Any]]:
    """Compare PyOD detectors on the HR Payroll ground-truth dataset."""
    df, gt = generate_hr_payroll_dataset(n_rows=500, anomaly_rate=0.05, seed=42)
    y_true = np.asarray(gt["anomaly_labels"], dtype=int)
    k = int(y_true.sum())
    results: list[dict[str, Any]] = []

    # Warm up SHAP once so IForest timing excludes one-time import overhead
    _ = detect_anomalies(
        df.head(50), detector="IForest", contamination=0.05, random_state=42
    )

    for det in SUPPORTED_DETECTORS:
        res = detect_anomalies(df, detector=det, contamination=0.05, random_state=42)
        y_score = res.normalized_scores
        y_pred = res.labels
        roc = float(roc_auc_score(y_true, y_score))
        pr_auc = float(average_precision_score(y_true, y_score))
        f1 = float(f1_score(y_true, y_pred))
        top_k = np.argsort(-y_score)[:k]
        p_at_k = float(np.mean(y_true[top_k]))
        results.append(
            {
                "detector": det,
                "roc_auc": round(roc, 4),
                "pr_auc": round(pr_auc, 4),
                "f1": round(f1, 4),
                "precision_at_k": round(p_at_k, 4),
                "elapsed_ms": res.elapsed_ms,
                "explanation_method": res.explanation_method,
            }
        )
    return results


def _bench_powerbi_codegen() -> dict[str, Any]:
    """Evaluate NL -> DAX & Power Query M across 20 enterprise queries."""
    hr_df, _ = generate_hr_payroll_dataset(n_rows=100, seed=42)
    retail_df, _ = generate_retail_sales_dataset(n_rows=100, seed=123)
    bank_df, _ = generate_banking_dataset(n_rows=100, seed=99)

    suite = [
        ("HR_Payroll", hr_df, "What is the total salary by department?"),
        ("HR_Payroll", hr_df, "Show average bonus per region"),
        ("HR_Payroll", hr_df, "Median tenure years across departments"),
        ("HR_Payroll", hr_df, "Maximum salary in the company"),
        ("HR_Payroll", hr_df, "Minimum performance score by region"),
        ("HR_Payroll", hr_df, "How many employees are there?"),
        ("HR_Payroll", hr_df, "Salary percentage share by department"),
        ("HR_Payroll", hr_df, "Count unusually high salary outliers"),
        ("Retail_Sales", retail_df, "Total revenue by category"),
        ("Retail_Sales", retail_df, "Revenue YTD over order_date"),
        ("Retail_Sales", retail_df, "Year-over-year growth % for revenue"),
        ("Retail_Sales", retail_df, "Top 5 category by total revenue"),
        ("Retail_Sales", retail_df, "Average discount pct by sales channel"),
        ("Retail_Sales", retail_df, "Percentage share of revenue by region"),
        ("Retail_Sales", retail_df, "Count anomalous quantity orders"),
        ("Banking_Tx", bank_df, "Total amount by merchant category"),
        ("Banking_Tx", bank_df, "Average velocity score by country"),
        ("Banking_Tx", bank_df, "Maximum transaction amount"),
        ("Banking_Tx", bank_df, "Count suspicious outlier transactions"),
        ("Banking_Tx", bank_df, "Amount percentage share by country"),
    ]

    dax_ok = 0
    m_ok = 0
    leaks = 0
    details = []
    for tname, df, q in suite:
        gen = generate_power_bi_assets(
            question=q, df=df, table_name=tname, use_ollama=False
        )
        dax_ok += int(gen.dax_validation.valid)
        m_ok += int(gen.m_validation.valid)
        leaks += len(gen.dax_validation.pii_leaks) + len(gen.m_validation.pii_leaks)
        details.append(
            {
                "table": tname,
                "question": q,
                "dax_valid": gen.dax_validation.valid,
                "m_valid": gen.m_validation.valid,
                "referenced_cols": gen.dax_validation.referenced_columns,
            }
        )

    total = len(suite)
    return {
        "total_queries": total,
        "dax_valid_count": dax_ok,
        "m_valid_count": m_ok,
        "dax_valid_rate_pct": round(100.0 * dax_ok / total, 1),
        "m_valid_rate_pct": round(100.0 * m_ok / total, 1),
        "pii_leaks": leaks,
        "queries": details,
    }


def _generate_figures(results: dict[str, Any]) -> None:
    """Save 300-DPI IEEE-publication-ready figures under paper/figures/."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
        }
    )

    # Fig 1: Architecture Diagram
    fig, ax = plt.subplots(figsize=(10.5, 3.3))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.3)
    ax.axis("off")

    # Outer Air-Gap Boundary
    boundary = FancyBboxPatch(
        (0.15, 0.2),
        10.2,
        2.6,
        boxstyle="round,pad=0.08,rounding_size=0.18",
        linewidth=2.0,
        edgecolor="#059669",
        facecolor="#ECFDF5",
        linestyle="--",
    )
    ax.add_patch(boundary)
    ax.text(
        5.25,
        3.02,
        "AIR-GAPPED LOCAL BOUNDARY  (Docker internal: true — Zero Cloud Egress)",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#065F46",
    )

    boxes = [
        (
            0.45,
            "Pillar 1\nSecure Ingestion\n& PII Shield",
            "Polars + Regex/\nPresidio SHA-256\nRedaction",
            "#1D4ED8",
        ),
        (
            2.95,
            "Pillar 2\nExplainable\nAnomaly Engine",
            "PyOD (IForest,\nECOD, HBOS, LOF)\n+ SHAP Reasons",
            "#6D28D9",
        ),
        (
            5.45,
            "Pillar 3\nHuman-in-the-Loop\nGovernance",
            "Streamlit Queue\n+ Hash-Chained\nSQLite Audit",
            "#B45309",
        ),
        (
            7.95,
            "Pillar 4\nLocal AI Power BI\nGenerator",
            "Ollama (Llama 3)\nDAX & M Validator\n+ Repair Loop",
            "#047857",
        ),
    ]
    for x, title, sub, color in boxes:
        card = FancyBboxPatch(
            (x, 0.72),
            2.05,
            1.72,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor="white",
            edgecolor=color,
            linewidth=2.0,
        )
        ax.add_patch(card)
        ax.text(
            x + 1.025,
            1.92,
            title,
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color=color,
        )
        ax.text(
            x + 1.025,
            1.08,
            sub,
            ha="center",
            va="center",
            fontsize=7.6,
            color="#334155",
        )

    for ax_x in (2.52, 5.02, 7.52):
        ax.annotate(
            "",
            xy=(ax_x + 0.41, 1.58),
            xytext=(ax_x, 1.58),
            arrowprops=dict(arrowstyle="->", lw=2.0, color="#334155"),
        )

    ax.text(
        5.25,
        0.42,
        "Outputs: Clean CSV / Parquet  •  SHA-256 Audit Report (.md)  •  "
        "Validated Power BI Bundle (.dax, .pq, .json)",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#0F172A",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Polars vs Pandas Ingestion Latency
    ing = results["ingestion_speed"]
    labels = [f"{r['rows'] // 1000}k" for r in ing]
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    b1 = ax.bar(
        x - w / 2,
        [r["polars_ms"] for r in ing],
        w,
        label="Polars (DataCopilot AI)",
        color="#4F46E5",
    )
    b2 = ax.bar(
        x + w / 2,
        [r["pandas_ms"] for r in ing],
        w,
        label="Pandas (Baseline)",
        color="#94A3B8",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Dataset Size (Rows)")
    ax.set_ylabel("CSV Load + GroupBy Latency (ms)")
    ax.set_title("Polars vs. Pandas Ingestion & Aggregation Latency")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    for bar, r in zip(b1, ing):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.25,
            f"{r['speedup_x']}x",
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#312E81",
        )
    ax.bar_label(b2, fmt="%.0f", padding=2, fontsize=7.5, color="#475569")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "polars_vs_pandas.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: PyOD Detector Comparison
    dets = results["anomaly_detectors"]
    names = [d["detector"] for d in dets]
    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.bar(
        x - w,
        [d["roc_auc"] for d in dets],
        w,
        label="ROC-AUC",
        color="#4F46E5",
    )
    ax.bar(x, [d["pr_auc"] for d in dets], w, label="PR-AUC", color="#0EA5E9")
    ax.bar(x + w, [d["f1"] for d in dets], w, label="F1-Score", color="#10B981")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("PyOD Unsupervised Detector Comparison (HR Payroll, n=500)")
    ax.legend(ncol=3, loc="upper center", frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pyod_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4: PII Entity F1 Breakdown
    pii_rows = results["pii_masking"]["per_entity"]
    ents = [r["entity"] for r in pii_rows]
    x = np.arange(len(ents))
    w = 0.26
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.bar(
        x - w,
        [r["precision"] for r in pii_rows],
        w,
        label="Precision",
        color="#6366F1",
    )
    ax.bar(x, [r["recall"] for r in pii_rows], w, label="Recall", color="#10B981")
    ax.bar(x + w, [r["f1"] for r in pii_rows], w, label="F1-Score", color="#F59E0B")
    ax.set_xticks(x)
    ax.set_xticklabels(ents, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Air-Gapped PII Redaction Accuracy by Entity Type")
    ax.legend(ncol=3, loc="upper center", frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pii_accuracy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("1/5 Generating synthetic enterprise benchmark datasets...")
    save_benchmark_datasets("data")

    print("2/5 Benchmarking Polars vs Pandas ingestion latency...")
    ing = _bench_ingestion()

    print("3/5 Benchmarking PII masking precision, recall, F1...")
    pii = _bench_pii()

    print("4/5 Benchmarking PyOD anomaly detectors...")
    dets = _bench_anomaly_detectors()

    print("5/5 Benchmarking NL -> DAX & Power Query M validation...")
    pbi = _bench_powerbi_codegen()

    results = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "ingestion_speed": ing,
        "pii_masking": pii,
        "anomaly_detectors": dets,
        "powerbi_codegen": pbi,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("Generating 300-DPI IEEE paper figures in paper/figures/...")
    _generate_figures(results)
    print(f"Done! Results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
