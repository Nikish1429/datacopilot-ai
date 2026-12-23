# 🛡️ DataCopilot AI: Air-Gapped AI Data Copilot & Power BI Generator

[![CI](https://github.com/Nikish1429/datacopilot-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Nikish1429/datacopilot-ai/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B.svg)](https://datacopilot-ai-rttc3g33ya6kqpvnq5kebv.streamlit.app/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Air-Gapped](https://img.shields.io/badge/network-zero--cloud--egress-059669.svg)](#air-gapped-security-model)
[![Base Paper](https://img.shields.io/badge/IEEE%20TKDE-2025-4F46E5.svg)](paper/datacopilot_ai_ieee.tex)

> **“DataCopilot AI is an offline AI assistant that cleans company data and creates Power BI reports, without the data ever going to the internet.”**

**SRM Institute of Science & Technology — Major Project (Batch B475)**
- **Authors:** Karthik Jinkala (`RA2311003011623`) • R. Nikish Kumaran (`RA2311003011668`)
- **Supervisor:** Dr. P. Saravanan

---

## 🏗️ Four-Pillar Air-Gapped Architecture

![DataCopilot AI Architecture](paper/figures/architecture.png)

| Pillar | Module | Core Stack | What It Does |
|---|---|---|---|
| **1. Secure Ingestion & PII Shield** | `src/ingestion.py`, `src/privacy.py` | **Polars**, Regex + optional **Presidio** | Loads CSV, TSV, XLSX, Parquet, JSON, and SQLite with encoding fallback; masks `PERSON`, `EMAIL_ADDRESS`, `PHONE_NUMBER`, `US_SSN`, `CREDIT_CARD` (Luhn), `IP_ADDRESS`, and `IBAN` as `<REDACTED_{ENTITY}_{SHA256[:6]}>`. |
| **2. Explainable Anomaly Detection** | `src/anomaly.py` | **PyOD** + **SHAP** | Runs `IForest`, `ECOD`, `HBOS`, `LOF`, or `Ensemble` and produces plain-English SHAP reason codes for every flagged record. |
| **3. Human-in-the-Loop Governance** | `src/cleaning.py`, `src/governance.py` | **Streamlit** + **SQLite** | Proposes immutable cleaning fixes; enforces explicit analyst approval before mutation; logs every decision in a SHA-256 hash-chained audit ledger. |
| **4. Local AI Power BI Generator** | `src/llm_generator.py` | **Ollama** (Llama 3 / Mistral / Code Llama) | Adapts Liu et al. (IEEE TKDE 2025) to translate English questions into validated **DAX measures** & **Power Query M** scripts with MaskSQL-style privacy-safe schema serialization, static validation, repair retries, and `.zip` bundle export. |

---

## 📊 Empirical Benchmark Results

All numbers below are generated reproducibly by `python -m benchmarks.run_benchmarks` and stored in [`benchmarks/results.json`](benchmarks/results.json).

### 1. Polars vs. Pandas Ingestion & Aggregation Latency
| Rows | Polars (ms) | Pandas (ms) | Speedup |
|---:|---:|---:|---:|
| 10,000 | 0.83 | 0.92 | **1.10×** |
| 50,000 | 1.42 | 3.23 | **2.27×** |
| 100,000 | 1.94 | 6.91 | **3.57×** |
| 250,000 | 3.77 | 8.31 | **2.20×** |

![Polars vs Pandas](paper/figures/polars_vs_pandas.png)

### 2. PII Redaction Accuracy (400 rows, 1,800 PII tokens, 7 entities)
- **Throughput:** `50,287 rows/sec` (`7.95 ms` total, deterministic regex mode)
- **Micro Precision / Recall / F1:** `1.000 / 1.000 / 1.000` (structured synthetic benchmark)
- *(For unstructured free-text enterprise notes, enable dual-layer local Presidio + spaCy `en_core_web_sm` mode.)*

### 3. PyOD Unsupervised Anomaly Detector Comparison (`HR Payroll`, n=500, 5% anomalies)
| Detector | ROC-AUC | PR-AUC | F1-Score | Latency (ms) | Explanation Engine |
|---|---:|---:|---:|---:|---|
| **IForest** | 1.0000 | 1.0000 | **1.000** | 206.88 | SHAP TreeExplainer (exact) |
| **ECOD** | 0.9725 | 0.7135 | 0.640 | 124.02 | SHAP Marginal Perturbation |
| **HBOS** | 0.9987 | 0.9720 | 0.920 | 577.45 | SHAP Marginal Perturbation |
| **LOF** | 1.0000 | 1.0000 | **1.000** | **5.31** | SHAP Marginal Perturbation |
| **Ensemble** | 0.9998 | 0.9969 | 0.960 | 209.80 | SHAP TreeExplainer (exact) |

![PyOD Comparison](paper/figures/pyod_comparison.png)

### 4. NL → Power BI Validation Benchmark (20 Enterprise Queries)
- **DAX Syntax & Schema Valid Rate:** `20 / 20 (100.0%)`
- **Power Query M Valid Rate:** `20 / 20 (100.0%)`
- **PII Leaks in Serialized Prompts or Code:** `0`

---

## 🚀 Quick Start (Local)

```bash
git clone https://github.com/Nikish1429/datacopilot-ai.git
cd datacopilot-ai

python3 -m venv .venv
source .venv/bin/activate

# Default install (Regex PII + PyOD + SHAP + Streamlit)
pip install -r requirements.txt

# OR full install with local Microsoft Presidio + spaCy NER
# pip install -r requirements-presidio.txt && python -m spacy download en_core_web_sm

# Launch the interactive dashboard
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 🔒 Air-Gapped Docker Deployment (Zero Cloud Egress)

`docker-compose.yml` isolates the Streamlit app and local Ollama daemon on a Docker bridge network configured with **`internal: true`**, blocking all outbound internet traffic at the OS/container level.

```bash
# 1. One-time image build & Ollama model download (requires internet once)
./scripts/airgap_setup.sh llama3

# 2. Disconnect from internet and run offline forever!
# Open http://127.0.0.1:8501
```

---

## ☁️ One-Click Cloud Demo Deployment (Streamlit Community Cloud)

To publish a public demo showcasing the interface on synthetic data (using the deterministic offline Power BI synthesizer):
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app** → Select repo `Nikish1429/datacopilot-ai`, branch `main`, main file `app.py`.
3. Streamlit installs `requirements.txt` automatically (lean, fast build — zero heavy NLP weights needed!).

---

## 🧪 Testing, Linting & Benchmarks

```bash
# Run unit test suite (39 tests, 87% coverage)
pytest --cov=src --cov-report=term-missing -v

# Format & lint checks
black --check src tests benchmarks app.py
flake8 src tests benchmarks app.py

# Regenerate datasets, benchmarks & 300-DPI IEEE paper figures
python -m benchmarks.run_benchmarks
```

---

## 📄 Publication Package

- **IEEE Conference Manuscript (LaTeX):** [`paper/datacopilot_ai_ieee.tex`](paper/datacopilot_ai_ieee.tex) — ready to upload directly to Overleaf!
- **BibTeX References (All 17 IEEE Papers):** [`paper/references.bib`](paper/references.bib)
- **300-DPI Figures:** [`paper/figures/`](paper/figures/)
- **Citation Metadata:** [`CITATION.cff`](CITATION.cff)

### UN Sustainable Development Goals
- **SDG 9 (Target 9.5 — Industry, Innovation & Infrastructure):** Privacy-first analytical AI infrastructure for regulated enterprises.
- **SDG 8 (Target 8.2 — Decent Work & Economic Growth):** Automates repetitive data preparation, outlier triage, and Power BI coding.

---

## 📚 Base Paper & Key References

- **[17] Base Paper:** X. Liu et al., *"A Survey of Text-to-SQL in the Era of LLMs: Where Are We, and Where Are We Going?"*, **IEEE TKDE**, vol. 37, no. 10, pp. 5735–5754, 2025.
- **[3]** S. Abedini et al., *"MaskSQL: Safeguarding Privacy for LLM-Based Text-to-SQL via Abstraction"*, NeurIPS Workshop on Regulatable ML, 2025.
- **[5]** D. Petersohn et al., *"Towards Scalable Dataframe Systems"*, Proc. VLDB Endowment, 2020.
- **[9]** Y. Zhao, Z. Nasrullah, and Z. Li, *"PyOD: A Python Toolbox for Scalable Outlier Detection"*, JMLR, 2019.
- **[10]** S. M. Lundberg and S.-I. Lee, *"A Unified Approach to Interpreting Model Predictions"*, NeurIPS, 2017.

See [`paper/references.bib`](paper/references.bib) for the complete 17-paper bibliography.

---

## 📜 License

Released under the [MIT License](LICENSE).
