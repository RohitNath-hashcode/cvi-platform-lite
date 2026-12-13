# InsightRetail India — Customer Voice Intelligence Platform

An end-to-end data engineering, SQL analytics, customer segmentation, NLP, and executive decision platform built for **InsightRetail India** (`2,400` multi-channel customer feedback interactions across `1,114` unique customers).

The platform unifies unstructured customer feedback with operational resolution metrics and commercial outcomes through a reproducible 5-stage Python pipeline, a SQLite star-schema data warehouse, and an interactive 4-tab Streamlit executive application.

## Key Capabilities

- **Non-Destructive ETL & Quality Controls:** Validates 15/15 schema parity against the canonical Data Dictionary, preserves all raw source columns unmutated, cleans 298 repeated-word survey artifacts into shadow columns, flags order-vs-repeat discrepancies (`1,050` rows) and IQR resolution outliers (`12` rows), and engineers SHA-256 text hashes (`1,590` unique strings) to prevent NLP fold leakage.
- **Star-Schema Analytical Warehouse:** Atomic SQLite warehouse (`fact_customer_feedback`, 6 conformed dimensions, 11 analytical SQL views) reporting both **Interaction-Level (`n = 2,400`)** and **Unique-Customer Deduplicated (`n = 1,114`)** KPIs with CTE-based deduplication.
- **Behavioral Segmentation & Association Mining:** K-Means operational personas (`k = 3`, multi-seed stability `ARI = 1.0000`) validated with a unique-customer sensitivity check (`n = 1,114`), paired with Benjamini-Hochberg FDR-adjusted operational lift rules.
- **Leakage-Free Sentiment & Topic Intelligence:** Negation-preserving English/Hinglish preprocessing, text-only 5-fold `GroupKFold(groups=normalized_text_hash)` sentiment benchmarking (`Rating` and `CSAT` strictly excluded), and de-boilerplated NMF (`k = 8`, `NMI = 0.7550`, `Purity = 76.71%`) vs. LDA comparison.
- **Executive Decision Dashboard:** 4-tab Streamlit + Plotly application (**Executive Overview**, **Operations & Hotspots**, **Segments & Voice Themes**, **Action Playbook & Modeler**) with live dual-grain switching, searchable escalation queue, illustrative scenario modeler, and CSV exports.

## Repository Structure

```text
cvi-platform-lite/
├── app/
│   └── dashboard.py                    # 4-tab Executive Streamlit + Plotly application
├── .streamlit/
│   └── config.toml                     # Light editorial theme configuration
├── data/
│   └── raw/                            # Immutable InsightRetail source workbooks
├── sql/
│   ├── schema.sql                      # Fact table + 6 conformed dimensions + indexes
│   ├── kpi_views.sql                   # 7 core dual-grain KPI analytical views
│   └── intel_views.sql                 # 4 integrated Segment & NLP intelligence views
├── src/
│   ├── common_utils.py                 # Strict JSON serializer & SQLite connection helpers
│   ├── nlp_preprocessing.py            # Negation-preserving English/Hinglish text cleaner
│   ├── 01_etl_and_quality.py           # 3-stage ETL + non-destructive DQ controls
│   ├── 02_build_warehouse.py           # Atomic SQLite star-schema builder
│   ├── 03_eda_and_mining.py            # EDA statistics, K-Means (k=3) & FDR association lift
│   ├── 04_nlp_sentiment_and_topics.py  # GroupKFold sentiment models & NMF (k=8) topics
│   ├── 05_integrate_intelligence.py    # Warehouse write-back & 6-initiative Action Playbook
│   └── run_pipeline.py                 # One-command full pipeline orchestrator
├── tests/
│   └── test_lite_platform.py           # Compilation, scope, KPI parity & Streamlit UI tests
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Setup Virtual Environment & Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

*(Optional fast install with `uv`: `uv venv .venv && uv pip install --python .venv/Scripts/python.exe -r requirements.txt`)*

### 2. Run the End-to-End Pipeline

Generates the staged/curated tables, builds and enriches `data/warehouse/insight_retail_dw.db`, and writes analytical JSON/CSV outputs into `outputs/tables/`:

```powershell
.\.venv\Scripts\python.exe src\run_pipeline.py
```

### 3. Run Automated Verification Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

### 4. Launch the Executive Dashboard

```powershell
.\.venv\Scripts\streamlit.exe run app\dashboard.py
```

Open **http://localhost:8501** in your browser.

## Verified InsightRetail Baselines

| Official Metric | Interaction Level (`n = 2,400`) | Unique Customer (`n = 1,114`) |
| :--- | :--- | :--- |
| Negative Sentiment Rate | `24.04%` (`577` records) | `41.29%` (`460` customers) |
| Repeat Purchase Rate | `57.46%` | `76.75%` (any-repeat) |
| Average Resolution Time | `11.26 hrs` (`2.63%` >24h breach) | — |
| Revenue at Risk | `INR 3,703,115.01` (`24.48%`) | `INR 2,852,448.28` (`40.61%`) |
| Mean CSAT | `3.46 / 5.00` (High Tier: `3.37`) | — |
| Leading Voice Theme | `Customer Support Responsiveness` (`12.92%`, `INR 5.99L` risk) | — |

## Methodological Notes

- **Cross-Sectional Association:** Because the dataset contains no event timestamps, observed links between resolution speed, sentiment, CSAT, and repeat purchase represent cross-sectional associations rather than proven causation.
- **Slice Non-Additivity:** Because `723` of `1,114` customers submit multiple feedback records across channels, issues, or regions, slice-level unique-customer deduplicated Revenue at Risk must be read independently per slice and never summed across slices.
- **Compact Feedback Vocabulary:** Supervised TF-IDF models achieve `1.0000` GroupKFold Macro-F1 due to the dataset's structured 51-word feedback vocabulary; production deployment requires retraining on organic multi-channel customer text.
