# InsightRetail India — Customer Voice Intelligence Platform (Lite)

A streamlined, self-contained analytics and executive decision platform strictly aligned with the **InsightRetail India** Customer Voice dataset (`2,400` feedback records · `1,114` unique customers) and the finalized Project Workbook.

Zero external dataset blending, zero experimental scaffolding—purely the reproducible InsightRetail ETL, SQLite star-schema warehouse, segmentation, leakage-free NLP, and polished executive Streamlit UI.

## Architecture

```text
cvi-platform-lite/
├── app/
│   └── dashboard.py                 # Polished 4-tab Executive Streamlit + Plotly application
├── .streamlit/
│   └── config.toml                  # Light editorial theme configuration
├── data/
│   ├── raw/                         # Immutable official InsightRetail source files
│   ├── staging/                     # Stage 2 non-destructive DQ table (2,400 x 19)
│   ├── processed/                   # Stage 3 curated feature table (2,400 x 32)
│   └── warehouse/                   # SQLite star-schema warehouse (insight_retail_dw.db)
├── sql/
│   ├── schema.sql                   # Fact table + 6 conformed dimensions + indexes
│   ├── kpi_views.sql                # 7 core dual-grain KPI analytical views
│   └── intel_views.sql              # 4 integrated Segment & NLP intelligence views
├── src/
│   ├── common_utils.py              # Strict JSON serializer & SQLite connection helpers
│   ├── nlp_preprocessing.py         # Negation-preserving English/Hinglish text cleaner
│   ├── 01_etl_and_quality.py        # 3-stage ETL + non-destructive DQ controls
│   ├── 02_build_warehouse.py        # Atomic SQLite star-schema builder
│   ├── 03_eda_and_mining.py         # EDA statistics, K-Means (k=3) & FDR association lift
│   ├── 04_nlp_sentiment_and_topics.py # GroupKFold sentiment models & NMF (k=8) topic modeling
│   ├── 05_integrate_intelligence.py # Warehouse write-back & 6-initiative Action Playbook
│   └── run_pipeline.py              # One-command full pipeline runner
└── tests/
    └── test_lite_platform.py        # End-to-end compilation, scope, KPI & UI logic tests
```

## Quick Start

```powershell
# 1. Create virtual environment and install dependencies
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 2. Run the full 5-stage pipeline (builds warehouse & analytical tables)
.\.venv\Scripts\python.exe src\run_pipeline.py

# 3. Verify compilation, zero out-of-scope references, KPI parity & dashboard logic
.\.venv\Scripts\python.exe -m pytest tests/ -v

# 4. Launch the Executive Dashboard
.\.venv\Scripts\streamlit.exe run app\dashboard.py
```

## Verified InsightRetail Baselines

| Metric | Interaction Level (`n = 2,400`) | Unique Customer (`n = 1,114`) |
| :--- | :--- | :--- |
| Negative Sentiment Rate | `24.04%` (`577` records) | `41.29%` (`460` customers) |
| Repeat Purchase Rate | `57.46%` | `76.75%` (any-repeat) |
| Average Resolution Time | `11.26 hrs` (`2.63%` >24h breach) | — |
| Revenue at Risk | `INR 3,703,115.01` (`24.48%`) | `INR 2,852,448.28` (`40.61%`) |
| Mean CSAT | `3.46 / 5.00` (High Tier: `3.37`) | — |
| Leading Voice Theme | `Customer Support Responsiveness` (`12.92%`, `INR 5.99L` risk) | — |
