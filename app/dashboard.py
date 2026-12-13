"""InsightRetail India — Customer Voice Intelligence Executive Application.

Read-only executive decision suite backed strictly by the InsightRetail India
SQLite star-schema data warehouse (2,400 feedback interactions; 1,114 customers).

Launch:
  streamlit run app/dashboard.py
"""

from __future__ import annotations

import html
import json
import sqlite3
import sys
from contextlib import nullcontext
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

WAREHOUSE_DB = PROJECT_ROOT / "data" / "warehouse" / "insight_retail_dw.db"
OUT_TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

# Curated editorial color palette (restrained, executive BI aesthetic)
NAVY = "#1E3A5F"
STEEL = "#3B6B9B"
SLATE = "#475569"
MUTED = "#64748B"
BORDER = "#E2E8F0"
CRIMSON = "#C23B2B"
AMBER = "#B45309"
EMERALD = "#15803D"

INDUSTRY_BENCHMARKS = [
    {
        "Benchmark Source": "PwC India — Phygital Index (2023)",
        "Industry Reference": "87% on-time delivery; 57.6h avg query resolution",
        "Proposed Management Target": "Avg Resolution <= 9.0 hrs (baseline: 11.26h)",
    },
    {
        "Benchmark Source": "ServiceNow — India CX Recap (2025)",
        "Industry Reference": "49% rank speed #1; 3.8-day perceived wait gap",
        "Proposed Management Target": ">24h SLA Breach < 0.5% (baseline: 2.63%)",
    },
    {
        "Benchmark Source": "KPMG India — CX Excellence Report (2025)",
        "Industry Reference": "51–57% retail switcher propensity; Resolution 20% CX weight",
        "Proposed Management Target": "Negative Sentiment <= 18.0% (baseline: 24.04%)",
    },
    {
        "Benchmark Source": "Wazir Advisors — Value Retail Study (2024)",
        "Industry Reference": "35–60% repeat sales across Indian value retail",
        "Proposed Management Target": "Record Repeat Rate >= 65.0% (baseline: 57.46%)",
    },
    {
        "Benchmark Source": "GoKwik — D2C Network Report (2023–24)",
        "Industry Reference": "Beauty 30%, Fashion 28%, Electronics 14% repeat",
        "Proposed Management Target": "Convert 20–30% of Cluster C1 passive buyers",
    },
    {
        "Benchmark Source": "DHL — India E-Commerce Trends (2025)",
        "Industry Reference": "69% expect free returns; 80% abandon on delivery friction",
        "Proposed Management Target": "Mean CSAT >= 4.20 / 5.00 (baseline: 3.46)",
    },
]


def _ro_connect() -> sqlite3.Connection:
    uri = f"file:{WAREHOUSE_DB.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _round_half_up(val: float, digits: int = 2) -> float:
    """Match SQLite ROUND() half-away-from-zero semantics (e.g., 2.625 -> 2.63)."""
    q = Decimal("10") ** (-digits)
    return float(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def _clean_topic_label(label: str) -> str:
    """Normalize verbose fallback NMF labels into crisp executive display titles."""
    if label.startswith("Theme 3:") or "Marketplace Grocery" in label:
        return "Marketplace Grocery & Fashion"
    return label


def _severity_color(neg_rate: float) -> str:
    """Return restrained editorial severity color for bar charts (avoids Plotly numeric color warnings)."""
    if neg_rate >= 26.0:
        return CRIMSON
    if neg_rate >= 22.0:
        return "#D97706"
    return STEEL


@st.cache_data(ttl=300)
def load_fact_joined() -> pd.DataFrame:
    """Load the enriched InsightRetail star-schema dataset (2,400 rows, read-only)."""
    conn = _ro_connect()
    try:
        df = pd.read_sql_query(
            """
            SELECT
                f.feedback_id,
                c.customer_id,
                c.feedback_count AS customer_feedback_count,
                c.mean_revenue_inr AS customer_mean_revenue_inr,
                c.any_negative_flag AS customer_any_negative_flag,
                c.any_repeat_flag AS customer_any_repeat_flag,
                g.region,
                ch.channel,
                ch.feedback_source,
                p.product_category,
                i.issue_category,
                s.sentiment_label AS reference_sentiment,
                f.rating,
                f.csat_score,
                f.customer_revenue_inr,
                f.order_count,
                f.repeat_purchase_flag,
                f.resolution_time_hours,
                f.is_negative_flag,
                f.is_positive_flag,
                f.revenue_tier,
                f.resolution_sla_24h_breach,
                f.resolution_sla_15h_flag,
                f.csat_below_target_flag,
                f.cluster_id,
                f.cluster_persona,
                f.predicted_sentiment,
                f.topic_id,
                f.topic_label,
                f.feedback_text_clean
            FROM fact_customer_feedback f
            JOIN dim_customer c ON f.customer_key = c.customer_key
            JOIN dim_geography g ON f.geography_key = g.geography_key
            JOIN dim_channel ch ON f.channel_key = ch.channel_key
            JOIN dim_product p ON f.product_key = p.product_key
            JOIN dim_issue i ON f.issue_key = i.issue_key
            JOIN dim_sentiment s ON f.sentiment_key = s.sentiment_key
            """,
            conn,
        )
        df["topic_label"] = df["topic_label"].map(_clean_topic_label)
        return df
    finally:
        conn.close()


@st.cache_data(ttl=300)
def load_json_artifact(filename: str) -> Any:
    return json.loads((OUT_TABLES_DIR / filename).read_text(encoding="utf-8"))


def compute_filtered_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute both interaction-level and unique-customer deduplicated KPIs on the active slice."""
    n = len(df)
    if n == 0:
        return {
            "n": 0, "unique_customers": 0, "neg_count": 0, "neg_rate": 0.0,
            "rec_repeat": 0.0, "cust_repeat": 0.0, "avg_res": 0.0, "mean_csat": 0.0,
            "sla24_count": 0, "sla24_rate": 0.0, "rec_rev_risk": 0.0,
            "dedup_rev_risk": 0.0, "unique_neg_cust": 0,
            "top_topic_label": "N/A", "top_topic_share": 0.0,
        }
    neg = df[df["is_negative_flag"] == 1]
    uniq_cust = df.drop_duplicates(subset=["customer_id"])
    neg_cust = neg.drop_duplicates(subset=["customer_id"])
    top_t = df["topic_label"].value_counts()
    return {
        "n": int(n),
        "unique_customers": int(len(uniq_cust)),
        "neg_count": int(len(neg)),
        "neg_rate": _round_half_up(100.0 * len(neg) / n, 2),
        "rec_repeat": _round_half_up(100.0 * df["repeat_purchase_flag"].mean(), 2),
        "cust_repeat": _round_half_up(100.0 * uniq_cust["customer_any_repeat_flag"].mean(), 2),
        "avg_res": _round_half_up(float(df["resolution_time_hours"].mean()), 2),
        "mean_csat": _round_half_up(float(df["csat_score"].mean()), 2),
        "sla24_count": int(df["resolution_sla_24h_breach"].sum()),
        "sla24_rate": _round_half_up(100.0 * df["resolution_sla_24h_breach"].mean(), 2),
        "rec_rev_risk": _round_half_up(float(neg["customer_revenue_inr"].sum()), 2),
        "dedup_rev_risk": _round_half_up(float(neg_cust["customer_mean_revenue_inr"].sum()), 2),
        "unique_neg_cust": int(len(neg_cust)),
        "top_topic_label": str(top_t.index[0]),
        "top_topic_share": _round_half_up(100.0 * top_t.iloc[0] / n, 2),
    }


def summarize_by_dim(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Compute dual-grain commercial & CX metrics grouped by any categorical dimension."""
    rows = []
    for val, g in df.groupby(col):
        neg = g[g["is_negative_flag"] == 1]
        neg_c = neg.drop_duplicates(subset=["customer_id"])
        rec_risk = round(float(neg["customer_revenue_inr"].sum()), 2)
        dedup_risk = round(float(neg_c["customer_mean_revenue_inr"].sum()), 2)
        rows.append(
            {
                col: val,
                "Feedbacks": int(len(g)),
                "Share (%)": round(100.0 * len(g) / len(df), 2),
                "Negative Rate (%)": round(100.0 * len(neg) / len(g), 2),
                "Repeat Rate (%)": round(100.0 * g["repeat_purchase_flag"].mean(), 2),
                "Avg Resolution (hrs)": round(float(g["resolution_time_hours"].mean()), 2),
                "Mean CSAT": round(float(g["csat_score"].mean()), 2),
                "Record Rev at Risk (INR)": rec_risk,
                "Dedup Rev at Risk* (INR)": dedup_risk,
                "Record Risk (Lakhs)": round(rec_risk / 1e5, 2),
                "Dedup Risk* (Lakhs)": round(dedup_risk / 1e5, 2),
            }
        )
    return pd.DataFrame(rows).sort_values("Record Rev at Risk (INR)", ascending=False)


def build_issue_channel_heatmap_matrix(df: pd.DataFrame, is_dedup: bool) -> pd.DataFrame:
    """Build Issue x Channel Revenue-at-Risk matrix (INR Lakhs) honoring active grain."""
    neg = df[df["is_negative_flag"] == 1]
    if len(neg) == 0:
        return pd.DataFrame()
    if is_dedup:
        neg_dedup = neg.drop_duplicates(subset=["issue_category", "channel", "customer_id"])
        piv = neg_dedup.pivot_table(
            index="issue_category",
            columns="channel",
            values="customer_mean_revenue_inr",
            aggfunc="sum",
            fill_value=0.0,
        )
    else:
        piv = neg.pivot_table(
            index="issue_category",
            columns="channel",
            values="customer_revenue_inr",
            aggfunc="sum",
            fill_value=0.0,
        )
    return (piv / 1e5).round(2)


def build_risk_treemap_frame(df: pd.DataFrame, is_dedup: bool) -> pd.DataFrame:
    """Build Negative Sentiment Segment x Topic treemap data honoring active grain."""
    neg = df[df["is_negative_flag"] == 1]
    if len(neg) == 0:
        return pd.DataFrame()
    rows = []
    for (persona, topic), g in neg.groupby(["cluster_persona", "topic_label"]):
        rec_rev = round(float(g["customer_revenue_inr"].sum()), 2)
        dedup_rev = round(
            float(g.drop_duplicates(subset=["customer_id"])["customer_mean_revenue_inr"].sum()),
            2,
        )
        rows.append(
            {
                "cluster_persona": persona,
                "topic_label": topic,
                "Feedbacks": int(len(g)),
                "Record_Rev_Risk": rec_rev,
                "Dedup_Rev_Risk": dedup_rev,
                "Active_Rev_Risk": dedup_rev if is_dedup else rec_rev,
                "Active_Rev_Lakhs": round((dedup_rev if is_dedup else rec_rev) / 1e5, 2),
                "Mean_CSAT": round(float(g["csat_score"].mean()), 2),
                "Avg_Res_Hrs": round(float(g["resolution_time_hours"].mean()), 2),
            }
        )
    return pd.DataFrame(rows)


def compute_sensitivity_scenario(
    df: pd.DataFrame,
    kpis: dict[str, Any],
    recovery_pct: float,
    c1_conv_pct: float,
) -> dict[str, Any]:
    """Compute illustrative (non-causal) SLA recovery & Cluster C1 repeat conversion impact."""
    projected_rec_saved = round(float(kpis["rec_rev_risk"]) * (recovery_pct / 100.0), 2)
    projected_dedup_saved = round(float(kpis["dedup_rev_risk"]) * (recovery_pct / 100.0), 2)

    c1_df = df[(df["cluster_id"] == 1) & (df["repeat_purchase_flag"] == 0)]
    c1_count = int(len(c1_df))
    c1_unique = c1_df.drop_duplicates(subset=["customer_id"])
    converted_c1_records = int(round(c1_count * (c1_conv_pct / 100.0)))
    converted_c1_customers = int(round(len(c1_unique) * (c1_conv_pct / 100.0)))
    total_n = max(int(len(df)), 1)
    repeat_rate_lift_pp = round(100.0 * converted_c1_records / total_n, 2)
    projected_repeat_rate_pct = round(float(kpis["rec_repeat"]) + repeat_rate_lift_pp, 2)
    c1_incremental_rec_rev = round(
        float(c1_df["customer_revenue_inr"].sum()) * (c1_conv_pct / 100.0), 2
    )
    c1_incremental_dedup_rev = round(
        float(c1_unique["customer_mean_revenue_inr"].sum()) * (c1_conv_pct / 100.0), 2
    )
    return {
        "projected_rec_saved": projected_rec_saved,
        "projected_dedup_saved": projected_dedup_saved,
        "c1_eligible_records": c1_count,
        "converted_c1_records": converted_c1_records,
        "converted_c1_customers": converted_c1_customers,
        "repeat_rate_lift_pp": repeat_rate_lift_pp,
        "projected_repeat_rate_pct": projected_repeat_rate_pct,
        "c1_incremental_rec_rev": c1_incremental_rec_rev,
        "c1_incremental_dedup_rev": c1_incremental_dedup_rev,
    }


def _apply_plotly_style(fig: go.Figure, *, height: int = 340, title: str = "") -> go.Figure:
    """Apply clean, restrained editorial typography and transparent canvas to Plotly charts."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Inter, Segoe UI, sans-serif", size=14, color="#0F172A"),
            x=0.0,
            xanchor="left",
            pad=dict(b=8),
        )
        if title
        else None,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#334155"),
        margin=dict(l=12, r=16, t=42 if title else 16, b=16),
        hoverlabel=dict(bgcolor="#0F172A", font_size=12, font_color="#FFFFFF", bordercolor="#0F172A"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1", tickfont=dict(color="#475569"))
    fig.update_yaxes(gridcolor="#F1F5F9", zeroline=False, tickfont=dict(color="#475569"))
    return fig


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: #0F172A;
        }
        /* Hide default Streamlit boilerplate chrome while keeping sidebar toggle */
        #MainMenu, footer, [data-testid="stDecoration"], [data-testid="stDeployButton"],
        [data-testid="stAppDeployButton"], [data-testid="stToolbarActions"],
        [data-testid="stStatusWidget"] {
            display: none !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 2.2rem !important;
        }
        .block-container {
            padding-top: 2.4rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1380px !important;
        }
        /* Sidebar polish */
        [data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1px solid #E2E8F0;
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem !important;
        }
        /* Refined underlined tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 24px;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0;
            margin-bottom: 1.25rem;
        }
        .stTabs [data-baseweb="tab"] {
            height: 42px;
            padding: 0 4px 10px 4px;
            font-size: 0.9rem;
            font-weight: 500;
            color: #64748B;
            background: transparent !important;
            border-bottom: 2px solid transparent;
        }
        .stTabs [aria-selected="true"] {
            color: #1E3A5F !important;
            font-weight: 600 !important;
            border-bottom: 2px solid #1E3A5F !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            background-color: #1E3A5F !important;
        }
        /* Top application header bar */
        .cvi-topbar {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0.9rem;
            margin-bottom: 1.15rem;
            flex-wrap: wrap;
            gap: 12px;
        }
        .cvi-brand-eyebrow {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #3B6B9B;
            margin-bottom: 2px;
        }
        .cvi-brand-title {
            font-size: 1.5rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }
        .cvi-scope-bar {
            display: flex;
            gap: 8px;
            align-items: center;
            flex-wrap: wrap;
        }
        .cvi-pill {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            color: #334155;
            font-size: 0.76rem;
            font-weight: 500;
            padding: 4px 10px;
            border-radius: 999px;
            font-variant-numeric: tabular-nums;
        }
        .cvi-pill-navy {
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            color: #1E3A5F;
            font-weight: 600;
        }
        /* KPI cards — uniform heights with crisp vertical alignment */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 16px 18px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            min-height: 148px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-sizing: border-box;
        }
        .kpi-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            line-height: 1.3;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 1.58rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.02em;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
            margin-bottom: 8px;
            white-space: nowrap;
        }
        .kpi-delta {
            display: inline-block;
            align-self: flex-start;
            font-size: 0.74rem;
            font-weight: 500;
            padding: 3px 8px;
            border-radius: 6px;
            font-variant-numeric: tabular-nums;
            line-height: 1.3;
        }
        .delta-risk { background: #FEF2F2; color: #B91C1C; }
        .delta-warn { background: #FFFBEB; color: #B45309; }
        .delta-ok   { background: #F0FDF4; color: #15803D; }
        .delta-muted { background: #F1F5F9; color: #475569; }
        /* Secondary telemetry strip */
        .sub-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 13px 16px;
            min-height: 78px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            box-sizing: border-box;
        }
        .sub-kpi-title {
            font-size: 0.78rem;
            font-weight: 600;
            color: #334155;
            margin-bottom: 2px;
        }
        .sub-kpi-val {
            font-size: 1.04rem;
            font-weight: 700;
            color: #0F172A;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .sub-kpi-meta {
            font-size: 0.75rem;
            color: #64748B;
            font-variant-numeric: tabular-nums;
        }
        /* Section headers & cards */
        .section-heading {
            font-size: 1.02rem;
            font-weight: 600;
            color: #0F172A;
            letter-spacing: -0.01em;
            margin: 1.1rem 0 0.25rem 0;
        }
        .section-sub {
            font-size: 0.82rem;
            color: #64748B;
            margin-bottom: 0.85rem;
        }
        /* Persona cards */
        .persona-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top-width: 3px;
            border-radius: 10px;
            padding: 16px 18px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            margin-bottom: 12px;
        }
        .persona-tag {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 4px;
        }
        .persona-name {
            font-size: 0.98rem;
            font-weight: 600;
            color: #0F172A;
            margin-bottom: 10px;
        }
        .persona-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 8px 12px;
            font-size: 0.8rem;
            font-variant-numeric: tabular-nums;
        }
        .persona-k { color: #64748B; font-size: 0.73rem; }
        .persona-v { color: #0F172A; font-weight: 600; font-size: 0.88rem; }
        /* Action Playbook Initiative Cards */
        .action-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 16px 18px;
            margin-bottom: 14px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .action-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            margin-bottom: 8px;
            flex-wrap: wrap;
        }
        .priority-badge {
            background: #1E3A5F;
            color: #FFFFFF;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 5px;
            letter-spacing: 0.03em;
        }
        .priority-p1 { background: #B91C1C; }
        .priority-p2 { background: #C2410C; }
        .owner-pill {
            background: #F1F5F9;
            color: #334155;
            font-size: 0.74rem;
            font-weight: 500;
            padding: 3px 9px;
            border-radius: 999px;
        }
        .action-title {
            font-size: 0.96rem;
            font-weight: 600;
            color: #0F172A;
            margin-bottom: 8px;
        }
        .action-row {
            font-size: 0.82rem;
            line-height: 1.5;
            color: #334155;
            margin-bottom: 6px;
        }
        .action-row strong {
            color: #0F172A;
        }
        .governance-note {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 3px solid #1E3A5F;
            border-radius: 6px;
            padding: 10px 14px;
            font-size: 0.8rem;
            color: #475569;
            line-height: 1.5;
            margin-top: 10px;
        }
        /* Editorial summary tables (crisp, zero horizontal clipping) */
        .cvi-table-wrap {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        table.cvi-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.8rem;
            font-variant-numeric: tabular-nums;
        }
        table.cvi-table thead th {
            background: #F8FAFC;
            color: #475569;
            font-weight: 600;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            padding: 9px 10px;
            border-bottom: 1px solid #E2E8F0;
            text-align: left;
            white-space: nowrap;
        }
        table.cvi-table thead th.num, table.cvi-table tbody td.num {
            text-align: right;
            white-space: nowrap;
        }
        table.cvi-table tbody td {
            padding: 8px 10px;
            color: #1E293B;
            border-bottom: 1px solid #F1F5F9;
            vertical-align: middle;
        }
        table.cvi-table tbody tr:last-child td {
            border-bottom: none;
        }
        table.cvi-table tbody tr:hover {
            background: #F8FAFC;
        }
        .status-pill {
            display: inline-block;
            font-size: 0.7rem;
            font-weight: 600;
            padding: 2px 7px;
            border-radius: 999px;
            white-space: nowrap;
        }
        .status-selected { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
        .status-bench    { background: #F1F5F9; color: #475569; border: 1px solid #E2E8F0; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _kpi_card_html(label: str, value: str, delta: str, tone: str = "muted") -> str:
    return (
        f'<div class="kpi-card">'
        f'  <div class="kpi-label">{html.escape(label)}</div>'
        f'  <div class="kpi-value">{html.escape(value)}</div>'
        f'  <span class="kpi-delta delta-{tone}">{html.escape(delta)}</span>'
        f"</div>"
    )


def _sub_kpi_html(title: str, value: str, meta: str) -> str:
    return (
        f'<div class="sub-kpi-card">'
        f'  <div><div class="sub-kpi-title">{html.escape(title)}</div>'
        f'       <div class="sub-kpi-meta">{html.escape(meta)}</div></div>'
        f'  <div class="sub-kpi-val">{html.escape(value)}</div>'
        f"</div>"
    )


def main() -> None:
    st.set_page_config(
        page_title="InsightRetail India — Customer Voice Intelligence",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()

    df_all = load_fact_joined()
    recs = load_json_artifact("recommendations.json")
    sent_audit = load_json_artifact("nlp_sentiment_audit.json")
    topic_audit = load_json_artifact("nlp_topic_audit.json")
    mining = load_json_artifact("mining_results.json")

    all_regions = sorted(df_all["region"].unique())
    all_channels = sorted(df_all["channel"].unique())
    all_products = sorted(df_all["product_category"].unique())
    all_issues = sorted(df_all["issue_category"].unique())
    all_tiers = ["High", "Medium", "Low"]
    all_personas = sorted(df_all["cluster_persona"].unique())

    # Initialize session state defaults for clean reset capability
    defaults = {
        "flt_regions": all_regions,
        "flt_channels": all_channels,
        "flt_products": all_products,
        "flt_issues": all_issues,
        "flt_tiers": all_tiers,
        "flt_personas": all_personas,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = list(v)

    # Sidebar — Clean, compact, calm filter architecture
    with st.sidebar:
        st.markdown(
            '<div style="font-size:0.72rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#3B6B9B;margin-bottom:4px;">Reporting Controls</div>'
            '<div style="font-size:1.05rem;font-weight:700;color:#0F172A;margin-bottom:12px;">InsightRetail India</div>',
            unsafe_allow_html=True,
        )

        grain_mode = st.radio(
            "KPI Reporting Grain",
            ["Interaction Level", "Unique Customer (Deduplicated)"],
            index=0,
            help="Switch between all 2,400 interaction records and deduplicated unique customers (n=1,114).",
        )
        is_dedup = grain_mode.startswith("Unique Customer")

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        with st.expander(f"Channel & Region ({len(st.session_state['flt_channels'])}/{len(all_channels)} · {len(st.session_state['flt_regions'])}/{len(all_regions)})", expanded=False):
            channels = st.multiselect("Sales Channel", all_channels, key="flt_channels")
            regions = st.multiselect("Region", all_regions, key="flt_regions")

        with st.expander(f"Product & Issue ({len(st.session_state['flt_products'])}/{len(all_products)} · {len(st.session_state['flt_issues'])}/{len(all_issues)})", expanded=False):
            products = st.multiselect("Product Category", all_products, key="flt_products")
            issues = st.multiselect("Issue Category", all_issues, key="flt_issues")

        with st.expander(f"Segment & Revenue Tier ({len(st.session_state['flt_personas'])}/{len(all_personas)} · {len(st.session_state['flt_tiers'])}/{len(all_tiers)})", expanded=False):
            tiers = st.multiselect("Revenue Tier", all_tiers, key="flt_tiers")
            personas = st.multiselect("Customer Persona", all_personas, key="flt_personas")

        def _reset_filters() -> None:
            for k, v in defaults.items():
                st.session_state[k] = list(v)

        st.button("Reset all filters", on_click=_reset_filters, width="stretch")

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        st.markdown(
            '<div class="governance-note">'
            '<strong>Grain Governance:</strong> 723 of 1,114 customers submit multiple feedback records across slices. '
            'Slice-level deduplicated customer Revenue at Risk is <strong>non-additive across slices</strong>.'
            "</div>",
            unsafe_allow_html=True,
        )

    mask = (
        df_all["region"].isin(regions)
        & df_all["channel"].isin(channels)
        & df_all["product_category"].isin(products)
        & df_all["issue_category"].isin(issues)
        & df_all["revenue_tier"].isin(tiers)
        & df_all["cluster_persona"].isin(personas)
    )
    df = df_all[mask].copy()
    kpis = compute_filtered_kpis(df)
    risk_lakh_col = "Dedup Risk* (Lakhs)" if is_dedup else "Record Risk (Lakhs)"
    grain_short = "Unique Customer" if is_dedup else "Interaction Level"

    # Top Brand Header
    st.markdown(
        f"""
        <div class="cvi-topbar">
            <div>
                <div class="cvi-brand-eyebrow">InsightRetail India · Omnichannel Analytics</div>
                <div class="cvi-brand-title">Customer Voice Intelligence</div>
            </div>
            <div class="cvi-scope-bar">
                <span class="cvi-pill cvi-pill-navy">{grain_short}</span>
                <span class="cvi-pill">{kpis['n']:,} Feedback Records</span>
                <span class="cvi-pill">{kpis['unique_customers']:,} Unique Customers</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if len(df) == 0:
        st.warning("No feedback records match the current filter criteria. Select at least one option per filter or click Reset all filters.")
        return

    tab_names = [
        "Executive Overview",
        "Operations & Hotspots",
        "Segments & Voice Themes",
        "Action Playbook & Modeler",
    ]
    export_tab = st.query_params.get("export_tab", None)
    if export_tab in {"1", "2", "3", "4"}:
        t1 = nullcontext() if export_tab == "1" else None
        t2 = nullcontext() if export_tab == "2" else None
        t3 = nullcontext() if export_tab == "3" else None
        t4 = nullcontext() if export_tab == "4" else None
    else:
        t1, t2, t3, t4 = st.tabs(tab_names)

    # =========================================================================
    # TAB 1: EXECUTIVE OVERVIEW
    # =========================================================================
    if t1 is not None:
        with t1:
            k1, k2, k3, k4, k5 = st.columns(5, gap="medium")
            neg_diff = kpis["neg_rate"] - 18.0
            k1.markdown(
                _kpi_card_html(
                    "Negative Sentiment Rate",
                    f"{kpis['neg_rate']:.2f}%",
                    f"{neg_diff:+.2f} pp vs 18.0% target",
                    "risk" if neg_diff > 0 else "ok",
                ),
                unsafe_allow_html=True,
            )

            rep_val = kpis["cust_repeat"] if is_dedup else kpis["rec_repeat"]
            rep_diff = rep_val - 65.0
            k2.markdown(
                _kpi_card_html(
                    "Repeat Purchase Rate",
                    f"{rep_val:.2f}%",
                    f"{rep_diff:+.2f} pp vs 65.0% target",
                    "ok" if rep_diff >= 0 else "warn",
                ),
                unsafe_allow_html=True,
            )

            res_diff = kpis["avg_res"] - 9.0
            k3.markdown(
                _kpi_card_html(
                    "Avg Resolution Time",
                    f"{kpis['avg_res']:.2f} hrs",
                    f"{res_diff:+.2f}h vs 9.0h target",
                    "risk" if res_diff > 0 else "ok",
                ),
                unsafe_allow_html=True,
            )

            rev_val = kpis["dedup_rev_risk"] if is_dedup else kpis["rec_rev_risk"]
            k4.markdown(
                _kpi_card_html(
                    "Revenue at Risk" + (" (Dedup)" if is_dedup else ""),
                    f"₹{rev_val/1e5:.2f}L",
                    f"₹{rev_val:,.0f} · {kpis['unique_neg_cust']} neg customers",
                    "risk",
                ),
                unsafe_allow_html=True,
            )

            k5.markdown(
                _kpi_card_html(
                    "Leading Voice Theme",
                    f"{kpis['top_topic_share']:.2f}%",
                    kpis["top_topic_label"],
                    "muted",
                ),
                unsafe_allow_html=True,
            )

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

            s1, s2, s3 = st.columns(3, gap="medium")
            csat_gap = kpis["mean_csat"] - 4.20
            s1.markdown(
                _sub_kpi_html("Mean CSAT Score", f"{kpis['mean_csat']:.2f} / 5.00", f"{csat_gap:+.2f} vs 4.20 target"),
                unsafe_allow_html=True,
            )
            s2.markdown(
                _sub_kpi_html("SLA >24h Breach Rate", f"{kpis['sla24_rate']:.2f}%", f"{kpis['sla24_count']} tickets exceeding 24h (target <0.5%)"),
                unsafe_allow_html=True,
            )
            s3.markdown(
                _sub_kpi_html(
                    "Negative Feedback Volume",
                    f"{kpis['neg_count']:,} / {kpis['n']:,}",
                    f"{kpis['unique_neg_cust']:,} of {kpis['unique_customers']:,} customers affected",
                ),
                unsafe_allow_html=True,
            )

            st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

            col_l, col_r = st.columns([1.3, 1.0], gap="large")
            with col_l:
                tier_df = summarize_by_dim(df, "revenue_tier")
                tier_order = ["High", "Medium", "Low"]
                tier_df["revenue_tier"] = pd.Categorical(tier_df["revenue_tier"], categories=tier_order, ordered=True)
                tier_df = tier_df.sort_values("revenue_tier")
                tier_colors = {"High": NAVY, "Medium": STEEL, "Low": "#94A3B8"}
                fig_tier = px.bar(
                    tier_df,
                    x="revenue_tier",
                    y=risk_lakh_col,
                    color="revenue_tier",
                    color_discrete_map=tier_colors,
                    text=tier_df[risk_lakh_col].map(lambda v: f"₹{v:.2f}L"),
                    custom_data=["Negative Rate (%)", "Mean CSAT", "Feedbacks"],
                )
                fig_tier.update_traces(
                    textposition="outside",
                    textfont=dict(size=12, color="#0F172A"),
                    hovertemplate=(
                        "<b>%{x} Revenue Tier</b><br>"
                        "Revenue at Risk: ₹%{y:.2f}L<br>"
                        "Negative Rate: %{customdata[0]:.2f}%<br>"
                        "Mean CSAT: %{customdata[1]:.2f}<br>"
                        "Feedbacks: %{customdata[2]:,}<extra></extra>"
                    ),
                )
                fig_tier.update_layout(showlegend=False)
                _apply_plotly_style(
                    fig_tier,
                    height=350,
                    title=f"Commercial Exposure by Revenue Tier ({grain_short}, ₹ Lakhs)",
                )
                fig_tier.update_yaxes(title_text="₹ Lakhs", range=[0, float(tier_df[risk_lakh_col].max()) * 1.18])
                fig_tier.update_xaxes(title_text="")
                st.plotly_chart(fig_tier, width="stretch", config={"displayModeBar": False})

            with col_r:
                sent_cnt = df["reference_sentiment"].value_counts().reset_index()
                sent_cnt.columns = ["Sentiment", "Count"]
                fig_sent = px.pie(
                    sent_cnt,
                    names="Sentiment",
                    values="Count",
                    hole=0.62,
                    color="Sentiment",
                    color_discrete_map={"Positive": EMERALD, "Neutral": "#94A3B8", "Negative": CRIMSON},
                )
                fig_sent.update_traces(
                    textposition="outside",
                    textinfo="label+percent",
                    textfont=dict(size=12, color="#334155"),
                    hovertemplate="<b>%{label}</b><br>Records: %{value:,} (%{percent})<extra></extra>",
                )
                _apply_plotly_style(fig_sent, height=350, title="Feedback Sentiment Distribution")
                fig_sent.update_layout(
                    showlegend=False,
                    annotations=[
                        dict(
                            text=f"<b>{kpis['n']:,}</b><br><span style='font-size:11px;color:#64748B'>records</span>",
                            x=0.5,
                            y=0.5,
                            font_size=18,
                            showarrow=False,
                        )
                    ],
                )
                st.plotly_chart(fig_sent, width="stretch", config={"displayModeBar": False})

            st.markdown('<div class="section-heading">Management Target Reference</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-sub">Published Indian retail customer experience studies used solely to contextualize proposed management targets (kept separate from observed InsightRetail metrics).</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(pd.DataFrame(INDUSTRY_BENCHMARKS), width="stretch", hide_index=True)

    # =========================================================================
    # TAB 2: OPERATIONS & HOTSPOTS
    # =========================================================================
    if t2 is not None:
        with t2:
            d1, d2 = st.columns([1.05, 1.0], gap="large")
            with d1:
                iss_df = summarize_by_dim(df, "issue_category").sort_values(risk_lakh_col, ascending=True)
                bar_colors = [_severity_color(v) for v in iss_df["Negative Rate (%)"]]
                fig_iss = go.Figure(
                    go.Bar(
                        x=iss_df[risk_lakh_col],
                        y=iss_df["issue_category"],
                        orientation="h",
                        marker=dict(color=bar_colors, line=dict(width=0)),
                        text=iss_df[risk_lakh_col].map(lambda v: f"₹{v:.2f}L"),
                        textposition="outside",
                        cliponaxis=False,
                        textfont=dict(size=11, color="#0F172A"),
                        customdata=iss_df[["Negative Rate (%)", "Avg Resolution (hrs)", "Mean CSAT"]].to_numpy(),
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "Revenue at Risk: ₹%{x:.2f}L<br>"
                            "Negative Rate: %{customdata[0]:.2f}%<br>"
                            "Avg Resolution: %{customdata[1]:.2f}h<br>"
                            "Mean CSAT: %{customdata[2]:.2f}<extra></extra>"
                        ),
                    )
                )
                _apply_plotly_style(
                    fig_iss,
                    height=390,
                    title=f"Revenue at Risk by Issue Category ({grain_short}, ₹ Lakhs)",
                )
                fig_iss.update_layout(margin=dict(l=12, r=60, t=42, b=16), showlegend=False)
                fig_iss.update_xaxes(title_text="₹ Lakhs", range=[0, float(iss_df[risk_lakh_col].max()) * 1.28])
                fig_iss.update_yaxes(title_text="", showgrid=False)
                st.plotly_chart(fig_iss, width="stretch", config={"displayModeBar": False})

            with d2:
                piv = build_issue_channel_heatmap_matrix(df, is_dedup=is_dedup)
                hm_title = (
                    "Issue × Channel Risk Matrix (Dedup*, ₹ Lakhs)"
                    if is_dedup
                    else "Issue × Channel Risk Matrix (Record, ₹ Lakhs)"
                )
                if len(piv) > 0:
                    fig_hm = px.imshow(
                        piv,
                        text_auto=".2f",
                        color_continuous_scale=["#F8FAFC", "#FDE68A", "#F97316", CRIMSON],
                        labels=dict(color="₹ Lakhs"),
                        aspect="auto",
                    )
                    fig_hm.update_traces(
                        hovertemplate="<b>%{y} × %{x}</b><br>Revenue at Risk: ₹%{z:.2f}L<extra></extra>"
                    )
                    _apply_plotly_style(fig_hm, height=390, title=hm_title)
                    fig_hm.update_xaxes(title_text="", side="bottom")
                    fig_hm.update_yaxes(title_text="", showgrid=False)
                    fig_hm.update_coloraxes(colorbar_thickness=12)
                    st.plotly_chart(fig_hm, width="stretch", config={"displayModeBar": False})
                    if is_dedup:
                        st.caption("*Unique-customer deduplicated cell totals are non-additive across cells.")

            d3, d4 = st.columns([1.05, 1.0], gap="large")
            with d3:
                bins = [-0.01, 8.0, 15.0, 24.0, 1e9]
                labels = ["Fast<br>(<8h)", "Moderate<br>(8–15h)", "Slow<br>(15–24h)", "SLA Breach<br>(>24h)"]
                work = df.copy()
                work["res_bucket"] = pd.cut(work["resolution_time_hours"], bins=bins, labels=labels).astype(str)
                rb = (
                    work.groupby("res_bucket", as_index=False)
                    .agg(
                        Negative_Rate=("is_negative_flag", lambda s: _round_half_up(100.0 * s.mean(), 2)),
                        Repeat_Rate=("repeat_purchase_flag", lambda s: _round_half_up(100.0 * s.mean(), 2)),
                        Count=("feedback_id", "count"),
                    )
                )
                rb["order"] = rb["res_bucket"].map({lbl: i for i, lbl in enumerate(labels)})
                rb = rb.sort_values("order")
                fig_rb = go.Figure()
                fig_rb.add_trace(
                    go.Bar(
                        name="Negative Sentiment (%)",
                        x=rb["res_bucket"],
                        y=rb["Negative_Rate"],
                        marker_color=CRIMSON,
                        text=rb["Negative_Rate"].map(lambda v: f"{v:.1f}%"),
                        textposition="outside",
                        cliponaxis=False,
                        textfont=dict(size=11, color="#0F172A"),
                    )
                )
                fig_rb.add_trace(
                    go.Bar(
                        name="Repeat Purchase (%)",
                        x=rb["res_bucket"],
                        y=rb["Repeat_Rate"],
                        marker_color=NAVY,
                        text=rb["Repeat_Rate"].map(lambda v: f"{v:.1f}%"),
                        textposition="outside",
                        cliponaxis=False,
                        textfont=dict(size=11, color="#0F172A"),
                    )
                )
                _apply_plotly_style(fig_rb, height=370, title="Resolution Speed vs. Customer Outcomes")
                fig_rb.update_layout(
                    barmode="group",
                    title=dict(y=0.97, yref="container"),
                    margin=dict(l=12, r=16, t=72, b=36),
                    legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0, title=None),
                )
                fig_rb.update_yaxes(title_text="Percentage (%)", range=[0, 118])
                fig_rb.update_xaxes(title_text="", tickangle=0)
                st.plotly_chart(fig_rb, width="stretch", config={"displayModeBar": False})

            with d4:
                ch_df = summarize_by_dim(df, "channel").sort_values(risk_lakh_col, ascending=False)
                fig_ch = px.bar(
                    ch_df,
                    x="channel",
                    y=risk_lakh_col,
                    text=ch_df.apply(lambda r: f"₹{r[risk_lakh_col]:.2f}L<br>({r['Avg Resolution (hrs)']:.1f}h)", axis=1),
                    color_discrete_sequence=[STEEL],
                    custom_data=["Negative Rate (%)", "Avg Resolution (hrs)", "Mean CSAT"],
                )
                fig_ch.update_traces(
                    textposition="outside",
                    textfont=dict(size=11, color="#0F172A"),
                    hovertemplate=(
                        "<b>%{x}</b><br>"
                        "Revenue at Risk: ₹%{y:.2f}L<br>"
                        "Negative Rate: %{customdata[0]:.2f}%<br>"
                        "Avg Resolution: %{customdata[1]:.2f}h<br>"
                        "Mean CSAT: %{customdata[2]:.2f}<extra></extra>"
                    ),
                )
                _apply_plotly_style(fig_ch, height=350, title=f"Channel Exposure & Avg Resolution ({grain_short})")
                fig_ch.update_yaxes(title_text="₹ Lakhs", range=[0, float(ch_df[risk_lakh_col].max()) * 1.24])
                fig_ch.update_xaxes(title_text="")
                st.plotly_chart(fig_ch, width="stretch", config={"displayModeBar": False})

            st.markdown('<div class="section-heading">High-Risk Escalation Queue</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-sub">Prioritized negative feedback interactions sorted by customer revenue or ticket resolution time for operational follow-up.</div>',
                unsafe_allow_html=True,
            )
            q_col1, q_col2 = st.columns([2.2, 1.0])
            search_q = q_col1.text_input("Filter queue by keyword, customer ID, or issue", placeholder="e.g. Refund, C-00677, Marketplace")
            sort_by = q_col2.selectbox("Sort queue by", ["Customer Revenue (High to Low)", "Resolution Time (Longest First)"])

            neg_q = df[df["is_negative_flag"] == 1].copy()
            if search_q.strip():
                term = search_q.strip().lower()
                neg_q = neg_q[
                    neg_q["feedback_text_clean"].str.lower().str.contains(term, na=False)
                    | neg_q["customer_id"].str.lower().str.contains(term, na=False)
                    | neg_q["issue_category"].str.lower().str.contains(term, na=False)
                    | neg_q["channel"].str.lower().str.contains(term, na=False)
                ]
            sort_col = "customer_revenue_inr" if sort_by.startswith("Customer Revenue") else "resolution_time_hours"
            neg_q = neg_q.sort_values(sort_col, ascending=False).head(40)
            display_q = neg_q[
                [
                    "feedback_id", "customer_id", "channel", "issue_category",
                    "customer_revenue_inr", "resolution_time_hours", "csat_score", "feedback_text_clean",
                ]
            ].rename(
                columns={
                    "feedback_id": "ID",
                    "customer_id": "Customer",
                    "channel": "Channel",
                    "issue_category": "Issue",
                    "customer_revenue_inr": "Revenue",
                    "resolution_time_hours": "Resolution",
                    "csat_score": "CSAT",
                    "feedback_text_clean": "Customer Feedback",
                }
            )
            st.dataframe(
                display_q,
                width="stretch",
                hide_index=True,
                column_config={
                    "ID": st.column_config.TextColumn(width="small"),
                    "Customer": st.column_config.TextColumn(width="small"),
                    "Channel": st.column_config.TextColumn(width="medium"),
                    "Issue": st.column_config.TextColumn(width="medium"),
                    "Revenue": st.column_config.NumberColumn(format="₹%,.0f", width="small"),
                    "Resolution": st.column_config.NumberColumn(format="%.1f h", width="small"),
                    "CSAT": st.column_config.NumberColumn(format="%.1f", width="small"),
                    "Customer Feedback": st.column_config.TextColumn(width="large"),
                },
            )

    # =========================================================================
    # TAB 3: SEGMENTS & VOICE THEMES (Strictly InsightRetail)
    # =========================================================================
    if t3 is not None:
        with t3:
            st.markdown('<div class="section-heading">Behavioral Customer Personas (K-Means, k = 3)</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="section-sub">Segmented across 5 standardized behavioral metrics (multi-seed stability ARI = {mining["primary_feedback_segmentation"]["seed_stability"]["min_ari"]:.2f}; validated at unique-customer grain n = 1,114).</div>',
                unsafe_allow_html=True,
            )

            cl_df = summarize_by_dim(df, "cluster_persona")
            persona_styles = {
                "Slow-Resolution Churn-Risk Detractors": ("Cluster C0 · Priority Recovery", CRIMSON),
                "Satisfied One-Off / Passive Buyers": ("Cluster C1 · Repeat Conversion", AMBER),
                "Satisfied Repeat Champions": ("Cluster C2 · Retention Core", EMERALD),
            }
            p_cols = st.columns(3, gap="medium")
            ordered_personas = [
                "Slow-Resolution Churn-Risk Detractors",
                "Satisfied One-Off / Passive Buyers",
                "Satisfied Repeat Champions",
            ]
            for col_slot, p_name in zip(p_cols, ordered_personas):
                match = cl_df[cl_df["cluster_persona"] == p_name]
                tag, accent = persona_styles[p_name]
                if len(match) == 0:
                    col_slot.markdown(
                        f'<div class="persona-card" style="border-top-color:{accent};"><div class="persona-tag" style="color:{accent}">{tag}</div><div class="persona-name">{p_name}</div><div class="persona-k">Filtered out of active view</div></div>',
                        unsafe_allow_html=True,
                    )
                    continue
                row = match.iloc[0]
                r_val = row[risk_lakh_col]
                col_slot.markdown(
                    f"""
                    <div class="persona-card" style="border-top-color:{accent};">
                        <div class="persona-tag" style="color:{accent};">{tag}</div>
                        <div class="persona-name">{html.escape(p_name)}</div>
                        <div class="persona-grid">
                            <div><div class="persona-k">Interactions</div><div class="persona-v">{int(row['Feedbacks']):,} ({row['Share (%)']:.1f}%)</div></div>
                            <div><div class="persona-k">Revenue at Risk</div><div class="persona-v">₹{r_val:.2f}L</div></div>
                            <div><div class="persona-k">Mean CSAT</div><div class="persona-v">{row['Mean CSAT']:.2f} / 5.00</div></div>
                            <div><div class="persona-k">Avg Resolution</div><div class="persona-v">{row['Avg Resolution (hrs)']:.2f} hrs</div></div>
                            <div><div class="persona-k">Negative Rate</div><div class="persona-v">{row['Negative Rate (%)']:.1f}%</div></div>
                            <div><div class="persona-k">Repeat Rate</div><div class="persona-v">{row['Repeat Rate (%)']:.1f}%</div></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

            n1, n2 = st.columns([1.05, 1.15], gap="large")
            with n1:
                top_df = summarize_by_dim(df, "topic_label").sort_values("Share (%)", ascending=True)
                topic_colors = [_severity_color(v) for v in top_df["Negative Rate (%)"]]
                fig_top = go.Figure(
                    go.Bar(
                        x=top_df["Share (%)"],
                        y=top_df["topic_label"],
                        orientation="h",
                        marker=dict(color=topic_colors, line=dict(width=0)),
                        text=top_df.apply(lambda r: f"{r['Share (%)']:.1f}% · ₹{r[risk_lakh_col]:.2f}L", axis=1),
                        textposition="outside",
                        cliponaxis=False,
                        textfont=dict(size=11, color="#0F172A"),
                        customdata=top_df[["Negative Rate (%)", "Mean CSAT", risk_lakh_col]].to_numpy(),
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "Topic Share: %{x:.2f}%<br>"
                            "Revenue at Risk: ₹%{customdata[2]:.2f}L<br>"
                            "Negative Rate: %{customdata[0]:.2f}%<br>"
                            "Mean CSAT: %{customdata[1]:.2f}<extra></extra>"
                        ),
                    )
                )
                _apply_plotly_style(fig_top, height=380, title="Discovered Voice Themes — Share & Exposure (NMF, k = 8)")
                fig_top.update_layout(margin=dict(l=12, r=92, t=42, b=16), showlegend=False)
                fig_top.update_xaxes(title_text="Topic Share (%)", range=[0, float(top_df["Share (%)"].max()) * 1.55])
                fig_top.update_yaxes(title_text="", showgrid=False)
                st.plotly_chart(fig_top, width="stretch", config={"displayModeBar": False})

            with n2:
                st.markdown('<div class="section-heading" style="margin-top:0.15rem;margin-bottom:0.55rem;">Voice Theme Scorecard</div>', unsafe_allow_html=True)
                sc_sorted = top_df.sort_values(risk_lakh_col, ascending=False)
                sc_rows_html = "".join(
                    f"<tr>"
                    f"<td style='font-weight:500;'>{html.escape(str(r['topic_label']))}</td>"
                    f"<td class='num'>{r['Share (%)']:.1f}%</td>"
                    f"<td class='num'>{r['Negative Rate (%)']:.1f}%</td>"
                    f"<td class='num'>{r['Avg Resolution (hrs)']:.1f}h</td>"
                    f"<td class='num'>{r['Mean CSAT']:.2f}</td>"
                    f"<td class='num' style='font-weight:600;color:#0F172A;'>₹{r[risk_lakh_col]:.2f}L</td>"
                    f"</tr>"
                    for _, r in sc_sorted.iterrows()
                )
                st.markdown(
                    f"""
                    <div class="cvi-table-wrap">
                        <table class="cvi-table">
                            <thead>
                                <tr>
                                    <th>Voice Theme</th>
                                    <th class="num">Share</th>
                                    <th class="num">Neg %</th>
                                    <th class="num">Avg Res</th>
                                    <th class="num">CSAT</th>
                                    <th class="num">Risk (₹L)</th>
                                </tr>
                            </thead>
                            <tbody>{sc_rows_html}</tbody>
                        </table>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown('<div class="section-heading">NLP Model Quality & Governance</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-sub">Leakage-free text-only validation on InsightRetail feedback (5-fold GroupKFold by normalized text hash; Rating and CSAT excluded).</div>',
                unsafe_allow_html=True,
            )
            m1, m2 = st.columns([1.08, 1.0], gap="large")
            with m1:
                gkf = sent_audit["group_5fold_cv_by_text_hash"]
                short_model_names = {
                    "TF-IDF + Logistic Regression": "LogReg (TF-IDF)",
                    "TF-IDF + Linear SVM": "Linear SVM (TF-IDF)",
                    "TF-IDF + Multinomial NB": "Multinomial NB",
                    "VADER Lexicon": "VADER Lexicon",
                }
                sent_html_rows = ""
                for m in ("TF-IDF + Logistic Regression", "TF-IDF + Linear SVM", "TF-IDF + Multinomial NB", "VADER Lexicon"):
                    is_sel = m == sent_audit["selected_model"]
                    pill = '<span class="status-pill status-selected">Selected</span>' if is_sel else '<span class="status-pill status-bench">Benchmark</span>'
                    sent_html_rows += (
                        f"<tr>"
                        f"<td style='font-weight:500;'>{html.escape(short_model_names[m])}</td>"
                        f"<td class='num'>{gkf[m]['accuracy']:.4f}</td>"
                        f"<td class='num'>{gkf[m]['macro_f1']:.4f}</td>"
                        f"<td class='num'>{gkf[m]['weighted_f1']:.4f}</td>"
                        f"<td class='num'>{pill}</td>"
                        f"</tr>"
                    )
                st.markdown(
                    f"""
                    <div class="cvi-table-wrap">
                        <table class="cvi-table">
                            <thead>
                                <tr>
                                    <th>Sentiment Model</th>
                                    <th class="num">Accuracy</th>
                                    <th class="num">Macro-F1</th>
                                    <th class="num">Wt-F1</th>
                                    <th class="num">Status</th>
                                </tr>
                            </thead>
                            <tbody>{sent_html_rows}</tbody>
                        </table>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with m2:
                sel_t = topic_audit["selected_model"]
                lda_t = topic_audit["lda_k8_comparison"]
                topic_html_rows = (
                    f"<tr>"
                    f"<td style='font-weight:500;'>NMF (TF-IDF, k=8)</td>"
                    f"<td class='num'>{sel_t['nmi_vs_issue_category']:.4f}</td>"
                    f"<td class='num'>{sel_t['ari_vs_issue_category']:.4f}</td>"
                    f"<td class='num'>{sel_t['hungarian_purity_vs_issue']*100:.1f}%</td>"
                    f"<td class='num'><span class='status-pill status-selected'>Selected</span></td>"
                    f"</tr>"
                    f"<tr>"
                    f"<td style='font-weight:500;'>LDA (Count, k=8)</td>"
                    f"<td class='num'>{lda_t['nmi_vs_issue_category']:.4f}</td>"
                    f"<td class='num'>{lda_t['ari_vs_issue_category']:.4f}</td>"
                    f"<td class='num'>{lda_t['hungarian_purity_vs_issue']*100:.1f}%</td>"
                    f"<td class='num'><span class='status-pill status-bench'>Baseline</span></td>"
                    f"</tr>"
                )
                st.markdown(
                    f"""
                    <div class="cvi-table-wrap">
                        <table class="cvi-table">
                            <thead>
                                <tr>
                                    <th>Topic Model</th>
                                    <th class="num">NMI</th>
                                    <th class="num">ARI</th>
                                    <th class="num">Purity</th>
                                    <th class="num">Status</th>
                                </tr>
                            </thead>
                            <tbody>{topic_html_rows}</tbody>
                        </table>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="governance-note">'
                    '<strong>Transparency Disclosure:</strong> Supervised TF-IDF models achieve 1.0000 GroupKFold Macro-F1 because the supplied '
                    'feedback follows a compact 51-word template. Production rollout requires retraining on organic multi-channel customer text.'
                    "</div>",
                    unsafe_allow_html=True,
                )

    # =========================================================================
    # TAB 4: ACTION PLAYBOOK & SCENARIO MODELER
    # =========================================================================
    if t4 is not None:
        with t4:
            neg_cells = build_risk_treemap_frame(df, is_dedup=is_dedup)
            if len(neg_cells) > 0:
                tree_title = (
                    "Negative Sentiment Risk Concentration: Segment × Voice Theme (Dedup*, ₹ Lakhs)"
                    if is_dedup
                    else "Negative Sentiment Risk Concentration: Segment × Voice Theme (Record, ₹ Lakhs)"
                )
                fig_tree = px.treemap(
                    neg_cells,
                    path=["cluster_persona", "topic_label"],
                    values="Active_Rev_Lakhs",
                    color="Avg_Res_Hrs",
                    color_continuous_scale=["#DBEAFE", "#FDE68A", "#F87171", CRIMSON],
                )
                fig_tree.update_traces(
                    root_color="#F8FAFC",
                    marker=dict(cornerradius=4, line=dict(width=2, color="#FFFFFF")),
                    pathbar=dict(visible=False),
                    texttemplate="<b>%{label}</b><br>₹%{value:.2f}L",
                    hovertemplate="<b>%{label}</b><br>Revenue at Risk: ₹%{value:.2f}L<extra></extra>",
                )
                _apply_plotly_style(fig_tree, height=370, title=tree_title)
                fig_tree.update_layout(margin=dict(l=4, r=4, t=42, b=8))
                fig_tree.update_coloraxes(colorbar_title="Avg Res (h)", colorbar_thickness=12)
                st.plotly_chart(fig_tree, width="stretch", theme=None, config={"displayModeBar": False})
                if is_dedup:
                    st.caption("*Unique-customer deduplicated cell totals are non-additive across cells.")

            st.markdown('<div class="section-heading">Interactive Scenario Modeler</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-sub">Illustrative non-causal sensitivity estimates based on observed cross-sectional associations. Validate realized impact through controlled operational pilots.</div>',
                unsafe_allow_html=True,
            )

            sc_left, sc_right = st.columns([1.0, 1.2], gap="large")
            with sc_left:
                recovery_pct = st.slider("Assumed SLA Recovery Share of Active Revenue at Risk (%)", 5, 50, 25, 5)
                c1_conv_pct = st.slider("Assumed Cluster C1 Passive-Buyer Repeat Conversion (%)", 5, 40, 20, 5)
            scen = compute_sensitivity_scenario(df, kpis, recovery_pct=recovery_pct, c1_conv_pct=c1_conv_pct)
            sla_val = scen["projected_dedup_saved"] if is_dedup else scen["projected_rec_saved"]
            sla_alt = scen["projected_rec_saved"] if is_dedup else scen["projected_dedup_saved"]
            c1_rev = scen["c1_incremental_dedup_rev"] if is_dedup else scen["c1_incremental_rec_rev"]

            with sc_right:
                m_a, m_b = st.columns(2, gap="medium")
                m_a.markdown(
                    _kpi_card_html(
                        "Illustrative Protected Revenue",
                        f"₹{sla_val/1e5:.2f}L",
                        f"Alternate grain: ₹{sla_alt/1e5:.2f}L",
                        "ok",
                    ),
                    unsafe_allow_html=True,
                )
                m_b.markdown(
                    _kpi_card_html(
                        "Illustrative Repeat Rate Lift",
                        f"+{scen['repeat_rate_lift_pp']:.2f} pp",
                        f"To {scen['projected_repeat_rate_pct']:.2f}% (+{scen['converted_c1_records']} repeats · ₹{c1_rev/1e5:.2f}L)",
                        "ok",
                    ),
                    unsafe_allow_html=True,
                )

            st.markdown('<div class="section-heading">Prioritized Management Action Playbook</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-sub">Six evidence-backed initiatives connecting operational root causes, customer segments, and voice themes to measurable targets.</div>',
                unsafe_allow_html=True,
            )

            # Render 2-column executive initiative cards instead of a cramped dataframe
            for i in range(0, len(recs), 2):
                row_cols = st.columns(2, gap="medium")
                for col_slot, rec in zip(row_cols, recs[i : i + 2]):
                    prio = rec["priority"]
                    badge_cls = "priority-p1" if prio == "P1" else ("priority-p2" if prio == "P2" else "")
                    col_slot.markdown(
                        f"""
                        <div class="action-card">
                            <div class="action-header">
                                <span class="priority-badge {badge_cls}">{html.escape(prio)}</span>
                                <span class="owner-pill">{html.escape(rec['owner'])}</span>
                            </div>
                            <div class="action-title">{html.escape(rec['title'])}</div>
                            <div class="action-row"><strong>Target:</strong> {html.escape(rec['target_segment'])}</div>
                            <div class="action-row"><strong>Evidence:</strong> {html.escape(rec['evidence'])}</div>
                            <div class="action-row"><strong>Action:</strong> {html.escape(rec['recommended_action'])}</div>
                            <div class="action-row"><strong>Expected Impact:</strong> {html.escape(rec['expected_kpi_impact'])}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            ex1, ex2, _ = st.columns([1, 1, 2])
            ex1.download_button(
                "Export Filtered Records (CSV)",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="insightretail_customer_voice_filtered.csv",
                mime="text/csv",
                width="stretch",
            )
            ex2.download_button(
                "Export Action Playbook (CSV)",
                data=pd.DataFrame(recs).to_csv(index=False).encode("utf-8"),
                file_name="insightretail_action_playbook.csv",
                mime="text/csv",
                width="stretch",
            )


if __name__ == "__main__":
    main()
