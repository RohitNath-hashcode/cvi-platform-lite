"""Comprehensive verification suite for InsightRetail India CVI Platform (Lite).

Validates compilation, strict InsightRetail-only scope (zero external dataset
influence), ETL data quality, SQLite star schema integrity, K-Means & NLP parity
against the Project Workbook, and Dashboard dual-grain & scenario calculations.
"""

from __future__ import annotations

import json
import py_compile
import sqlite3
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common_utils import CLIENT_WORKBOOK, CURATED_CSV, OUT_TABLES_DIR, STAGED_CSV, WAREHOUSE_DB
from src.nlp_preprocessing import preprocess_text


def test_compile_all_python_modules() -> None:
    py_files = (
        list((PROJECT_ROOT / "src").glob("*.py"))
        + list((PROJECT_ROOT / "app").glob("*.py"))
        + list((PROJECT_ROOT / "tests").glob("*.py"))
    )
    assert len(py_files) >= 8
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)


def test_zero_external_dataset_references_in_codebase() -> None:
    forbidden = ("flipkart", "twitter", "layer 2", "archive (1)", "archive (2)", "challenger")
    scan_files = (
        list((PROJECT_ROOT / "src").glob("*.py"))
        + list((PROJECT_ROOT / "sql").glob("*.sql"))
        + list((PROJECT_ROOT / "app").glob("*.py"))
        + list(OUT_TABLES_DIR.glob("*.json"))
    )
    hits = []
    for path in scan_files:
        content = path.read_text(encoding="utf-8").lower()
        found = [tok for tok in forbidden if tok in content]
        if found:
            hits.append((str(path.relative_to(PROJECT_ROOT)), found))
    assert hits == [], f"Unexpected out-of-scope references found: {hits}"


def test_etl_quality_and_raw_immutability() -> None:
    raw = pd.read_excel(CLIENT_WORKBOOK, sheet_name="Customer Voice", engine="openpyxl")
    staged = pd.read_csv(STAGED_CSV)
    cur = pd.read_csv(CURATED_CSV)

    assert raw.shape == (2400, 15)
    assert staged.shape == (2400, 19)
    assert cur.shape == (2400, 32)
    assert int(cur.isna().sum().sum()) == 0

    for col in raw.columns:
        assert cur[col].astype(str).tolist() == raw[col].astype(str).tolist(), f"Raw column mutated: {col}"

    assert int(cur["had_double_word_artifact"].sum()) == 298
    assert int(cur["order_repeat_mismatch_flag"].sum()) == 1050
    assert int(cur["resolution_outlier_iqr_flag"].sum()) == 12
    assert int(cur["normalized_text_hash"].nunique()) == 1590
    assert int(cur["Customer_ID"].nunique()) == 1114


def test_warehouse_integrity_and_kpi_parity() -> None:
    conn = sqlite3.connect(f"file:{WAREHOUSE_DB.resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        assert conn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
        assert len(conn.execute("PRAGMA foreign_key_check;").fetchall()) == 0

        joined_n = conn.execute(
            """
            SELECT COUNT(*) FROM fact_customer_feedback f
            JOIN dim_customer c ON f.customer_key = c.customer_key
            JOIN dim_geography g ON f.geography_key = g.geography_key
            JOIN dim_channel ch ON f.channel_key = ch.channel_key
            JOIN dim_product p ON f.product_key = p.product_key
            JOIN dim_issue i ON f.issue_key = i.issue_key
            JOIN dim_sentiment s ON f.sentiment_key = s.sentiment_key
            """
        ).fetchone()[0]
        assert joined_n == 2400

        ov = dict(conn.execute("SELECT * FROM vw_kpi_overall").fetchone())
        assert ov["total_feedbacks"] == 2400
        assert ov["unique_customers"] == 1114
        assert ov["unique_negative_customers"] == 460
        assert ov["negative_sentiment_rate_pct"] == 24.04
        assert ov["record_repeat_rate_pct"] == 57.46
        assert ov["customer_any_repeat_rate_pct"] == 76.75
        assert ov["avg_resolution_time_hours"] == 11.26
        assert ov["mean_csat"] == 3.46
        assert ov["sla_24h_breach_rate_pct"] == 2.63
        assert abs(ov["record_revenue_at_risk_inr"] - 3703115.01) <= 0.01
        assert abs(ov["customer_dedup_revenue_at_risk_inr"] - 2852448.28) <= 0.01

        high_tier = dict(
            conn.execute("SELECT * FROM vw_kpi_by_revenue_tier WHERE revenue_tier = 'High'").fetchone()
        )
        assert high_tier["mean_csat"] == 3.37
        assert abs(high_tier["record_revenue_at_risk_inr"] - 2092459.12) <= 0.01

        nulls = conn.execute(
            """
            SELECT COUNT(*) FROM fact_customer_feedback
            WHERE cluster_id IS NULL OR cluster_persona IS NULL
               OR predicted_sentiment IS NULL OR topic_id IS NULL OR topic_label IS NULL
            """
        ).fetchone()[0]
        assert nulls == 0
    finally:
        conn.close()


def test_mining_stability_and_cluster_reconciliation() -> None:
    mining = json.loads((OUT_TABLES_DIR / "mining_results.json").read_text(encoding="utf-8"))
    prim = mining["primary_feedback_segmentation"]
    assert prim["selected_k"] == 3
    assert prim["seed_stability"]["min_ari"] == 1.0

    profiles = prim["cluster_profiles"]
    assert len(profiles) == 3
    total_cluster_risk = round(sum(p["record_revenue_at_risk_inr"] for p in profiles), 2)
    assert abs(total_cluster_risk - 3703115.01) <= 0.02
    assert abs(profiles[0]["record_revenue_at_risk_inr"] - 3558367.04) <= 0.02

    sens = mining["customer_grain_sensitivity"]
    assert sens["seed_stability"]["min_ari"] >= 0.85

    top_neg = mining["association_lift_mining"]["Negative_Sentiment"]["top_operational_lift_rules"][0]
    assert top_neg["lift"] >= 4.0
    assert top_neg["fdr_q_value"] < 0.05


def test_nlp_negation_leakage_and_topic_parity() -> None:
    assert "not" in preprocess_text("Product quality is not good", mode="sentiment").split()
    assert "never" in preprocess_text("Order never delivered", mode="sentiment").split()
    assert "nahi" in preprocess_text("Refund abhi tak nahi mila", mode="sentiment").split()
    assert "not" in preprocess_text("Support isn't helpful", mode="sentiment").split()

    sent = json.loads((OUT_TABLES_DIR / "nlp_sentiment_audit.json").read_text(encoding="utf-8"))
    assert sent["leakage_checks"]["rating_and_csat_excluded"] is True
    assert sent["leakage_checks"]["max_text_hash_fold_overlap"] == 0
    assert sent["group_5fold_cv_by_text_hash"]["TF-IDF + Logistic Regression"]["macro_f1"] == 1.0

    topic = json.loads((OUT_TABLES_DIR / "nlp_topic_audit.json").read_text(encoding="utf-8"))
    assert topic["selected_model"]["k"] == 8
    assert topic["selected_model"]["nmi_vs_issue_category"] >= 0.70
    assert topic["selected_model"]["hungarian_purity_vs_issue"] >= 0.75
    assert abs(topic["topic_share_sum_pct"] - 100.0) <= 0.1


def test_dashboard_logic_dual_grain_and_playbook() -> None:
    import app.dashboard as dash

    df = dash.load_fact_joined()
    assert len(df) == 2400

    kpis = dash.compute_filtered_kpis(df)
    assert kpis["neg_rate"] == 24.04
    assert kpis["rec_repeat"] == 57.46
    assert kpis["cust_repeat"] == 76.75
    assert abs(kpis["rec_rev_risk"] - 3703115.01) <= 0.01
    assert abs(kpis["dedup_rev_risk"] - 2852448.28) <= 0.01

    hm_rec = dash.build_issue_channel_heatmap_matrix(df, is_dedup=False)
    hm_dedup = dash.build_issue_channel_heatmap_matrix(df, is_dedup=True)
    assert abs(hm_rec.to_numpy().sum() - 37.03) <= 0.08
    assert hm_dedup.to_numpy().sum() < hm_rec.to_numpy().sum()

    tm_rec = dash.build_risk_treemap_frame(df, is_dedup=False)
    tm_dedup = dash.build_risk_treemap_frame(df, is_dedup=True)
    assert abs(tm_rec["Active_Rev_Risk"].sum() - 3703115.01) <= 0.02
    assert tm_dedup["Active_Rev_Risk"].sum() < tm_rec["Active_Rev_Risk"].sum()

    sc20 = dash.compute_sensitivity_scenario(df, kpis, recovery_pct=25, c1_conv_pct=20)
    sc40 = dash.compute_sensitivity_scenario(df, kpis, recovery_pct=25, c1_conv_pct=40)
    assert sc40["converted_c1_records"] > sc20["converted_c1_records"]
    assert sc40["repeat_rate_lift_pp"] > sc20["repeat_rate_lift_pp"]

    recs = json.loads((OUT_TABLES_DIR / "recommendations.json").read_text(encoding="utf-8"))
    assert len(recs) == 6
    assert "3.37" in recs[1]["evidence"] and "3.37" in recs[1]["expected_kpi_impact"]


def test_streamlit_apptest_renders_all_tabs_and_grain_toggle() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "dashboard.py"), default_timeout=30)
    at.run()
    assert len(at.exception) == 0, f"Dashboard render exceptions: {at.exception}"
    assert len(at.error) == 0, f"Dashboard render errors: {at.error}"
    assert [t.label for t in at.tabs] == [
        "Executive Overview",
        "Operations & Hotspots",
        "Segments & Voice Themes",
        "Action Playbook & Modeler",
    ]
    # Toggle to Unique Customer (Deduplicated) grain and verify clean re-render
    at.sidebar.radio[0].set_value("Unique Customer (Deduplicated)").run()
    assert len(at.exception) == 0, f"Dashboard dedup toggle exceptions: {at.exception}"
    assert at.sidebar.radio[0].value == "Unique Customer (Deduplicated)"

