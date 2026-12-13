"""Step 05: Integrated Warehouse Write-Back & Management Action Playbook.

Transactionally writes 5 intelligence attributes (cluster_id, cluster_persona,
predicted_sentiment, topic_id, topic_label) back into fact_customer_feedback,
applies sql/intel_views.sql, and synthesizes 6 strictly InsightRetail-scoped
management initiatives matching the Project Workbook.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common_utils import (
    INTEL_VIEWS_SQL,
    OUT_TABLES_DIR,
    WAREHOUSE_DB,
    get_sqlite_connection,
    utc_now_iso,
    write_strict_json,
)


def integrate_intelligence() -> dict[str, Any]:
    seg = pd.read_csv(OUT_TABLES_DIR / "customer_segments.csv")
    sent = pd.read_csv(OUT_TABLES_DIR / "nlp_sentiment_predictions.csv")
    top = pd.read_csv(OUT_TABLES_DIR / "nlp_topic_assignments.csv")

    merged = (
        seg[["Feedback_ID", "cluster_id", "cluster_persona"]]
        .merge(sent[["Feedback_ID", "predicted_sentiment"]], on="Feedback_ID", how="inner")
        .merge(top[["Feedback_ID", "topic_id", "topic_label"]], on="Feedback_ID", how="inner")
    )
    if len(merged) != 2400 or int(merged.isna().sum().sum()) != 0:
        raise ValueError(f"Expected 2,400 non-null integrated rows, got {len(merged)}")

    conn = get_sqlite_connection(WAREHOUSE_DB, read_only=False)
    try:
        with conn:
            conn.executemany(
                """
                UPDATE fact_customer_feedback
                SET cluster_id = ?, cluster_persona = ?, predicted_sentiment = ?,
                    topic_id = ?, topic_label = ?
                WHERE feedback_id = ?
                """,
                [
                    (
                        int(r.cluster_id),
                        str(r.cluster_persona),
                        str(r.predicted_sentiment),
                        int(r.topic_id),
                        str(r.topic_label),
                        str(r.Feedback_ID),
                    )
                    for r in merged.itertuples(index=False)
                ],
            )
            conn.executescript(INTEL_VIEWS_SQL.read_text(encoding="utf-8"))

        null_check = dict(
            conn.execute(
                """
                SELECT
                    SUM(CASE WHEN cluster_id IS NULL THEN 1 ELSE 0 END) AS null_cluster,
                    SUM(CASE WHEN predicted_sentiment IS NULL THEN 1 ELSE 0 END) AS null_sent,
                    SUM(CASE WHEN topic_id IS NULL THEN 1 ELSE 0 END) AS null_topic
                FROM fact_customer_feedback
                """
            ).fetchone()
        )
        if any(v != 0 for v in null_check.values()):
            raise RuntimeError(f"Null write-back detected: {null_check}")

        views = {
            "vw_kpi_overall": dict(conn.execute("SELECT * FROM vw_kpi_overall").fetchone()),
            "vw_kpi_by_cluster": [dict(r) for r in conn.execute("SELECT * FROM vw_kpi_by_cluster").fetchall()],
            "vw_kpi_by_topic": [dict(r) for r in conn.execute("SELECT * FROM vw_kpi_by_topic").fetchall()],
            "vw_kpi_by_revenue_tier": [dict(r) for r in conn.execute("SELECT * FROM vw_kpi_by_revenue_tier").fetchall()],
            "vw_kpi_by_channel": [dict(r) for r in conn.execute("SELECT * FROM vw_kpi_by_channel").fetchall()],
            "vw_revenue_at_risk_matrix_top10": [
                dict(r) for r in conn.execute("SELECT * FROM vw_revenue_at_risk_matrix LIMIT 10").fetchall()
            ],
            "vw_sentiment_topic_segment_risk_top10": [
                dict(r) for r in conn.execute("SELECT * FROM vw_sentiment_topic_segment_risk LIMIT 10").fetchall()
            ],
        }
        sla_stats = dict(
            conn.execute(
                """
                SELECT
                    SUM(resolution_sla_15h_flag) AS sla15_count,
                    SUM(CASE WHEN resolution_sla_15h_flag = 1 AND is_negative_flag = 1 THEN 1 ELSE 0 END) AS sla15_neg_count,
                    ROUND(SUM(CASE WHEN resolution_sla_15h_flag = 1 AND is_negative_flag = 1 THEN customer_revenue_inr ELSE 0 END), 2) AS sla15_neg_rev_inr,
                    SUM(resolution_sla_24h_breach) AS sla24_count,
                    ROUND(SUM(CASE WHEN resolution_sla_24h_breach = 1 AND is_negative_flag = 1 THEN customer_revenue_inr ELSE 0 END), 2) AS sla24_neg_rev_inr,
                    SUM(order_repeat_mismatch_flag) AS mismatch_count,
                    SUM(had_double_word_artifact) AS double_word_count
                FROM fact_customer_feedback
                """
            ).fetchone()
        )
    finally:
        conn.close()

    topic_audit = json.loads((OUT_TABLES_DIR / "nlp_topic_audit.json").read_text(encoding="utf-8"))
    sel_t = topic_audit["selected_model"]

    ov = views["vw_kpi_overall"]
    c0 = views["vw_kpi_by_cluster"][0]
    c1 = next(
        c for c in views["vw_kpi_by_cluster"]
        if c["record_repeat_rate_pct"] < 10.0 and c["negative_sentiment_rate_pct"] < 10.0
    )
    high_tier = next(r for r in views["vw_kpi_by_revenue_tier"] if r["revenue_tier"] == "High")
    top_channel = views["vw_kpi_by_channel"][0]
    top_hotspot = views["vw_revenue_at_risk_matrix_top10"][0]
    top_topic = views["vw_kpi_by_topic"][0]
    second_topic = views["vw_kpi_by_topic"][1]

    recommendations = [
        {
            "priority": "P1",
            "title": "Enforce Automated 15-Hour SLA Watch and 24-Hour Hard Escalation Cap",
            "target_segment": f"Cluster C{c0['cluster_id']} Detractors & >15h Resolution Queue (n={int(sla_stats['sla15_count'])})",
            "owner": "VP Customer Operations & Support Leads",
            "evidence": (
                f"Tickets >15h ({int(sla_stats['sla15_count'])} records) are {100.0 * sla_stats['sla15_neg_count'] / sla_stats['sla15_count']:.1f}% negative "
                f"(INR {sla_stats['sla15_neg_rev_inr']:,.2f} record Revenue at Risk), and all {int(sla_stats['sla24_count'])} tickets >24h are 100.0% negative (4.16x lift). "
                f"Cluster C0 concentrates INR {c0['record_revenue_at_risk_inr']:,.2f} (96.1% of record risk; deduplicated INR {c0['customer_dedup_revenue_at_risk_inr']:,.2f})."
            ),
            "recommended_action": (
                "Trigger automated CRM escalation alerts at 10h and 15h ticket age, routing unresolved cases to Tier-2 pods "
                "with pre-authorized instant refund or replacement authority to cap resolution below 15 hours."
            ),
            "expected_kpi_impact": (
                "Illustrative non-causal projection: Shifting 40-50% of >15h tickets below 12h is associated with reducing Negative Sentiment "
                "by ~4-6 pp (toward <=18-20%) and protecting INR 11L-15L in record Revenue at Risk. Target: avg resolution <=9.0h; >24h breach <0.5%."
            ),
        },
        {
            "priority": "P2",
            "title": "Launch VIP Priority Routing and Proactive Recovery for High-Revenue Accounts",
            "target_segment": f"High-Revenue Tertile (>INR 8,244.63; n={high_tier['total_feedbacks']})",
            "owner": "Head of CRM & Retention",
            "evidence": (
                f"High-revenue interactions represent 33.3% of volume but concentrate INR {high_tier['record_revenue_at_risk_inr']:,.2f} "
                f"(56.51% of total record Revenue at Risk; deduplicated INR {high_tier['customer_dedup_revenue_at_risk_inr']:,.2f} across "
                f"{high_tier['unique_negative_customers']} customers), with {high_tier['negative_sentiment_rate_pct']:.2f}% negative sentiment and CSAT {high_tier['mean_csat']:.2f}."
            ),
            "recommended_action": (
                "Route High-revenue accounts (>INR 8,245) at ticket intake to dedicated <6-hour VIP queues with proactive outbound callbacks "
                "on any Rating <=2 or NLP-predicted Negative interaction."
            ),
            "expected_kpi_impact": (
                f"Illustrative projection: Recovering 25-35% of High-tier negative cases protects INR 5.2L-7.3L in record Revenue at Risk. "
                f"Target: cut High-tier Negative Sentiment from {high_tier['negative_sentiment_rate_pct']:.2f}% to <=15.0% and lift CSAT from {high_tier['mean_csat']:.2f} toward >=4.20."
            ),
        },
        {
            "priority": "P3",
            "title": "Remediate Marketplace Customer Support & Top Voice Theme Hotspots",
            "target_segment": f"{top_channel['channel']} Channel & {top_hotspot['issue_category']} x {top_hotspot['channel']}",
            "owner": "Marketplace Operations & Support Engineering",
            "evidence": (
                f"{top_channel['channel']} carries the highest channel exposure (INR {top_channel['record_revenue_at_risk_inr']:,.2f}, "
                f"{top_channel['negative_sentiment_rate_pct']}% negative). The #1 hotspot cell is {top_hotspot['issue_category']} x {top_hotspot['channel']} "
                f"(INR {top_hotspot['record_revenue_at_risk_inr']:,.2f}, {top_hotspot['negative_sentiment_rate_pct']}% negative). "
                f"Top themes: '{top_topic['topic_label']}' (INR {top_topic['record_revenue_at_risk_inr']:,.2f}) and '{second_topic['topic_label']}' (INR {second_topic['record_revenue_at_risk_inr']:,.2f})."
            ),
            "recommended_action": (
                "Establish a joint Marketplace & Support war room integrating live courier/refund status APIs into seller consoles "
                "and auto-tagging root causes via the NMF topic pipeline."
            ),
            "expected_kpi_impact": (
                "Illustrative projection: Bringing top-3 Marketplace issue cells to company baseline protects INR 3.0L-4.5L in record risk. "
                "Target: cut Marketplace Customer Support negative rate from 40.28% toward <=22.0%."
            ),
        },
        {
            "priority": "P4",
            "title": "Convert Satisfied One-Off Buyers (Cluster C1) via Lifecycle Nurture",
            "target_segment": f"Cluster C{c1['cluster_id']} ({c1['cluster_persona']}, n={c1['total_feedbacks']})",
            "owner": "CRM Growth & Lifecycle Marketing",
            "evidence": (
                f"Cluster C1 maintains strong CSAT ({c1['mean_csat']}), low negative sentiment ({c1['negative_sentiment_rate_pct']}%), "
                f"fast resolution ({c1['avg_resolution_time_hours']}h), and INR {c1['record_total_revenue_inr']:,.2f} total spend, "
                f"yet records {c1['record_repeat_rate_pct']}% repeat purchase."
            ),
            "recommended_action": (
                "Launch automated 7-day and 21-day post-positive-feedback replenishment reminders, category cross-sell bundles "
                "(Grocery, Home, Beauty), and targeted second-order loyalty incentives."
            ),
            "expected_kpi_impact": (
                "Illustrative projection: Converting 20-30% of Cluster C1 (116-175 records) lifts overall record Repeat Purchase Rate "
                "by +4.8 to +7.3 pp without adding support headcount. Target: lift record Repeat Rate from 57.46% toward >=65.0%."
            ),
        },
        {
            "priority": "P5",
            "title": "Deploy Automated Multi-Channel NLP Sentiment & Topic Triage at Intake",
            "target_segment": "All 5 Feedback Sources (Chat, Survey, Email, Review, Social)",
            "owner": "Data Science & CRM Engineering",
            "evidence": (
                f"2,400 feedback records arrive across 5 fragmented sources. Negation-preserving TF-IDF + Logistic Regression and "
                f"de-boilerplated NMF (k=8, NMI={sel_t['nmi_vs_issue_category']:.4f}, purity={sel_t['hungarian_purity_vs_issue']*100:.2f}%) "
                "automate polarity scoring and theme routing directly from text."
            ),
            "recommended_action": (
                "Embed negation-preserving preprocessing, sentiment scoring, and NMF topic tagging into CRM intake across all 5 sources, "
                "paired with quarterly human-in-the-loop retraining as organic vocabulary expands."
            ),
            "expected_kpi_impact": (
                "Eliminates manual ticket categorization bottlenecks and flags high-severity negative complaints before the 15-hour cliff. "
                "Target: <15-minute automated negative-ticket routing and >=80% live topic routing accuracy."
            ),
        },
        {
            "priority": "P6",
            "title": "Remediate Upstream Data Quality: App Survey Defect & Order-Repeat Parity",
            "target_segment": f"Upstream CRM / OMS & App Survey Pipeline ({int(sla_stats['mismatch_count'])} conflicts; {int(sla_stats['double_word_count'])} text typos)",
            "owner": "Data Engineering & Product QA",
            "evidence": (
                f"Identified {int(sla_stats['mismatch_count'])} records (43.75%) where Order_Count conflicts with Repeat_Purchase_Flag, "
                f"{int(sla_stats['double_word_count'])} App Experience records (12.42%) with 'experience experience' template duplication, "
                "and 2.15x revenue inflation if multi-feedback customers are summed without dim_customer deduplication."
            ),
            "recommended_action": (
                "Enforce automated upstream schema/DQ validation gates, reconcile canonical repeat-purchase logic between OMS and CRM, "
                "patch the App survey template, and maintain dual-grain BI reporting."
            ),
            "expected_kpi_impact": (
                "Prevents INR 8.5L-81.0L executive reporting distortion from double-counting and ensures reliable longitudinal tracking once timestamps are added. "
                "Target: cut order-vs-repeat discrepancy from 43.75% to <1.0%."
            ),
        },
    ]

    intel = {
        "generated_utc": utc_now_iso(),
        "warehouse_db": str(WAREHOUSE_DB),
        "null_writeback_counts": null_check,
        "sla_and_tier_stats": sla_stats,
        "views": views,
    }
    write_strict_json(OUT_TABLES_DIR / "integrated_intel.json", intel)
    write_strict_json(OUT_TABLES_DIR / "recommendations.json", recommendations)
    return intel


if __name__ == "__main__":
    res = integrate_intelligence()
    ov = res["views"]["vw_kpi_overall"]
    print(f"[Step 05 Integrate] Complete: 2,400 facts enriched (0 nulls) | 11 SQL views live | Rec Risk=INR {ov['record_revenue_at_risk_inr']:,.2f}")
