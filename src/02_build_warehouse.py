"""Step 02: Build InsightRetail Star Schema SQLite Data Warehouse.

Loads data/processed/customer_voice_curated.csv (2,400 rows) atomically into
data/warehouse/insight_retail_dw.db (1 fact table, 6 conformed dimensions, 7 base KPI views).
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common_utils import (
    CURATED_CSV,
    KPI_VIEWS_SQL,
    OUT_TABLES_DIR,
    SCHEMA_SQL,
    WAREHOUSE_DB,
    utc_now_iso,
    write_strict_json,
)

SENTIMENT_ORDER = {"Negative": -1, "Neutral": 0, "Positive": 1}


def build_warehouse() -> dict[str, Any]:
    df = pd.read_csv(CURATED_CSV)
    if len(df) != 2400:
        raise ValueError(f"Expected 2,400 curated rows, got {len(df)}")

    WAREHOUSE_DB.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = WAREHOUSE_DB.with_suffix(".db.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(str(tmp_db))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(SCHEMA_SQL.read_text(encoding="utf-8"))

        # Populate 6 conformed dimensions
        cust_df = (
            df[
                [
                    "Customer_ID",
                    "customer_feedback_count",
                    "customer_mean_revenue_inr",
                    "customer_any_negative_flag",
                    "customer_any_repeat_flag",
                ]
            ]
            .drop_duplicates(subset=["Customer_ID"])
            .sort_values("Customer_ID")
        )
        conn.executemany(
            """
            INSERT INTO dim_customer (customer_id, feedback_count, mean_revenue_inr, any_negative_flag, any_repeat_flag)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (str(r.Customer_ID), int(r.customer_feedback_count), float(r.customer_mean_revenue_inr),
                 int(r.customer_any_negative_flag), int(r.customer_any_repeat_flag))
                for r in cust_df.itertuples(index=False)
            ],
        )

        conn.executemany(
            "INSERT INTO dim_geography (region) VALUES (?)",
            [(str(v),) for v in sorted(df["Region"].unique())],
        )
        conn.executemany(
            "INSERT INTO dim_channel (channel, feedback_source) VALUES (?, ?)",
            sorted({(str(r.Channel), str(r.Feedback_Source)) for r in df.itertuples(index=False)}),
        )
        conn.executemany(
            "INSERT INTO dim_product (product_category) VALUES (?)",
            [(str(v),) for v in sorted(df["Product_Category"].unique())],
        )
        conn.executemany(
            "INSERT INTO dim_issue (issue_category) VALUES (?)",
            [(str(v),) for v in sorted(df["Issue_Category"].unique())],
        )
        conn.executemany(
            "INSERT INTO dim_sentiment (sentiment_label, sentiment_polarity_order) VALUES (?, ?)",
            [(lbl, SENTIMENT_ORDER[lbl]) for lbl in ("Negative", "Neutral", "Positive")],
        )

        # Surrogate key lookup maps
        cust_map = {r["customer_id"]: r["customer_key"] for r in conn.execute("SELECT customer_key, customer_id FROM dim_customer")}
        geo_map = {r["region"]: r["geography_key"] for r in conn.execute("SELECT geography_key, region FROM dim_geography")}
        ch_map = {(r["channel"], r["feedback_source"]): r["channel_key"] for r in conn.execute("SELECT channel_key, channel, feedback_source FROM dim_channel")}
        prod_map = {r["product_category"]: r["product_key"] for r in conn.execute("SELECT product_key, product_category FROM dim_product")}
        iss_map = {r["issue_category"]: r["issue_key"] for r in conn.execute("SELECT issue_key, issue_category FROM dim_issue")}
        sent_map = {r["sentiment_label"]: r["sentiment_key"] for r in conn.execute("SELECT sentiment_key, sentiment_label FROM dim_sentiment")}

        # Load fact_customer_feedback (grain: 1 row per Feedback_ID)
        fact_rows = [
            (
                str(r.Feedback_ID),
                cust_map[str(r.Customer_ID)],
                geo_map[str(r.Region)],
                ch_map[(str(r.Channel), str(r.Feedback_Source))],
                prod_map[str(r.Product_Category)],
                iss_map[str(r.Issue_Category)],
                sent_map[str(r.Reference_Sentiment)],
                int(r.Rating),
                float(r.CSAT_Score),
                float(r.Customer_Revenue_INR),
                int(r.Order_Count),
                int(r.Repeat_Purchase_Flag),
                float(r.Resolution_Time_Hours),
                int(r.is_negative_flag),
                int(r.is_positive_flag),
                str(r.revenue_tier),
                int(r.resolution_sla_24h_breach),
                int(r.resolution_sla_15h_flag),
                int(r.csat_below_target_flag),
                int(r.order_repeat_mismatch_flag),
                int(r.resolution_outlier_iqr_flag),
                int(r.had_double_word_artifact),
                int(r.text_char_len),
                int(r.text_word_count),
                str(r.normalized_text_hash),
                str(r.Feedback_Text),
                str(r.feedback_text_clean),
            )
            for r in df.itertuples(index=False)
        ]
        conn.executemany(
            """
            INSERT INTO fact_customer_feedback (
                feedback_id, customer_key, geography_key, channel_key, product_key, issue_key, sentiment_key,
                rating, csat_score, customer_revenue_inr, order_count, repeat_purchase_flag, resolution_time_hours,
                is_negative_flag, is_positive_flag, revenue_tier, resolution_sla_24h_breach, resolution_sla_15h_flag,
                csat_below_target_flag, order_repeat_mismatch_flag, resolution_outlier_iqr_flag,
                had_double_word_artifact, text_char_len, text_word_count, normalized_text_hash,
                feedback_text_raw, feedback_text_clean
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            fact_rows,
        )

        # Create 7 core analytical KPI views
        conn.executescript(KPI_VIEWS_SQL.read_text(encoding="utf-8"))

        # Integrity gates
        integ = conn.execute("PRAGMA integrity_check;").fetchone()[0]
        fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if integ != "ok" or len(fk_violations) != 0:
            raise RuntimeError(f"SQLite integrity failure: integrity={integ}, fk_violations={len(fk_violations)}")

        overall = dict(conn.execute("SELECT * FROM vw_kpi_overall").fetchone())
        table_counts = {
            tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            for tbl in (
                "fact_customer_feedback", "dim_customer", "dim_geography",
                "dim_channel", "dim_product", "dim_issue", "dim_sentiment",
            )
        }
        conn.commit()
    finally:
        conn.close()

    if WAREHOUSE_DB.exists():
        WAREHOUSE_DB.unlink()
    tmp_db.replace(WAREHOUSE_DB)

    audit = {
        "generated_utc": utc_now_iso(),
        "warehouse_path": str(WAREHOUSE_DB),
        "integrity_check": "ok",
        "foreign_key_violations": 0,
        "table_row_counts": table_counts,
        "overall_kpi_scorecard": overall,
    }
    write_strict_json(OUT_TABLES_DIR / "warehouse_audit.json", audit)
    return audit


if __name__ == "__main__":
    res = build_warehouse()
    ov = res["overall_kpi_scorecard"]
    print(f"[Step 02 Warehouse] Complete: {ov['total_feedbacks']} facts, {ov['unique_customers']} customers | Rec Risk=INR {ov['record_revenue_at_risk_inr']:,.2f} | Dedup Risk=INR {ov['customer_dedup_revenue_at_risk_inr']:,.2f}")
