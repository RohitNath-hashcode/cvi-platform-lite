"""Step 01: InsightRetail Customer Voice ETL & Non-Destructive Quality Controls.

3-Stage Source-to-Target Pipeline:
  - Stage 1 (Ingestion & Schema Gate): Reads 'Customer Voice' from the Client Data Set
    workbook, verifies 15/15 column name & order parity against the Data Dictionary,
    trims whitespace, and enforces explicit int64/float64 types.
  - Stage 2 (Staging & Non-Destructive DQ): Asserts 0 nulls, unique Feedback_IDs, valid
    numeric domains, and Rating <-> Reference_Sentiment consistency; appends 4 non-destructive
    DQ audit columns (order_repeat_mismatch_flag, resolution_outlier_iqr_flag,
    had_double_word_artifact, feedback_text_clean) -> data/staging/customer_voice_staged.csv.
  - Stage 3 (Curated Analytical Features & KPI Gate): Engineers 13 structured, customer-grain
    (6-decimal mean revenue), and SHA-256[:12] text-hashing features ->
    data/processed/customer_voice_curated.csv + outputs/tables/etl_audit.json.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common_utils import (
    CLIENT_WORKBOOK,
    COMPETITOR_WORKBOOK,
    CURATED_CSV,
    OUT_TABLES_DIR,
    STAGED_CSV,
    safe_round,
    utc_now_iso,
    write_strict_json,
)

STRING_COLS = [
    "Feedback_ID",
    "Customer_ID",
    "Region",
    "Channel",
    "Product_Category",
    "Feedback_Source",
    "Feedback_Text",
    "Issue_Category",
    "Reference_Sentiment",
]
INT_COLS = ["Rating", "Order_Count", "Repeat_Purchase_Flag"]
FLOAT_COLS = ["Customer_Revenue_INR", "Resolution_Time_Hours", "CSAT_Score"]

DOUBLE_WORD_RE = re.compile(r"\b([A-Za-z]{2,})\s+\1\b", re.IGNORECASE)
MULTISPACE_RE = re.compile(r"\s+")
SENTINEL_STRINGS = {"na", "n/a", "null", "none", "nan", "-", "--", ""}

EXPECTED_SENTIMENT_BY_RATING = {
    1: "Negative",
    2: "Negative",
    3: "Neutral",
    4: "Positive",
    5: "Positive",
}


def clean_double_words(text: str) -> str:
    """Collapse consecutive duplicate words non-destructively and normalize whitespace."""
    out = text
    while True:
        updated = DOUBLE_WORD_RE.sub(r"\1", out)
        if updated == out:
            break
        out = updated
    return MULTISPACE_RE.sub(" ", out).strip()


def run_etl() -> dict[str, Any]:
    # Stage 1: Ingestion & Schema Gate
    raw_df = pd.read_excel(CLIENT_WORKBOOK, sheet_name="Customer Voice", engine="openpyxl")
    dd_df = pd.read_excel(COMPETITOR_WORKBOOK, sheet_name="Data Dictionary", engine="openpyxl")
    expected_cols = [str(c).strip() for c in dd_df.iloc[:, 0].dropna().tolist()]
    actual_cols = list(raw_df.columns)
    if actual_cols != expected_cols:
        raise ValueError(f"Schema mismatch: actual={actual_cols} vs expected={expected_cols}")
    if len(raw_df) != 2400:
        raise ValueError(f"Expected 2,400 Customer Voice rows, got {len(raw_df)}")

    df = raw_df.copy()
    trimmed_cells = 0
    for col in STRING_COLS:
        orig = df[col].astype(str)
        stripped = orig.str.strip()
        trimmed_cells += int((orig != stripped).sum())
        df[col] = stripped

    for col in INT_COLS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("int64")
    for col in FLOAT_COLS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")

    # Stage 2: Staging & Non-Destructive DQ Validation
    if int(df.isna().sum().sum()) != 0:
        raise ValueError("Null values detected in Customer Voice dataset.")
    for col in STRING_COLS:
        if df[col].str.lower().isin(SENTINEL_STRINGS).any():
            raise ValueError(f"Blank or sentinel string found in column {col}.")

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["Feedback_ID"], keep="first").reset_index(drop=True)
    dropped_dups = before_dedup - len(df)
    if df["Feedback_ID"].nunique() != 2400:
        raise ValueError("Feedback_ID is not unique across 2,400 rows.")

    assert df["Rating"].between(1, 5).all(), "Rating out of [1, 5]"
    assert df["CSAT_Score"].between(1.0, 5.0).all(), "CSAT_Score out of [1, 5]"
    assert (df["Customer_Revenue_INR"] > 0).all(), "Customer_Revenue_INR must be > 0"
    assert (df["Order_Count"] >= 1).all(), "Order_Count must be >= 1"
    assert df["Repeat_Purchase_Flag"].isin([0, 1]).all(), "Repeat_Purchase_Flag must be in {0, 1}"
    assert (df["Resolution_Time_Hours"] >= 0).all(), "Resolution_Time_Hours must be >= 0"

    expected_sent = df["Rating"].map(EXPECTED_SENTIMENT_BY_RATING)
    if not (df["Reference_Sentiment"] == expected_sent).all():
        raise ValueError("Rating vs Reference_Sentiment inconsistency detected.")

    # Non-destructive DQ audit columns
    df["order_repeat_mismatch_flag"] = (
        ((df["Order_Count"] == 1) & (df["Repeat_Purchase_Flag"] == 1))
        | ((df["Order_Count"] > 1) & (df["Repeat_Purchase_Flag"] == 0))
    ).astype("int64")

    q1 = float(df["Resolution_Time_Hours"].quantile(0.25))
    q3 = float(df["Resolution_Time_Hours"].quantile(0.75))
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    lower_fence = q1 - 1.5 * iqr
    df["resolution_outlier_iqr_flag"] = (
        (df["Resolution_Time_Hours"] < lower_fence) | (df["Resolution_Time_Hours"] > upper_fence)
    ).astype("int64")

    df["had_double_word_artifact"] = (
        df["Feedback_Text"].map(lambda s: 1 if DOUBLE_WORD_RE.search(s) else 0).astype("int64")
    )
    df["feedback_text_clean"] = df["Feedback_Text"].map(clean_double_words)
    if df["feedback_text_clean"].map(lambda s: bool(DOUBLE_WORD_RE.search(s))).any():
        raise ValueError("Residual double-word artifact remains in feedback_text_clean.")

    STAGED_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(STAGED_CSV, index=False)

    # Stage 3: Curated Analytical Feature Engineering
    cur = df.copy()
    cur["is_negative_flag"] = (cur["Reference_Sentiment"] == "Negative").astype("int64")
    cur["is_positive_flag"] = (cur["Reference_Sentiment"] == "Positive").astype("int64")
    cur["revenue_tier"] = pd.qcut(
        cur["Customer_Revenue_INR"], q=3, labels=["Low", "Medium", "High"]
    ).astype(str)
    cur["resolution_sla_24h_breach"] = (cur["Resolution_Time_Hours"] > 24.0).astype("int64")
    cur["resolution_sla_15h_flag"] = (cur["Resolution_Time_Hours"] > 15.0).astype("int64")
    cur["csat_below_target_flag"] = (cur["CSAT_Score"] < 4.2).astype("int64")

    # 6-decimal customer mean revenue preserves exact penny parity across 460 negative customers
    cust_agg = (
        cur.groupby("Customer_ID", as_index=False)
        .agg(
            customer_feedback_count=("Feedback_ID", "count"),
            customer_mean_revenue_inr=("Customer_Revenue_INR", lambda s: round(float(s.mean()), 6)),
            customer_any_negative_flag=("is_negative_flag", "max"),
            customer_any_repeat_flag=("Repeat_Purchase_Flag", "max"),
        )
    )
    cur = cur.merge(cust_agg, on="Customer_ID", how="left")

    cur["text_char_len"] = cur["feedback_text_clean"].str.len().astype("int64")
    cur["text_word_count"] = cur["feedback_text_clean"].str.split().str.len().astype("int64")
    cur["normalized_text_hash"] = cur["feedback_text_clean"].map(
        lambda s: hashlib.sha256(MULTISPACE_RE.sub(" ", s.lower()).strip().encode("utf-8")).hexdigest()[:12]
    )

    if int(cur.isna().sum().sum()) != 0:
        raise ValueError("Nulls found in curated feature dataset.")

    CURATED_CSV.parent.mkdir(parents=True, exist_ok=True)
    cur.to_csv(CURATED_CSV, index=False)

    neg = cur[cur["is_negative_flag"] == 1]
    neg_cust = cust_agg[cust_agg["customer_any_negative_flag"] == 1]
    audit = {
        "generated_utc": utc_now_iso(),
        "rows": int(len(cur)),
        "columns": int(cur.shape[1]),
        "unique_customers": int(len(cust_agg)),
        "dropped_duplicate_pks": int(dropped_dups),
        "trimmed_string_cells": int(trimmed_cells),
        "dq_flags": {
            "order_repeat_mismatch_count": int(cur["order_repeat_mismatch_flag"].sum()),
            "resolution_outlier_iqr_count": int(cur["resolution_outlier_iqr_flag"].sum()),
            "resolution_iqr_upper_fence": safe_round(upper_fence, 4),
            "double_word_artifact_count": int(cur["had_double_word_artifact"].sum()),
            "unique_normalized_text_hashes": int(cur["normalized_text_hash"].nunique()),
        },
        "kpi_baselines": {
            "negative_sentiment_rate_pct": safe_round(100.0 * len(neg) / len(cur), 2),
            "record_repeat_rate_pct": safe_round(100.0 * cur["Repeat_Purchase_Flag"].mean(), 2),
            "customer_any_repeat_rate_pct": safe_round(100.0 * cust_agg["customer_any_repeat_flag"].mean(), 2),
            "avg_resolution_time_hours": safe_round(cur["Resolution_Time_Hours"].mean(), 2),
            "mean_csat": safe_round(cur["CSAT_Score"].mean(), 2),
            "sla_24h_breach_rate_pct": safe_round(100.0 * cur["resolution_sla_24h_breach"].mean(), 2),
            "record_revenue_at_risk_inr": safe_round(neg["Customer_Revenue_INR"].sum(), 2),
            "customer_dedup_revenue_at_risk_inr": safe_round(neg_cust["customer_mean_revenue_inr"].sum(), 2),
            "unique_negative_customers": int(len(neg_cust)),
        },
    }
    write_strict_json(OUT_TABLES_DIR / "etl_audit.json", audit)
    return audit


if __name__ == "__main__":
    res = run_etl()
    print(f"[Step 01 ETL] Complete: {res['rows']} rows x {res['columns']} cols | Neg={res['kpi_baselines']['negative_sentiment_rate_pct']}% | Risk=INR {res['kpi_baselines']['record_revenue_at_risk_inr']:,.2f}")
