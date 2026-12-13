-- =============================================================================
-- InsightRetail India — Customer Voice Intelligence Star Schema (SQLite)
-- Strictly scoped to InsightRetail India Customer Voice records (2,400 rows).
-- =============================================================================

PRAGMA foreign_keys = ON;

DROP VIEW IF EXISTS vw_sentiment_topic_segment_risk;
DROP VIEW IF EXISTS vw_kpi_by_revenue_tier;
DROP VIEW IF EXISTS vw_kpi_by_topic;
DROP VIEW IF EXISTS vw_kpi_by_cluster;
DROP VIEW IF EXISTS vw_revenue_at_risk_matrix;
DROP VIEW IF EXISTS vw_kpi_by_issue;
DROP VIEW IF EXISTS vw_kpi_by_product;
DROP VIEW IF EXISTS vw_kpi_by_feedback_source;
DROP VIEW IF EXISTS vw_kpi_by_channel;
DROP VIEW IF EXISTS vw_kpi_by_region;
DROP VIEW IF EXISTS vw_kpi_overall;

DROP TABLE IF EXISTS fact_customer_feedback;
DROP TABLE IF EXISTS dim_sentiment;
DROP TABLE IF EXISTS dim_issue;
DROP TABLE IF EXISTS dim_product;
DROP TABLE IF EXISTS dim_channel;
DROP TABLE IF EXISTS dim_geography;
DROP TABLE IF EXISTS dim_customer;

-- 6 Conformed Dimension Tables
CREATE TABLE dim_customer (
    customer_key      INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id       TEXT    UNIQUE NOT NULL,
    feedback_count    INTEGER NOT NULL CHECK (feedback_count >= 1),
    mean_revenue_inr  REAL    NOT NULL CHECK (mean_revenue_inr > 0),
    any_negative_flag INTEGER NOT NULL CHECK (any_negative_flag IN (0, 1)),
    any_repeat_flag   INTEGER NOT NULL CHECK (any_repeat_flag IN (0, 1))
);

CREATE TABLE dim_geography (
    geography_key INTEGER PRIMARY KEY AUTOINCREMENT,
    region        TEXT    UNIQUE NOT NULL
);

CREATE TABLE dim_channel (
    channel_key     INTEGER PRIMARY KEY AUTOINCREMENT,
    channel         TEXT    NOT NULL,
    feedback_source TEXT    NOT NULL,
    UNIQUE (channel, feedback_source)
);

CREATE TABLE dim_product (
    product_key      INTEGER PRIMARY KEY AUTOINCREMENT,
    product_category TEXT    UNIQUE NOT NULL
);

CREATE TABLE dim_issue (
    issue_key      INTEGER PRIMARY KEY AUTOINCREMENT,
    issue_category TEXT    UNIQUE NOT NULL
);

CREATE TABLE dim_sentiment (
    sentiment_key            INTEGER PRIMARY KEY AUTOINCREMENT,
    sentiment_label          TEXT    UNIQUE NOT NULL,
    sentiment_polarity_order INTEGER NOT NULL CHECK (sentiment_polarity_order IN (-1, 0, 1))
);

-- Central Fact Table (Grain: 1 row per Feedback_ID)
CREATE TABLE fact_customer_feedback (
    feedback_id                 TEXT    PRIMARY KEY,
    customer_key                INTEGER NOT NULL,
    geography_key               INTEGER NOT NULL,
    channel_key                 INTEGER NOT NULL,
    product_key                 INTEGER NOT NULL,
    issue_key                   INTEGER NOT NULL,
    sentiment_key               INTEGER NOT NULL,

    rating                      INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    csat_score                  REAL    NOT NULL CHECK (csat_score >= 1.0 AND csat_score <= 5.0),
    customer_revenue_inr        REAL    NOT NULL CHECK (customer_revenue_inr > 0),
    order_count                 INTEGER NOT NULL CHECK (order_count >= 1),
    repeat_purchase_flag        INTEGER NOT NULL CHECK (repeat_purchase_flag IN (0, 1)),
    resolution_time_hours       REAL    NOT NULL CHECK (resolution_time_hours >= 0),

    is_negative_flag            INTEGER NOT NULL CHECK (is_negative_flag IN (0, 1)),
    is_positive_flag            INTEGER NOT NULL CHECK (is_positive_flag IN (0, 1)),
    revenue_tier                TEXT    NOT NULL CHECK (revenue_tier IN ('Low', 'Medium', 'High')),
    resolution_sla_24h_breach   INTEGER NOT NULL CHECK (resolution_sla_24h_breach IN (0, 1)),
    resolution_sla_15h_flag     INTEGER NOT NULL CHECK (resolution_sla_15h_flag IN (0, 1)),
    csat_below_target_flag      INTEGER NOT NULL CHECK (csat_below_target_flag IN (0, 1)),
    order_repeat_mismatch_flag  INTEGER NOT NULL CHECK (order_repeat_mismatch_flag IN (0, 1)),
    resolution_outlier_iqr_flag INTEGER NOT NULL CHECK (resolution_outlier_iqr_flag IN (0, 1)),
    had_double_word_artifact    INTEGER NOT NULL CHECK (had_double_word_artifact IN (0, 1)),
    text_char_len               INTEGER NOT NULL CHECK (text_char_len >= 0),
    text_word_count             INTEGER NOT NULL CHECK (text_word_count >= 0),
    normalized_text_hash        TEXT    NOT NULL,
    feedback_text_raw           TEXT    NOT NULL,
    feedback_text_clean         TEXT    NOT NULL,

    cluster_id                  INTEGER,
    cluster_persona             TEXT,
    predicted_sentiment         TEXT,
    topic_id                    INTEGER,
    topic_label                 TEXT,

    FOREIGN KEY (customer_key)  REFERENCES dim_customer(customer_key),
    FOREIGN KEY (geography_key) REFERENCES dim_geography(geography_key),
    FOREIGN KEY (channel_key)   REFERENCES dim_channel(channel_key),
    FOREIGN KEY (product_key)   REFERENCES dim_product(product_key),
    FOREIGN KEY (issue_key)     REFERENCES dim_issue(issue_key),
    FOREIGN KEY (sentiment_key) REFERENCES dim_sentiment(sentiment_key)
);

CREATE INDEX idx_fact_customer_key     ON fact_customer_feedback(customer_key);
CREATE INDEX idx_fact_geography_key    ON fact_customer_feedback(geography_key);
CREATE INDEX idx_fact_channel_key      ON fact_customer_feedback(channel_key);
CREATE INDEX idx_fact_product_key      ON fact_customer_feedback(product_key);
CREATE INDEX idx_fact_issue_key        ON fact_customer_feedback(issue_key);
CREATE INDEX idx_fact_sentiment_key    ON fact_customer_feedback(sentiment_key);
CREATE INDEX idx_fact_is_negative_flag ON fact_customer_feedback(is_negative_flag);
CREATE INDEX idx_fact_revenue_tier     ON fact_customer_feedback(revenue_tier);
