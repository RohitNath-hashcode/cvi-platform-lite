-- =============================================================================
-- InsightRetail India — Analytical KPI Views (SQLite)
-- 7 core SQL views reporting record-level and unique-customer deduplicated KPIs.
-- =============================================================================

PRAGMA foreign_keys = ON;

DROP VIEW IF EXISTS vw_revenue_at_risk_matrix;
DROP VIEW IF EXISTS vw_kpi_by_issue;
DROP VIEW IF EXISTS vw_kpi_by_product;
DROP VIEW IF EXISTS vw_kpi_by_feedback_source;
DROP VIEW IF EXISTS vw_kpi_by_channel;
DROP VIEW IF EXISTS vw_kpi_by_region;
DROP VIEW IF EXISTS vw_kpi_overall;

CREATE VIEW vw_kpi_overall AS
WITH fact_agg AS (
    SELECT
        COUNT(*) AS total_feedbacks,
        SUM(is_negative_flag) AS negative_feedbacks,
        ROUND(100.0 * SUM(is_negative_flag) / NULLIF(COUNT(*), 0), 2) AS negative_sentiment_rate_pct,
        SUM(repeat_purchase_flag) AS record_repeat_count,
        ROUND(100.0 * SUM(repeat_purchase_flag) / NULLIF(COUNT(*), 0), 2) AS record_repeat_rate_pct,
        ROUND(AVG(resolution_time_hours), 2) AS avg_resolution_time_hours,
        ROUND(AVG(rating), 2) AS mean_rating,
        ROUND(AVG(csat_score), 2) AS mean_csat,
        ROUND(100.0 * SUM(resolution_sla_24h_breach) / NULLIF(COUNT(*), 0), 2) AS sla_24h_breach_rate_pct,
        ROUND(100.0 * SUM(csat_below_target_flag) / NULLIF(COUNT(*), 0), 2) AS csat_below_target_rate_pct,
        ROUND(SUM(customer_revenue_inr), 2) AS record_total_revenue_inr,
        ROUND(SUM(CASE WHEN is_negative_flag = 1 THEN customer_revenue_inr ELSE 0.0 END), 2) AS record_revenue_at_risk_inr,
        ROUND(
            100.0 * SUM(CASE WHEN is_negative_flag = 1 THEN customer_revenue_inr ELSE 0.0 END)
            / NULLIF(SUM(customer_revenue_inr), 0),
            2
        ) AS record_revenue_at_risk_pct
    FROM fact_customer_feedback
),
cust_agg AS (
    SELECT
        COUNT(*) AS unique_customers,
        SUM(any_negative_flag) AS unique_negative_customers,
        SUM(any_repeat_flag) AS customer_any_repeat_count,
        ROUND(100.0 * SUM(any_repeat_flag) / NULLIF(COUNT(*), 0), 2) AS customer_any_repeat_rate_pct,
        ROUND(SUM(mean_revenue_inr), 2) AS customer_dedup_total_revenue_inr,
        ROUND(SUM(CASE WHEN any_negative_flag = 1 THEN mean_revenue_inr ELSE 0.0 END), 2) AS customer_dedup_revenue_at_risk_inr,
        ROUND(
            100.0 * SUM(CASE WHEN any_negative_flag = 1 THEN mean_revenue_inr ELSE 0.0 END)
            / NULLIF(SUM(mean_revenue_inr), 0),
            2
        ) AS customer_dedup_revenue_at_risk_pct
    FROM dim_customer
)
SELECT
    f.total_feedbacks,
    f.negative_feedbacks,
    f.negative_sentiment_rate_pct,
    f.record_repeat_count,
    f.record_repeat_rate_pct,
    f.avg_resolution_time_hours,
    f.mean_rating,
    f.mean_csat,
    f.sla_24h_breach_rate_pct,
    f.csat_below_target_rate_pct,
    f.record_total_revenue_inr,
    f.record_revenue_at_risk_inr,
    f.record_revenue_at_risk_pct,
    c.unique_customers,
    c.unique_negative_customers,
    c.customer_any_repeat_count,
    c.customer_any_repeat_rate_pct,
    c.customer_dedup_total_revenue_inr,
    c.customer_dedup_revenue_at_risk_inr,
    c.customer_dedup_revenue_at_risk_pct
FROM fact_agg AS f
CROSS JOIN cust_agg AS c;

CREATE VIEW vw_kpi_by_region AS
WITH slice_fact AS (
    SELECT
        g.region,
        COUNT(*) AS total_feedbacks,
        COUNT(DISTINCT f.customer_key) AS unique_customers,
        SUM(f.is_negative_flag) AS negative_feedbacks,
        ROUND(100.0 * SUM(f.is_negative_flag) / NULLIF(COUNT(*), 0), 2) AS negative_sentiment_rate_pct,
        SUM(f.repeat_purchase_flag) AS record_repeat_count,
        ROUND(100.0 * SUM(f.repeat_purchase_flag) / NULLIF(COUNT(*), 0), 2) AS record_repeat_rate_pct,
        ROUND(AVG(f.resolution_time_hours), 2) AS avg_resolution_time_hours,
        ROUND(AVG(f.rating), 2) AS mean_rating,
        ROUND(AVG(f.csat_score), 2) AS mean_csat,
        ROUND(100.0 * SUM(f.resolution_sla_24h_breach) / NULLIF(COUNT(*), 0), 2) AS sla_24h_breach_rate_pct,
        ROUND(SUM(f.customer_revenue_inr), 2) AS record_total_revenue_inr,
        ROUND(SUM(CASE WHEN f.is_negative_flag = 1 THEN f.customer_revenue_inr ELSE 0.0 END), 2) AS record_revenue_at_risk_inr,
        ROUND(100.0 * SUM(CASE WHEN f.is_negative_flag = 1 THEN f.customer_revenue_inr ELSE 0.0 END) / NULLIF(SUM(f.customer_revenue_inr), 0), 2) AS record_revenue_at_risk_pct
    FROM fact_customer_feedback AS f
    INNER JOIN dim_geography AS g ON f.geography_key = g.geography_key
    GROUP BY g.region
),
slice_neg_customers AS (
    SELECT DISTINCT g.region, f.customer_key
    FROM fact_customer_feedback AS f
    INNER JOIN dim_geography AS g ON f.geography_key = g.geography_key
    WHERE f.is_negative_flag = 1
),
slice_neg_dedup AS (
    SELECT s.region, COUNT(*) AS unique_negative_customers, ROUND(SUM(c.mean_revenue_inr), 2) AS customer_dedup_revenue_at_risk_inr
    FROM slice_neg_customers AS s
    INNER JOIN dim_customer AS c ON s.customer_key = c.customer_key
    GROUP BY s.region
)
SELECT sf.*, COALESCE(sd.unique_negative_customers, 0) AS unique_negative_customers,
       COALESCE(sd.customer_dedup_revenue_at_risk_inr, 0.0) AS customer_dedup_revenue_at_risk_inr
FROM slice_fact AS sf
LEFT JOIN slice_neg_dedup AS sd ON sf.region = sd.region
ORDER BY sf.record_revenue_at_risk_inr DESC, sf.region ASC;

CREATE VIEW vw_kpi_by_channel AS
WITH slice_fact AS (
    SELECT
        ch.channel,
        COUNT(*) AS total_feedbacks,
        COUNT(DISTINCT f.customer_key) AS unique_customers,
        SUM(f.is_negative_flag) AS negative_feedbacks,
        ROUND(100.0 * SUM(f.is_negative_flag) / NULLIF(COUNT(*), 0), 2) AS negative_sentiment_rate_pct,
        SUM(f.repeat_purchase_flag) AS record_repeat_count,
        ROUND(100.0 * SUM(f.repeat_purchase_flag) / NULLIF(COUNT(*), 0), 2) AS record_repeat_rate_pct,
        ROUND(AVG(f.resolution_time_hours), 2) AS avg_resolution_time_hours,
        ROUND(AVG(f.rating), 2) AS mean_rating,
        ROUND(AVG(f.csat_score), 2) AS mean_csat,
        ROUND(100.0 * SUM(f.resolution_sla_24h_breach) / NULLIF(COUNT(*), 0), 2) AS sla_24h_breach_rate_pct,
        ROUND(SUM(f.customer_revenue_inr), 2) AS record_total_revenue_inr,
        ROUND(SUM(CASE WHEN f.is_negative_flag = 1 THEN f.customer_revenue_inr ELSE 0.0 END), 2) AS record_revenue_at_risk_inr,
        ROUND(100.0 * SUM(CASE WHEN f.is_negative_flag = 1 THEN f.customer_revenue_inr ELSE 0.0 END) / NULLIF(SUM(f.customer_revenue_inr), 0), 2) AS record_revenue_at_risk_pct
    FROM fact_customer_feedback AS f
    INNER JOIN dim_channel AS ch ON f.channel_key = ch.channel_key
    GROUP BY ch.channel
),
slice_neg_customers AS (
    SELECT DISTINCT ch.channel, f.customer_key
    FROM fact_customer_feedback AS f
    INNER JOIN dim_channel AS ch ON f.channel_key = ch.channel_key
    WHERE f.is_negative_flag = 1
),
slice_neg_dedup AS (
    SELECT s.channel, COUNT(*) AS unique_negative_customers, ROUND(SUM(c.mean_revenue_inr), 2) AS customer_dedup_revenue_at_risk_inr
    FROM slice_neg_customers AS s
    INNER JOIN dim_customer AS c ON s.customer_key = c.customer_key
    GROUP BY s.channel
)
SELECT sf.*, COALESCE(sd.unique_negative_customers, 0) AS unique_negative_customers,
       COALESCE(sd.customer_dedup_revenue_at_risk_inr, 0.0) AS customer_dedup_revenue_at_risk_inr
FROM slice_fact AS sf
LEFT JOIN slice_neg_dedup AS sd ON sf.channel = sd.channel
ORDER BY sf.record_revenue_at_risk_inr DESC, sf.channel ASC;

CREATE VIEW vw_kpi_by_feedback_source AS
WITH slice_fact AS (
    SELECT
        ch.feedback_source,
        COUNT(*) AS total_feedbacks,
        COUNT(DISTINCT f.customer_key) AS unique_customers,
        SUM(f.is_negative_flag) AS negative_feedbacks,
        ROUND(100.0 * SUM(f.is_negative_flag) / NULLIF(COUNT(*), 0), 2) AS negative_sentiment_rate_pct,
        SUM(f.repeat_purchase_flag) AS record_repeat_count,
        ROUND(100.0 * SUM(f.repeat_purchase_flag) / NULLIF(COUNT(*), 0), 2) AS record_repeat_rate_pct,
        ROUND(AVG(f.resolution_time_hours), 2) AS avg_resolution_time_hours,
        ROUND(AVG(f.rating), 2) AS mean_rating,
        ROUND(AVG(f.csat_score), 2) AS mean_csat,
        ROUND(100.0 * SUM(f.resolution_sla_24h_breach) / NULLIF(COUNT(*), 0), 2) AS sla_24h_breach_rate_pct,
        ROUND(SUM(f.customer_revenue_inr), 2) AS record_total_revenue_inr,
        ROUND(SUM(CASE WHEN f.is_negative_flag = 1 THEN f.customer_revenue_inr ELSE 0.0 END), 2) AS record_revenue_at_risk_inr,
        ROUND(100.0 * SUM(CASE WHEN f.is_negative_flag = 1 THEN f.customer_revenue_inr ELSE 0.0 END) / NULLIF(SUM(f.customer_revenue_inr), 0), 2) AS record_revenue_at_risk_pct
    FROM fact_customer_feedback AS f
    INNER JOIN dim_channel AS ch ON f.channel_key = ch.channel_key
    GROUP BY ch.feedback_source
),
slice_neg_customers AS (
    SELECT DISTINCT ch.feedback_source, f.customer_key
    FROM fact_customer_feedback AS f
    INNER JOIN dim_channel AS ch ON f.channel_key = ch.channel_key
    WHERE f.is_negative_flag = 1
),
slice_neg_dedup AS (
    SELECT s.feedback_source, COUNT(*) AS unique_negative_customers, ROUND(SUM(c.mean_revenue_inr), 2) AS customer_dedup_revenue_at_risk_inr
    FROM slice_neg_customers AS s
    INNER JOIN dim_customer AS c ON s.customer_key = c.customer_key
    GROUP BY s.feedback_source
)
SELECT sf.*, COALESCE(sd.unique_negative_customers, 0) AS unique_negative_customers,
       COALESCE(sd.customer_dedup_revenue_at_risk_inr, 0.0) AS customer_dedup_revenue_at_risk_inr
FROM slice_fact AS sf
LEFT JOIN slice_neg_dedup AS sd ON sf.feedback_source = sd.feedback_source
ORDER BY sf.record_revenue_at_risk_inr DESC, sf.feedback_source ASC;

CREATE VIEW vw_kpi_by_product AS
WITH slice_fact AS (
    SELECT
        p.product_category,
        COUNT(*) AS total_feedbacks,
        COUNT(DISTINCT f.customer_key) AS unique_customers,
        SUM(f.is_negative_flag) AS negative_feedbacks,
        ROUND(100.0 * SUM(f.is_negative_flag) / NULLIF(COUNT(*), 0), 2) AS negative_sentiment_rate_pct,
        SUM(f.repeat_purchase_flag) AS record_repeat_count,
        ROUND(100.0 * SUM(f.repeat_purchase_flag) / NULLIF(COUNT(*), 0), 2) AS record_repeat_rate_pct,
        ROUND(AVG(f.resolution_time_hours), 2) AS avg_resolution_time_hours,
        ROUND(AVG(f.rating), 2) AS mean_rating,
        ROUND(AVG(f.csat_score), 2) AS mean_csat,
        ROUND(100.0 * SUM(f.resolution_sla_24h_breach) / NULLIF(COUNT(*), 0), 2) AS sla_24h_breach_rate_pct,
        ROUND(SUM(f.customer_revenue_inr), 2) AS record_total_revenue_inr,
        ROUND(SUM(CASE WHEN f.is_negative_flag = 1 THEN f.customer_revenue_inr ELSE 0.0 END), 2) AS record_revenue_at_risk_inr,
        ROUND(100.0 * SUM(CASE WHEN f.is_negative_flag = 1 THEN f.customer_revenue_inr ELSE 0.0 END) / NULLIF(SUM(f.customer_revenue_inr), 0), 2) AS record_revenue_at_risk_pct
    FROM fact_customer_feedback AS f
    INNER JOIN dim_product AS p ON f.product_key = p.product_key
    GROUP BY p.product_category
),
slice_neg_customers AS (
    SELECT DISTINCT p.product_category, f.customer_key
    FROM fact_customer_feedback AS f
    INNER JOIN dim_product AS p ON f.product_key = p.product_key
    WHERE f.is_negative_flag = 1
),
slice_neg_dedup AS (
    SELECT s.product_category, COUNT(*) AS unique_negative_customers, ROUND(SUM(c.mean_revenue_inr), 2) AS customer_dedup_revenue_at_risk_inr
    FROM slice_neg_customers AS s
    INNER JOIN dim_customer AS c ON s.customer_key = c.customer_key
    GROUP BY s.product_category
)
SELECT sf.*, COALESCE(sd.unique_negative_customers, 0) AS unique_negative_customers,
       COALESCE(sd.customer_dedup_revenue_at_risk_inr, 0.0) AS customer_dedup_revenue_at_risk_inr
FROM slice_fact AS sf
LEFT JOIN slice_neg_dedup AS sd ON sf.product_category = sd.product_category
ORDER BY sf.record_revenue_at_risk_inr DESC, sf.product_category ASC;

CREATE VIEW vw_kpi_by_issue AS
WITH slice_fact AS (
    SELECT
        i.issue_category,
        COUNT(*) AS total_feedbacks,
        COUNT(DISTINCT f.customer_key) AS unique_customers,
        SUM(f.is_negative_flag) AS negative_feedbacks,
        ROUND(100.0 * SUM(f.is_negative_flag) / NULLIF(COUNT(*), 0), 2) AS negative_sentiment_rate_pct,
        SUM(f.repeat_purchase_flag) AS record_repeat_count,
        ROUND(100.0 * SUM(f.repeat_purchase_flag) / NULLIF(COUNT(*), 0), 2) AS record_repeat_rate_pct,
        ROUND(AVG(f.resolution_time_hours), 2) AS avg_resolution_time_hours,
        ROUND(AVG(f.rating), 2) AS mean_rating,
        ROUND(AVG(f.csat_score), 2) AS mean_csat,
        ROUND(100.0 * SUM(f.resolution_sla_24h_breach) / NULLIF(COUNT(*), 0), 2) AS sla_24h_breach_rate_pct,
        ROUND(SUM(f.customer_revenue_inr), 2) AS record_total_revenue_inr,
        ROUND(SUM(CASE WHEN f.is_negative_flag = 1 THEN f.customer_revenue_inr ELSE 0.0 END), 2) AS record_revenue_at_risk_inr,
        ROUND(100.0 * SUM(CASE WHEN f.is_negative_flag = 1 THEN f.customer_revenue_inr ELSE 0.0 END) / NULLIF(SUM(f.customer_revenue_inr), 0), 2) AS record_revenue_at_risk_pct
    FROM fact_customer_feedback AS f
    INNER JOIN dim_issue AS i ON f.issue_key = i.issue_key
    GROUP BY i.issue_category
),
slice_neg_customers AS (
    SELECT DISTINCT i.issue_category, f.customer_key
    FROM fact_customer_feedback AS f
    INNER JOIN dim_issue AS i ON f.issue_key = i.issue_key
    WHERE f.is_negative_flag = 1
),
slice_neg_dedup AS (
    SELECT s.issue_category, COUNT(*) AS unique_negative_customers, ROUND(SUM(c.mean_revenue_inr), 2) AS customer_dedup_revenue_at_risk_inr
    FROM slice_neg_customers AS s
    INNER JOIN dim_customer AS c ON s.customer_key = c.customer_key
    GROUP BY s.issue_category
)
SELECT sf.*, COALESCE(sd.unique_negative_customers, 0) AS unique_negative_customers,
       COALESCE(sd.customer_dedup_revenue_at_risk_inr, 0.0) AS customer_dedup_revenue_at_risk_inr
FROM slice_fact AS sf
LEFT JOIN slice_neg_dedup AS sd ON sf.issue_category = sd.issue_category
ORDER BY sf.record_revenue_at_risk_inr DESC, sf.issue_category ASC;

CREATE VIEW vw_revenue_at_risk_matrix AS
WITH cell_fact AS (
    SELECT
        i.issue_category,
        ch.channel,
        COUNT(*) AS total_feedbacks,
        SUM(f.is_negative_flag) AS negative_feedbacks,
        ROUND(100.0 * SUM(f.is_negative_flag) / NULLIF(COUNT(*), 0), 2) AS negative_sentiment_rate_pct,
        ROUND(AVG(f.resolution_time_hours), 2) AS avg_resolution_time_hours,
        ROUND(AVG(f.csat_score), 2) AS mean_csat,
        ROUND(100.0 * SUM(f.repeat_purchase_flag) / NULLIF(COUNT(*), 0), 2) AS record_repeat_rate_pct,
        ROUND(SUM(CASE WHEN f.is_negative_flag = 1 THEN f.customer_revenue_inr ELSE 0.0 END), 2) AS record_revenue_at_risk_inr
    FROM fact_customer_feedback AS f
    INNER JOIN dim_issue AS i ON f.issue_key = i.issue_key
    INNER JOIN dim_channel AS ch ON f.channel_key = ch.channel_key
    GROUP BY i.issue_category, ch.channel
),
cell_neg_customers AS (
    SELECT DISTINCT i.issue_category, ch.channel, f.customer_key
    FROM fact_customer_feedback AS f
    INNER JOIN dim_issue AS i ON f.issue_key = i.issue_key
    INNER JOIN dim_channel AS ch ON f.channel_key = ch.channel_key
    WHERE f.is_negative_flag = 1
),
cell_neg_dedup AS (
    SELECT s.issue_category, s.channel, COUNT(*) AS unique_negative_customers, ROUND(SUM(c.mean_revenue_inr), 2) AS customer_dedup_revenue_at_risk_inr
    FROM cell_neg_customers AS s
    INNER JOIN dim_customer AS c ON s.customer_key = c.customer_key
    GROUP BY s.issue_category, s.channel
)
SELECT cf.*, COALESCE(cd.unique_negative_customers, 0) AS unique_negative_customers,
       COALESCE(cd.customer_dedup_revenue_at_risk_inr, 0.0) AS customer_dedup_revenue_at_risk_inr
FROM cell_fact AS cf
LEFT JOIN cell_neg_dedup AS cd ON cf.issue_category = cd.issue_category AND cf.channel = cd.channel
ORDER BY cf.record_revenue_at_risk_inr DESC, cf.issue_category ASC, cf.channel ASC;
