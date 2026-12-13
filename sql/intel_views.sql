-- =============================================================================
-- InsightRetail India — Integrated Intelligence Views & Indexes (SQLite)
-- 4 additive analytical views connecting NLP and K-Means outputs to KPIs.
-- =============================================================================

PRAGMA foreign_keys = ON;

CREATE INDEX IF NOT EXISTS idx_fact_cluster_id          ON fact_customer_feedback(cluster_id);
CREATE INDEX IF NOT EXISTS idx_fact_topic_id            ON fact_customer_feedback(topic_id);
CREATE INDEX IF NOT EXISTS idx_fact_predicted_sentiment ON fact_customer_feedback(predicted_sentiment);

DROP VIEW IF EXISTS vw_sentiment_topic_segment_risk;
DROP VIEW IF EXISTS vw_kpi_by_revenue_tier;
DROP VIEW IF EXISTS vw_kpi_by_topic;
DROP VIEW IF EXISTS vw_kpi_by_cluster;

CREATE VIEW vw_kpi_by_cluster AS
WITH slice_fact AS (
    SELECT
        f.cluster_id,
        f.cluster_persona,
        COUNT(*) AS total_feedbacks,
        ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM fact_customer_feedback), 2) AS share_pct,
        COUNT(DISTINCT f.customer_key) AS unique_customers,
        SUM(f.is_negative_flag) AS negative_feedbacks,
        ROUND(100.0 * SUM(f.is_negative_flag) / NULLIF(COUNT(*), 0), 2) AS negative_sentiment_rate_pct,
        SUM(f.repeat_purchase_flag) AS record_repeat_count,
        ROUND(100.0 * SUM(f.repeat_purchase_flag) / NULLIF(COUNT(*), 0), 2) AS record_repeat_rate_pct,
        ROUND(AVG(f.resolution_time_hours), 2) AS avg_resolution_time_hours,
        ROUND(AVG(f.rating), 2) AS mean_rating,
        ROUND(AVG(f.csat_score), 2) AS mean_csat,
        ROUND(AVG(f.csat_score) - 4.2, 2) AS csat_gap_vs_target,
        ROUND(100.0 * SUM(f.resolution_sla_24h_breach) / NULLIF(COUNT(*), 0), 2) AS sla_24h_breach_rate_pct,
        ROUND(SUM(f.customer_revenue_inr), 2) AS record_total_revenue_inr,
        ROUND(SUM(CASE WHEN f.is_negative_flag = 1 THEN f.customer_revenue_inr ELSE 0.0 END), 2) AS record_revenue_at_risk_inr
    FROM fact_customer_feedback AS f
    GROUP BY f.cluster_id, f.cluster_persona
),
slice_neg_customers AS (
    SELECT DISTINCT f.cluster_id, f.customer_key
    FROM fact_customer_feedback AS f
    WHERE f.is_negative_flag = 1
),
slice_neg_dedup AS (
    SELECT s.cluster_id, COUNT(*) AS unique_negative_customers, ROUND(SUM(c.mean_revenue_inr), 2) AS customer_dedup_revenue_at_risk_inr
    FROM slice_neg_customers AS s
    INNER JOIN dim_customer AS c ON s.customer_key = c.customer_key
    GROUP BY s.cluster_id
)
SELECT sf.*, COALESCE(sd.unique_negative_customers, 0) AS unique_negative_customers,
       COALESCE(sd.customer_dedup_revenue_at_risk_inr, 0.0) AS customer_dedup_revenue_at_risk_inr
FROM slice_fact AS sf
LEFT JOIN slice_neg_dedup AS sd ON sf.cluster_id = sd.cluster_id
ORDER BY sf.record_revenue_at_risk_inr DESC, sf.cluster_id ASC;

CREATE VIEW vw_kpi_by_topic AS
WITH slice_fact AS (
    SELECT
        f.topic_id,
        f.topic_label,
        COUNT(*) AS total_feedbacks,
        ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM fact_customer_feedback), 2) AS topic_share_pct,
        COUNT(DISTINCT f.customer_key) AS unique_customers,
        SUM(f.is_negative_flag) AS negative_feedbacks,
        ROUND(100.0 * SUM(f.is_negative_flag) / NULLIF(COUNT(*), 0), 2) AS negative_sentiment_rate_pct,
        SUM(f.repeat_purchase_flag) AS record_repeat_count,
        ROUND(100.0 * SUM(f.repeat_purchase_flag) / NULLIF(COUNT(*), 0), 2) AS record_repeat_rate_pct,
        ROUND(AVG(f.resolution_time_hours), 2) AS avg_resolution_time_hours,
        ROUND(AVG(f.rating), 2) AS mean_rating,
        ROUND(AVG(f.csat_score), 2) AS mean_csat,
        ROUND(AVG(f.csat_score) - 4.2, 2) AS csat_gap_vs_target,
        ROUND(100.0 * SUM(f.resolution_sla_24h_breach) / NULLIF(COUNT(*), 0), 2) AS sla_24h_breach_rate_pct,
        ROUND(SUM(f.customer_revenue_inr), 2) AS record_total_revenue_inr,
        ROUND(SUM(CASE WHEN f.is_negative_flag = 1 THEN f.customer_revenue_inr ELSE 0.0 END), 2) AS record_revenue_at_risk_inr
    FROM fact_customer_feedback AS f
    GROUP BY f.topic_id, f.topic_label
),
slice_neg_customers AS (
    SELECT DISTINCT f.topic_id, f.customer_key
    FROM fact_customer_feedback AS f
    WHERE f.is_negative_flag = 1
),
slice_neg_dedup AS (
    SELECT s.topic_id, COUNT(*) AS unique_negative_customers, ROUND(SUM(c.mean_revenue_inr), 2) AS customer_dedup_revenue_at_risk_inr
    FROM slice_neg_customers AS s
    INNER JOIN dim_customer AS c ON s.customer_key = c.customer_key
    GROUP BY s.topic_id
)
SELECT sf.*, COALESCE(sd.unique_negative_customers, 0) AS unique_negative_customers,
       COALESCE(sd.customer_dedup_revenue_at_risk_inr, 0.0) AS customer_dedup_revenue_at_risk_inr
FROM slice_fact AS sf
LEFT JOIN slice_neg_dedup AS sd ON sf.topic_id = sd.topic_id
ORDER BY sf.record_revenue_at_risk_inr DESC, sf.topic_id ASC;

CREATE VIEW vw_kpi_by_revenue_tier AS
WITH slice_fact AS (
    SELECT
        f.revenue_tier,
        COUNT(*) AS total_feedbacks,
        COUNT(DISTINCT f.customer_key) AS unique_customers,
        SUM(f.is_negative_flag) AS negative_feedbacks,
        ROUND(100.0 * SUM(f.is_negative_flag) / NULLIF(COUNT(*), 0), 2) AS negative_sentiment_rate_pct,
        ROUND(100.0 * SUM(f.repeat_purchase_flag) / NULLIF(COUNT(*), 0), 2) AS record_repeat_rate_pct,
        ROUND(AVG(f.resolution_time_hours), 2) AS avg_resolution_time_hours,
        ROUND(AVG(f.csat_score), 2) AS mean_csat,
        ROUND(AVG(f.csat_score) - 4.2, 2) AS csat_gap_vs_target,
        ROUND(SUM(f.customer_revenue_inr), 2) AS record_total_revenue_inr,
        ROUND(SUM(CASE WHEN f.is_negative_flag = 1 THEN f.customer_revenue_inr ELSE 0.0 END), 2) AS record_revenue_at_risk_inr
    FROM fact_customer_feedback AS f
    GROUP BY f.revenue_tier
),
slice_neg_customers AS (
    SELECT DISTINCT f.revenue_tier, f.customer_key
    FROM fact_customer_feedback AS f
    WHERE f.is_negative_flag = 1
),
slice_neg_dedup AS (
    SELECT s.revenue_tier, COUNT(*) AS unique_negative_customers, ROUND(SUM(c.mean_revenue_inr), 2) AS customer_dedup_revenue_at_risk_inr
    FROM slice_neg_customers AS s
    INNER JOIN dim_customer AS c ON s.customer_key = c.customer_key
    GROUP BY s.revenue_tier
)
SELECT sf.*, COALESCE(sd.unique_negative_customers, 0) AS unique_negative_customers,
       COALESCE(sd.customer_dedup_revenue_at_risk_inr, 0.0) AS customer_dedup_revenue_at_risk_inr
FROM slice_fact AS sf
LEFT JOIN slice_neg_dedup AS sd ON sf.revenue_tier = sd.revenue_tier
ORDER BY CASE sf.revenue_tier WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END;

CREATE VIEW vw_sentiment_topic_segment_risk AS
WITH cell_fact AS (
    SELECT
        f.predicted_sentiment,
        f.topic_id,
        f.topic_label,
        f.cluster_id,
        f.cluster_persona,
        COUNT(*) AS total_feedbacks,
        ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM fact_customer_feedback), 2) AS share_pct,
        ROUND(AVG(f.resolution_time_hours), 2) AS avg_resolution_time_hours,
        ROUND(AVG(f.csat_score), 2) AS mean_csat,
        ROUND(AVG(f.csat_score) - 4.2, 2) AS csat_gap_vs_target,
        ROUND(100.0 * SUM(f.repeat_purchase_flag) / NULLIF(COUNT(*), 0), 2) AS record_repeat_rate_pct,
        ROUND(100.0 * SUM(f.repeat_purchase_flag) / NULLIF(COUNT(*), 0) - 57.46, 2) AS repeat_gap_vs_baseline_pp,
        ROUND(SUM(f.customer_revenue_inr), 2) AS cell_total_revenue_inr,
        ROUND(SUM(CASE WHEN f.is_negative_flag = 1 THEN f.customer_revenue_inr ELSE 0.0 END), 2) AS record_revenue_at_risk_inr
    FROM fact_customer_feedback AS f
    GROUP BY f.predicted_sentiment, f.topic_id, f.topic_label, f.cluster_id, f.cluster_persona
),
cell_neg_customers AS (
    SELECT DISTINCT f.predicted_sentiment, f.topic_id, f.cluster_id, f.customer_key
    FROM fact_customer_feedback AS f
    WHERE f.is_negative_flag = 1
),
cell_neg_dedup AS (
    SELECT s.predicted_sentiment, s.topic_id, s.cluster_id, COUNT(*) AS unique_negative_customers,
           ROUND(SUM(c.mean_revenue_inr), 2) AS customer_dedup_revenue_at_risk_inr
    FROM cell_neg_customers AS s
    INNER JOIN dim_customer AS c ON s.customer_key = c.customer_key
    GROUP BY s.predicted_sentiment, s.topic_id, s.cluster_id
)
SELECT cf.*, COALESCE(cd.unique_negative_customers, 0) AS unique_negative_customers,
       COALESCE(cd.customer_dedup_revenue_at_risk_inr, 0.0) AS customer_dedup_revenue_at_risk_inr
FROM cell_fact AS cf
LEFT JOIN cell_neg_dedup AS cd
    ON cf.predicted_sentiment = cd.predicted_sentiment
   AND cf.topic_id = cd.topic_id
   AND cf.cluster_id = cd.cluster_id
ORDER BY cf.record_revenue_at_risk_inr DESC, cf.total_feedbacks DESC;
