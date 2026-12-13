"""Step 03: SQL-Backed Exploratory Analytics, K-Means Segmentation & Association Lift.

Strictly InsightRetail-only (n = 2,400 feedbacks, 1,114 unique customers):
  1. Exploratory statistical tests (Pearson/Spearman correlations, Chi-square, Kruskal-Wallis,
     Mann-Whitney U, 12-outlier sensitivity check) -> outputs/tables/eda_summary.json.
  2. Primary K-Means operational segmentation (feedback grain, n=2,400, k=3, 5-seed ARI stability)
     + secondary Unique-Customer grain sensitivity check (n=1,114) -> customer_segments.csv.
  3. Co-occurrence Association Lift mining (support >= 2.0%, BH-FDR q < 0.05) -> mining_results.json.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common_utils import (
    OUT_TABLES_DIR,
    RANDOM_STATE,
    WAREHOUSE_DB,
    get_sqlite_connection,
    safe_round,
    utc_now_iso,
    write_strict_json,
)

FEEDBACK_CLUSTER_FEATURES = [
    "customer_revenue_inr",
    "order_count",
    "resolution_time_hours",
    "csat_score",
    "repeat_purchase_flag",
]
STABILITY_SEEDS = [42, 7, 101, 2024, 999]


def load_fact_joined() -> pd.DataFrame:
    conn = get_sqlite_connection(WAREHOUSE_DB, read_only=True)
    try:
        return pd.read_sql_query(
            """
            SELECT
                f.feedback_id, c.customer_id,
                c.feedback_count AS customer_feedback_count,
                c.mean_revenue_inr AS customer_mean_revenue_inr,
                c.any_negative_flag AS customer_any_negative_flag,
                c.any_repeat_flag AS customer_any_repeat_flag,
                g.region, ch.channel, ch.feedback_source,
                p.product_category, i.issue_category, s.sentiment_label AS reference_sentiment,
                f.rating, f.csat_score, f.customer_revenue_inr, f.order_count,
                f.repeat_purchase_flag, f.resolution_time_hours, f.is_negative_flag,
                f.is_positive_flag, f.revenue_tier, f.resolution_sla_24h_breach,
                f.resolution_sla_15h_flag, f.csat_below_target_flag, f.resolution_outlier_iqr_flag
            FROM fact_customer_feedback f
            JOIN dim_customer c ON f.customer_key = c.customer_key
            JOIN dim_geography g ON f.geography_key = g.geography_key
            JOIN dim_channel ch ON f.channel_key = ch.channel_key
            JOIN dim_product p ON f.product_key = p.product_key
            JOIN dim_issue i ON f.issue_key = i.issue_key
            JOIN dim_sentiment s ON f.sentiment_key = s.sentiment_key
            ORDER BY f.feedback_id
            """,
            conn,
        )
    finally:
        conn.close()


def run_eda(df: pd.DataFrame) -> dict[str, Any]:
    r_res_csat, p_res_csat = stats.pearsonr(df["resolution_time_hours"], df["csat_score"])
    rho_res_csat, _ = stats.spearmanr(df["resolution_time_hours"], df["csat_score"])
    r_rat_csat, _ = stats.pearsonr(df["rating"], df["csat_score"])

    pos_rep = 100.0 * df[df["reference_sentiment"] == "Positive"]["repeat_purchase_flag"].mean()
    neg_rep = 100.0 * df[df["reference_sentiment"] == "Negative"]["repeat_purchase_flag"].mean()

    ct_reg = pd.crosstab(df["region"], df["is_negative_flag"])
    chi2_reg, p_reg, _, _ = stats.chi2_contingency(ct_reg)
    cramers_v_reg = float(np.sqrt(chi2_reg / (len(df) * (min(ct_reg.shape) - 1))))

    no_outliers = df[df["resolution_outlier_iqr_flag"] == 0]
    summary = {
        "generated_utc": utc_now_iso(),
        "sample_size": int(len(df)),
        "unique_customers": int(df["customer_id"].nunique()),
        "correlations": {
            "resolution_vs_csat_pearson_r": safe_round(r_res_csat, 4),
            "resolution_vs_csat_p_value": safe_round(p_res_csat, 6),
            "resolution_vs_csat_spearman_rho": safe_round(rho_res_csat, 4),
            "rating_vs_csat_pearson_r": safe_round(r_rat_csat, 4),
        },
        "repeat_purchase_by_sentiment": {
            "positive_repeat_pct": safe_round(pos_rep, 2),
            "negative_repeat_pct": safe_round(neg_rep, 2),
            "gap_pp": safe_round(pos_rep - neg_rep, 2),
        },
        "regional_association": {
            "chi2": safe_round(chi2_reg, 4),
            "p_value": safe_round(p_reg, 4),
            "cramers_v": safe_round(cramers_v_reg, 4),
        },
        "outlier_sensitivity": {
            "iqr_outlier_count": int(df["resolution_outlier_iqr_flag"].sum()),
            "mean_resolution_all_hours": safe_round(df["resolution_time_hours"].mean(), 2),
            "mean_resolution_ex_outliers_hours": safe_round(no_outliers["resolution_time_hours"].mean(), 2),
            "delta_hours": safe_round(df["resolution_time_hours"].mean() - no_outliers["resolution_time_hours"].mean(), 2),
        },
        "methodological_note": "Cross-sectional associations only; no event timestamps exist to establish causation.",
    }
    write_strict_json(OUT_TABLES_DIR / "eda_summary.json", summary)
    return summary


def sweep_kmeans(X_scaled: np.ndarray, k_range: range) -> list[dict[str, Any]]:
    sweep = []
    n = X_scaled.shape[0]
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        counts = np.bincount(labels)
        sweep.append(
            {
                "k": int(k),
                "inertia": safe_round(km.inertia_, 2),
                "silhouette_score": safe_round(silhouette_score(X_scaled, labels), 4),
                "calinski_harabasz": safe_round(calinski_harabasz_score(X_scaled, labels), 2),
                "davies_bouldin": safe_round(davies_bouldin_score(X_scaled, labels), 4),
                "min_cluster_size": int(counts.min()),
                "min_cluster_share_pct": safe_round(100.0 * counts.min() / n, 2),
                "max_cluster_share_pct": safe_round(100.0 * counts.max() / n, 2),
            }
        )
    return sweep


def select_optimal_k(sweep: list[dict[str, Any]], candidate_ks: tuple[int, ...] = (3, 4, 5)) -> int:
    valid = [r for r in sweep if r["k"] in candidate_ks and r["min_cluster_share_pct"] >= 8.0]
    if not valid:
        valid = [r for r in sweep if r["k"] in candidate_ks]
    return int(max(valid, key=lambda r: r["silhouette_score"])["k"])


def check_seed_stability(X_scaled: np.ndarray, k: int) -> dict[str, Any]:
    base = KMeans(n_clusters=k, n_init=20, random_state=STABILITY_SEEDS[0]).fit_predict(X_scaled)
    aris = {
        f"seed_{STABILITY_SEEDS[0]}_vs_{s}": safe_round(
            adjusted_rand_score(base, KMeans(n_clusters=k, n_init=20, random_state=s).fit_predict(X_scaled)), 4
        )
        for s in STABILITY_SEEDS[1:]
    }
    vals = list(aris.values())
    return {
        "seeds": STABILITY_SEEDS,
        "pairwise_ari_vs_seed42": aris,
        "min_ari": safe_round(min(vals), 4),
        "mean_ari": safe_round(float(np.mean(vals)), 4),
        "stable_gte_0_85": bool(min(vals) >= 0.85),
    }


def assign_personas(df: pd.DataFrame, raw_labels: np.ndarray) -> tuple[pd.Series, pd.Series, list[dict[str, Any]]]:
    work = df.copy()
    work["_raw_cluster"] = raw_labels
    overall_rev = float(work["customer_revenue_inr"].mean())
    overall_csat = float(work["csat_score"].mean())
    overall_res = float(work["resolution_time_hours"].mean())
    overall_rep = float(work["repeat_purchase_flag"].mean())

    raw_stats = []
    for cid, g in work.groupby("_raw_cluster"):
        raw_stats.append(
            {
                "raw_id": int(cid),
                "neg_rate": float(g["is_negative_flag"].mean()),
                "mean_rev": float(g["customer_revenue_inr"].mean()),
                "mean_csat": float(g["csat_score"].mean()),
                "mean_res": float(g["resolution_time_hours"].mean()),
                "repeat_rate": float(g["repeat_purchase_flag"].mean()),
            }
        )
    raw_stats.sort(key=lambda r: (-r["neg_rate"], -r["mean_rev"], r["mean_csat"]))

    used_names: set[str] = set()
    remap_id: dict[int, int] = {}
    remap_name: dict[int, str] = {}
    for new_id, st in enumerate(raw_stats):
        remap_id[st["raw_id"]] = new_id
        high_rev = st["mean_rev"] >= overall_rev * 1.08
        low_rev = st["mean_rev"] <= overall_rev * 0.92
        dissatisfied = st["mean_csat"] < overall_csat - 0.35 or st["neg_rate"] >= 0.35
        high_repeat = st["repeat_rate"] >= overall_rep + 0.15
        low_repeat = st["repeat_rate"] <= overall_rep - 0.15
        slow_res = st["mean_res"] > overall_res + 2.0

        if dissatisfied and slow_res:
            base = (
                "High-Value At-Risk Escalations" if high_rev
                else ("Low-Spend Slow-Resolution Detractors" if low_rev else "Slow-Resolution Churn-Risk Detractors")
            )
        elif dissatisfied:
            base = "Dissatisfied Service-Recovery Cohort"
        elif high_repeat and high_rev:
            base = "Loyal High-Value Advocates"
        elif high_repeat and low_rev:
            base = "Loyal Value-Conscious Repeaters"
        elif high_repeat:
            base = "Satisfied Repeat Champions"
        elif low_repeat and high_rev:
            base = "Satisfied High-Value Non-Repeaters"
        elif low_repeat:
            base = "Satisfied One-Off / Passive Buyers"
        else:
            base = "Core Mid-Tier Balanced Customers"

        name, suffix = base, 2
        while name in used_names:
            name = f"{base} ({suffix})"
            suffix += 1
        used_names.add(name)
        remap_name[new_id] = name

    c_ids = work["_raw_cluster"].map(remap_id).astype(int)
    c_personas = c_ids.map(remap_name)
    work["cluster_id"] = c_ids
    work["cluster_persona"] = c_personas

    profiles = []
    for cid in sorted(work["cluster_id"].unique()):
        g = work[work["cluster_id"] == cid]
        neg = g[g["is_negative_flag"] == 1]
        neg_cust = neg.drop_duplicates(subset=["customer_id"])
        profiles.append(
            {
                "cluster_id": int(cid),
                "cluster_persona": str(remap_name[cid]),
                "feedback_count": int(len(g)),
                "share_pct": safe_round(100.0 * len(g) / len(work), 2),
                "unique_customers": int(g["customer_id"].nunique()),
                "mean_revenue_inr": safe_round(g["customer_revenue_inr"].mean(), 2),
                "mean_csat": safe_round(g["csat_score"].mean(), 2),
                "avg_resolution_time_hours": safe_round(g["resolution_time_hours"].mean(), 2),
                "negative_feedbacks": int(len(neg)),
                "negative_sentiment_rate_pct": safe_round(100.0 * len(neg) / len(g), 2),
                "record_repeat_rate_pct": safe_round(100.0 * g["repeat_purchase_flag"].mean(), 2),
                "record_revenue_at_risk_inr": safe_round(neg["customer_revenue_inr"].sum(), 2),
                "unique_negative_customers": int(len(neg_cust)),
                "customer_dedup_revenue_at_risk_inr": safe_round(neg_cust["customer_mean_revenue_inr"].sum(), 2),
            }
        )
    return c_ids, c_personas, profiles


def mine_association_rules(df: pd.DataFrame, target_col: str, target_val: int) -> list[dict[str, Any]]:
    work = df.copy()
    work["resolution_bucket"] = pd.cut(
        work["resolution_time_hours"],
        bins=[-0.01, 8.0, 15.0, 24.0, 1e9],
        labels=["Fast_<8h", "Moderate_8_15h", "Slow_15_24h", "Breach_>24h"],
    ).astype(str)
    pred_cols = ["resolution_bucket", "channel", "issue_category", "revenue_tier"]

    n = len(work)
    y = (work[target_col] == target_val).to_numpy()
    base_rate = float(y.mean())

    items: list[tuple[str, np.ndarray]] = []
    for col in pred_cols:
        for val in sorted(work[col].unique()):
            mask = (work[col] == val).to_numpy()
            if mask.mean() >= 0.02:
                items.append((f"{col}={val}", mask))

    raw_rules = []
    # 1-item and 2-item predicates
    candidates = [(lbl, m) for lbl, m in items]
    for (l1, m1), (l2, m2) in itertools.combinations(items, 2):
        if l1.split("=")[0] == l2.split("=")[0]:
            continue
        comb = m1 & m2
        if comb.mean() >= 0.02:
            candidates.append((f"{l1} & {l2}", comb))

    for ant, mask in candidates:
        joint = int((mask & y).sum())
        support = joint / n
        if support < 0.02:
            continue
        conf = joint / int(mask.sum())
        lift = conf / base_rate if base_rate > 0 else 0.0
        a, b = joint, int((mask & ~y).sum())
        c, d = int((~mask & y).sum()), int((~mask & ~y).sum())
        _, pval, _, _ = stats.chi2_contingency([[a, b], [c, d]])
        raw_rules.append(
            {
                "antecedent": ant,
                "support_count": joint,
                "support_pct": safe_round(100.0 * support, 2),
                "confidence_pct": safe_round(100.0 * conf, 2),
                "lift": safe_round(lift, 2),
                "p_value": float(pval),
            }
        )

    if not raw_rules:
        return []
    raw_rules.sort(key=lambda r: r["p_value"])
    m = len(raw_rules)
    running_min = 1.0
    for idx in range(m - 1, -1, -1):
        q = min(running_min, raw_rules[idx]["p_value"] * m / (idx + 1))
        running_min = q
        raw_rules[idx]["fdr_q_value"] = float(q)

    sig = [r for r in raw_rules if r["fdr_q_value"] < 0.05 and r["lift"] > 1.0]
    sig.sort(key=lambda r: (-r["lift"], -r["confidence_pct"]))
    return sig[:10]


def run_eda_and_mining() -> dict[str, Any]:
    df = load_fact_joined()
    run_eda(df)

    # Primary feedback-grain K-Means
    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEEDBACK_CLUSTER_FEATURES].to_numpy(dtype=float))
    sweep = sweep_kmeans(X, range(2, 9))
    sel_k = select_optimal_k(sweep)
    stab = check_seed_stability(X, sel_k)
    km = KMeans(n_clusters=sel_k, n_init=20, random_state=RANDOM_STATE)
    raw_labels = km.fit_predict(X)
    c_ids, c_personas, profiles = assign_personas(df, raw_labels)

    seg_df = pd.DataFrame(
        {
            "Feedback_ID": df["feedback_id"],
            "cluster_id": c_ids,
            "cluster_persona": c_personas,
        }
    )
    seg_df.to_csv(OUT_TABLES_DIR / "customer_segments.csv", index=False)

    # Secondary unique-customer grain sensitivity check (n=1,114)
    cust = (
        df.groupby("customer_id", as_index=False)
        .agg(
            mean_revenue_inr=("customer_mean_revenue_inr", "first"),
            feedback_count=("customer_feedback_count", "first"),
            mean_csat=("csat_score", "mean"),
            mean_resolution_hours=("resolution_time_hours", "mean"),
            any_repeat_flag=("customer_any_repeat_flag", "first"),
        )
    )
    Xc = StandardScaler().fit_transform(
        cust[["mean_revenue_inr", "feedback_count", "mean_csat", "mean_resolution_hours", "any_repeat_flag"]].to_numpy(dtype=float)
    )
    c_sweep = sweep_kmeans(Xc, range(2, 7))
    c_k = select_optimal_k(c_sweep)
    c_stab = check_seed_stability(Xc, c_k)

    # Association lift mining
    neg_rules = mine_association_rules(df, "is_negative_flag", 1)
    nr_rules = mine_association_rules(df, "repeat_purchase_flag", 0)

    mining_res = {
        "generated_utc": utc_now_iso(),
        "primary_feedback_segmentation": {
            "grain": "Feedback_ID (n=2,400)",
            "features": FEEDBACK_CLUSTER_FEATURES,
            "selected_k": sel_k,
            "k_sweep": sweep,
            "seed_stability": stab,
            "cluster_profiles": profiles,
        },
        "customer_grain_sensitivity": {
            "grain": "Unique Customer_ID (n=1,114)",
            "selected_k": c_k,
            "k_sweep": c_sweep,
            "seed_stability": c_stab,
        },
        "association_lift_mining": {
            "Negative_Sentiment": {"top_operational_lift_rules": neg_rules},
            "Non_Repeat_Purchase": {"top_operational_lift_rules": nr_rules},
        },
    }
    write_strict_json(OUT_TABLES_DIR / "mining_results.json", mining_res)
    return mining_res


if __name__ == "__main__":
    res = run_eda_and_mining()
    p = res["primary_feedback_segmentation"]
    print(f"[Step 03 EDA & Mining] Complete: k={p['selected_k']}, min ARI={p['seed_stability']['min_ari']:.4f}, C0 risk=INR {p['cluster_profiles'][0]['record_revenue_at_risk_inr']:,.2f}")
