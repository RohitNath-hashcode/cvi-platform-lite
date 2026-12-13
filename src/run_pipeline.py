"""One-command pipeline runner for InsightRetail India CVI Platform (Lite).

Executes the full InsightRetail-only data-to-decision workflow:
  01. ETL & Non-Destructive Data Quality
  02. SQLite Star Schema Data Warehouse Build
  03. Exploratory Analytics, K-Means Segmentation & Association Lift
  04. Leakage-Free NLP Sentiment & Topic Modeling (NMF vs. LDA)
  05. Integrated Warehouse Write-Back & Action Playbook Generation
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    t0 = time.perf_counter()
    steps = [
        ("01_etl_and_quality", "run_etl"),
        ("02_build_warehouse", "build_warehouse"),
        ("03_eda_and_mining", "run_eda_and_mining"),
        ("04_nlp_sentiment_and_topics", "run_nlp"),
        ("05_integrate_intelligence", "integrate_intelligence"),
    ]
    for mod_name, fn_name in steps:
        ts = time.perf_counter()
        mod = importlib.import_module(f"src.{mod_name}")
        getattr(mod, fn_name)()
        print(f"  [OK] {mod_name}.{fn_name}() completed in {time.perf_counter() - ts:.2f}s")
    print(f"\n[CVI Lite Pipeline] All 5 stages complete in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
