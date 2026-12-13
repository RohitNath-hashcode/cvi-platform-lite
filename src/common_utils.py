"""Shared deterministic utilities for InsightRetail India CVI Platform (Lite).

Strictly scoped to the InsightRetail India Customer Voice analytical dataset (2,400 rows).
Provides RFC-compliant JSON serialization (`allow_nan=False`), canonical paths,
and SQLite connection helpers with foreign keys enforced.
"""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
STAGING_DIR = DATA_DIR / "staging"
PROCESSED_DIR = DATA_DIR / "processed"
WAREHOUSE_DIR = DATA_DIR / "warehouse"
SQL_DIR = PROJECT_ROOT / "sql"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUT_TABLES_DIR = OUTPUTS_DIR / "tables"

STAGED_CSV = STAGING_DIR / "customer_voice_staged.csv"
CURATED_CSV = PROCESSED_DIR / "customer_voice_curated.csv"
WAREHOUSE_DB = WAREHOUSE_DIR / "insight_retail_dw.db"

SCHEMA_SQL = SQL_DIR / "schema.sql"
KPI_VIEWS_SQL = SQL_DIR / "kpi_views.sql"
INTEL_VIEWS_SQL = SQL_DIR / "intel_views.sql"

CLIENT_WORKBOOK = RAW_DIR / "Client Data Set for Student Project Workbook (3).xlsx"
COMPETITOR_WORKBOOK = RAW_DIR / "Competitor Alpha Data Set for Student.xlsx"
TEMPLATE_WORKBOOK = RAW_DIR / "Sample Student Data Analysis Template.xlsx"
WORD_WORKBOOK = (
    RAW_DIR / "Major Project-Project Workbook Upload_ Submission Mandatory (2).docx"
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def to_python_primitive(obj: Any) -> Any:
    """Recursively convert numpy/pandas/Path objects into strict JSON-safe primitives."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): to_python_primitive(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_python_primitive(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(
            (to_python_primitive(v) for v in obj),
            key=lambda x: (x is None, str(x)),
        )
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.ndarray, pd.Index, pd.Series)):
        return [to_python_primitive(v) for v in obj.tolist()]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (pd.Timestamp, datetime)):
        return None if pd.isna(obj) else obj.isoformat()
    if obj is pd.NA or obj is pd.NaT:
        return None
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return obj if isinstance(obj, str) else str(obj)


def safe_round(val: Any, digits: int = 4) -> float | None:
    """Safely round a numeric scalar, returning None for NaN/Inf/None."""
    if val is None:
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(fval) or math.isinf(fval):
        return None
    return round(fval, digits)


def write_strict_json(path: Path, payload: Any) -> None:
    """Serialize payload as strict RFC-compliant JSON with allow_nan=False."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(to_python_primitive(payload), fh, indent=2, allow_nan=False, ensure_ascii=False)


def get_sqlite_connection(
    db_path: Path = WAREHOUSE_DB, *, read_only: bool = False
) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enforced and Row factory enabled."""
    if read_only:
        uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
    else:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn
