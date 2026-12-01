"""DuckDB analytical warehouse and read-only SQL interface for ResolveAI."""

from pathlib import Path
from typing import Dict, List
import duckdb
import pandas as pd

from src.config import DEMO_DIR, PROCESSED_DIR, PRODUCT_GROUPS, SQL_DIR, get_logger

logger = get_logger(__name__)
DEFAULT_DB_PATH = PROCESSED_DIR / "resolveai.duckdb"
DEFAULT_SQL_PATH = SQL_DIR / "complaint_queries.sql"


def build_duckdb(
    structured_pq: Path = PROCESSED_DIR / "cfpb_structured.parquet",
    db_path: Path = DEFAULT_DB_PATH,
) -> Path:
    """Load PII-free structured complaint metadata into DuckDB."""
    if db_path.exists():
        db_path.unlink()
    with duckdb.connect(str(db_path)) as conn:
        conn.execute(
            f"CREATE TABLE complaints AS SELECT * FROM read_parquet('{structured_pq.as_posix()}');"
        )
    logger.info("Built ResolveAI DuckDB at %s", db_path)
    return db_path


def parse_named_queries(sql_path: Path = DEFAULT_SQL_PATH) -> Dict[str, str]:
    queries: Dict[str, str] = {}
    cur = None
    buf = []
    for line in sql_path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("-- name:"):
            if cur and buf:
                queries[cur] = "\n".join(buf).strip()
                buf = []
            cur = line.split(":", 1)[1].strip()
        else:
            buf.append(line)
    if cur and buf:
        queries[cur] = "\n".join(buf).strip()
    return queries


def run_analytical_queries(
    db_path: Path = DEFAULT_DB_PATH, sql_path: Path = DEFAULT_SQL_PATH
) -> Dict[str, pd.DataFrame]:
    queries = parse_named_queries(sql_path)
    res: Dict[str, pd.DataFrame] = {}
    with duckdb.connect(str(db_path), read_only=True) as conn:
        for name, sql in queries.items():
            res[name] = conn.execute(sql).df()
    return res


def safe_readonly_product_stats(
    product_filter: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> List[Dict[str, object]]:
    """Bounded, parameterized read-only SQL tool exposed to the LangGraph agent.

    Prevents arbitrary SQL execution or prompt-injected DROP/DELETE statements.
    """
    if not db_path.exists():
        demo_csv = DEMO_DIR / "product_summary.csv"
        if not demo_csv.exists():
            return []
        df = pd.read_csv(demo_csv).rename(
            columns={"total_complaints": "complaints", "timely_response_pct": "timely_pct"}
        )
        if product_filter and product_filter in PRODUCT_GROUPS:
            df = df[df["product_group"] == product_filter]
        return df.to_dict(orient="records")
    with duckdb.connect(str(db_path), read_only=True) as conn:
        if product_filter and product_filter in PRODUCT_GROUPS:
            df = conn.execute(
                """
                SELECT product_group, COUNT(*) AS complaints,
                       ROUND(AVG(CASE WHEN timely='Yes' THEN 1.0 ELSE 0.0 END)*100, 1) AS timely_pct,
                       MODE(company_response) AS top_response
                FROM complaints
                WHERE product_group = ?
                GROUP BY product_group
                """,
                [product_filter],
            ).df()
        else:
            df = conn.execute(
                """
                SELECT product_group, COUNT(*) AS complaints,
                       ROUND(AVG(CASE WHEN timely='Yes' THEN 1.0 ELSE 0.0 END)*100, 1) AS timely_pct,
                       MODE(company_response) AS top_response
                FROM complaints
                GROUP BY product_group
                ORDER BY complaints DESC
                """
            ).df()
    return df.to_dict(orient="records")
