"""Reproducible CFPB bulk CSV acquisition (streaming from zip) and PII redaction."""

from pathlib import Path
import re
from typing import Dict, List
import zipfile
import pandas as pd
import requests

from src.config import PROCESSED_DIR, PRODUCT_GROUPS, RAW_DIR, get_logger

logger = get_logger(__name__)

CFPB_HF_PARQUET_SHARDS = [
    "https://huggingface.co/datasets/BEE-spoke-data/consumer-finance-complaints/resolve/main/has-text/train-00000-of-00003.parquet",
    "https://huggingface.co/datasets/BEE-spoke-data/consumer-finance-complaints/resolve/main/has-text/train-00001-of-00003.parquet",
]

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}")
_ACCT_RE = re.compile(r"\b\d{6,}\b")


def redact_pii(text: str) -> str:
    """Apply secondary regex PII redaction on top of CFPB's XXXX masking."""
    if not text:
        return ""
    s = _EMAIL_RE.sub("[REDACTED_EMAIL]", str(text))
    s = _PHONE_RE.sub("[REDACTED_PHONE]", s)
    s = _ACCT_RE.sub("[REDACTED_NUM]", s)
    return re.sub(r"\s+", " ", s).strip()


def _map_product_group(raw_prod: str) -> str | None:
    p = str(raw_prod).lower()
    if "credit reporting" in p:
        return "Credit reporting"
    if "debt collection" in p:
        return "Debt collection"
    if "credit card" in p:
        return "Credit card"
    if "checking or savings" in p:
        return "Checking or savings"
    if "mortgage" in p:
        return "Mortgage"
    return None


def fetch_cfpb_complaints(
    raw_dir: Path = RAW_DIR,
    per_product: int = 1500,
    date_min: str = "2023-01-01",
    force: bool = False,
) -> Path:
    """Fetch balanced, PII-redacted CFPB narrative records from CC0-1.0 HuggingFace Parquet mirror via DuckDB HTTPFS."""
    import duckdb

    raw_dir.mkdir(parents=True, exist_ok=True)
    out_pq = raw_dir / "cfpb_complaints_raw.parquet"
    if out_pq.exists() and not force:
        logger.info("Using cached CFPB Parquet subset: %s", out_pq)
        return out_pq

    logger.info("Querying CFPB CC0-1.0 Parquet mirror via DuckDB HTTPFS (up to %d per product >= %s)...", per_product, date_min)
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    urls_sql = ", ".join(f"'{u}'" for u in CFPB_HF_PARQUET_SHARDS)
    query = f"""
    WITH filtered AS (
        SELECT
            CAST("Complaint ID" AS VARCHAR) AS complaint_id,
            "Date received" AS date_received_str,
            "Product" AS raw_product,
            "Issue" AS issue,
            "Sub-issue" AS sub_issue,
            "Company response to consumer" AS company_response,
            "Timely response?" AS timely,
            "State" AS state,
            "Submitted via" AS submitted_via,
            "Consumer complaint narrative" AS raw_narrative,
            CASE
                WHEN LOWER("Product") LIKE '%credit reporting%' THEN 'Credit reporting'
                WHEN LOWER("Product") LIKE '%debt collection%' THEN 'Debt collection'
                WHEN LOWER("Product") LIKE '%credit card%' THEN 'Credit card'
                WHEN LOWER("Product") LIKE '%checking or savings%' THEN 'Checking or savings'
                WHEN LOWER("Product") LIKE '%mortgage%' THEN 'Mortgage'
                ELSE NULL
            END AS product_group
        FROM read_parquet([{urls_sql}])
        WHERE "Consumer complaint narrative" IS NOT NULL
          AND LENGTH("Consumer complaint narrative") >= 40
          AND "Date received" >= '{date_min}'
    ),
    ranked AS (
        SELECT *,
               ROW_NUMBER() OVER (PARTITION BY product_group ORDER BY MD5(complaint_id) ASC) AS rn
        FROM filtered
        WHERE product_group IS NOT NULL
    )
    SELECT complaint_id, date_received_str, product_group, raw_product, issue, sub_issue,
           company_response, timely, state, submitted_via, raw_narrative
    FROM ranked
    WHERE rn <= {int(per_product)}
    """
    df_raw = con.execute(query).df()
    con.close()

    df = pd.DataFrame(
        {
            "complaint_id": df_raw["complaint_id"].astype(str),
            "date_received": pd.to_datetime(df_raw["date_received_str"], errors="coerce"),
            "product_group": df_raw["product_group"],
            "raw_product": df_raw["raw_product"].astype(str),
            "issue": df_raw["issue"].fillna("Unknown").astype(str),
            "sub_issue": df_raw["sub_issue"].fillna("").astype(str),
            "company_response": df_raw["company_response"].fillna("Unknown").astype(str),
            "timely": df_raw["timely"].fillna("Unknown").astype(str),
            "state": df_raw["state"].fillna("Unknown").astype(str),
            "submitted_via": df_raw["submitted_via"].fillna("Unknown").astype(str),
            "narrative_clean": df_raw["raw_narrative"].astype(str).apply(redact_pii),
        }
    )
    df = df.dropna(subset=["date_received"]).drop_duplicates("complaint_id").sort_values("date_received").reset_index(drop=True)
    df.to_parquet(out_pq, index=False)
    logger.info("Saved %d PII-redacted CFPB records (%s) to %s", len(df), df["product_group"].value_counts().to_dict(), out_pq)
    return out_pq


def prepare_structured_and_split(
    raw_pq: Path = RAW_DIR / "cfpb_complaints_raw.parquet",
    processed_dir: Path = PROCESSED_DIR,
) -> Dict[str, object]:
    """Prepare structured metadata (no raw narrative redistribution) + temporal 80/20 split."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(raw_pq)
    emails_remaining = int(df["narrative_clean"].str.contains(_EMAIL_RE, regex=True).sum())

    cutoff_idx = int(len(df) * 0.80)
    cutoff_date = str(df.iloc[cutoff_idx]["date_received"].date())
    df["split"] = ["train" if i < cutoff_idx else "test" for i in range(len(df))]

    df.to_parquet(processed_dir / "cfpb_ml_corpus.parquet", index=False)
    meta_cols = [
        "complaint_id",
        "date_received",
        "product_group",
        "issue",
        "company_response",
        "timely",
        "state",
        "submitted_via",
        "split",
    ]
    df[meta_cols].to_parquet(processed_dir / "cfpb_structured.parquet", index=False)

    return {
        "source": "CFPB Consumer Complaint Database via CC0-1.0 Parquet mirror (BEE-spoke-data/consumer-finance-complaints, Public Domain)",
        "total_complaints": int(len(df)),
        "product_counts": df["product_group"].value_counts().to_dict(),
        "date_min": str(df["date_received"].min().date()),
        "date_max": str(df["date_received"].max().date()),
        "temporal_split_cutoff_date": cutoff_date,
        "train_count": int((df["split"] == "train").sum()),
        "test_count": int((df["split"] == "test").sum()),
        "unredacted_emails_detected": emails_remaining,
        "sampling_bias_note": (
            "CFPB database is not a statistical sample of all financial consumers; volumes reflect "
            "institution market share, mandatory publication thresholds (assets >= $10B), and voluntary submission."
        ),
    }
