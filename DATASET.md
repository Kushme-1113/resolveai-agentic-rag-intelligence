# Dataset & Knowledge Base Card — ResolveAI

## 1. CFPB Consumer Complaint Dataset (`CC0 1.0 Public Domain`)
- **Primary Source:** Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database accessed reproducibly via the CC0 1.0 Parquet mirror (`BEE-spoke-data/consumer-finance-complaints`, `has-text` configuration) over DuckDB HTTPFS (`src/data_pipeline.py`).
- **Balanced Subset:** `7,500` narratives (`1,500` per class across `Checking or savings`, `Credit card`, `Credit reporting`, `Debt collection`, `Mortgage`), deterministically sampled (`MD5(complaint_id)`) across `2023-01-01` to `2024-02-08`.
- **Chronological Split (`>= 2023-10-19`):** `6,000` training records (`1,184–1,215` per class) and `1,500` strictly future test records (`285–316` per class).
- **Privacy & PII Safeguard:** Secondary regex scrubbing removes residual emails, phone numbers, and 6+ digit account strings on top of CFPB's native `XXXX` masking (`0` unredacted emails verified post-redaction). Raw complaint narratives (`data/raw/*.parquet`, `data/processed/*.parquet`) are excluded from Git redistribution; only aggregated anonymized CSV metrics live in `demo_data/`.
- **Sampling Bias Disclosure:** CFPB complaints are NOT a statistical random sample of U.S. financial consumers; volume depends on institution asset reporting thresholds (`>= $10B`), consumer awareness, and voluntary filing.

## 2. Public Regulatory Knowledge Base (`kb/`, `31` Indexed Chunks)
- `DOC_FCRA_01`: Credit Reporting & Fair Credit Reporting Act (FCRA)
- `DOC_FDCPA_02`: Debt Collection, FDCPA & Regulation F (7-in-7 rule, validation notices)
- `DOC_REGZ_03`: Credit Card Disputes & Regulation Z ($50 unauthorized liability cap, 60-day notice)
- `DOC_REGE_04`: Checking/Debit & Regulation E ($50 / $500 liability tiers, 10-day investigation/provisional credit)
- `DOC_RESPA_05`: Mortgage Servicing & RESPA Regulation X (QWR 5-day ack / 30-day response, escrow, 120-day foreclosure protection)
- `DOC_CFPB_06`: CFPB Complaint Process & Timely Response Metrics (15-day timely benchmark)
