"""Configuration, device detection, and logging for ResolveAI."""

import logging
import os
from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DEMO_DIR = BASE_DIR / "demo_data"
KB_DIR = BASE_DIR / "kb"
MODELS_DIR = BASE_DIR / "models"
CHARTS_DIR = BASE_DIR / "charts"
SQL_DIR = BASE_DIR / "sql"
WORKFLOWS_DIR = BASE_DIR / "workflows"
MLRUNS_DIR = BASE_DIR / "mlruns"

CFPB_API_URL = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"

PRODUCT_GROUPS = [
    "Credit reporting",
    "Debt collection",
    "Credit card",
    "Checking or savings",
    "Mortgage",
]


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
        logger.addHandler(h)
    logger.setLevel(getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO))
    return logger
