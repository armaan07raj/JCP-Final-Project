"""Shared paths and settings."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"

for _d in (RAW_DIR, PROCESSED_DIR, ARTIFACTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# SEC asks for a descriptive User-Agent with contact info. Set yours in .env.
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "JCP-Final-Project research@example.com")

# Browser-like UA for Wikipedia / Yahoo pages.
WEB_HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) JCP-Final-Project"}

PRICE_START = "2009-06-01"
BENCHMARK = "SPY"

# Prediction horizon: trading days after the filing (63 ~ one quarter, i.e. until the next filing).
HORIZON = 63
