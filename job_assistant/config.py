"""Configuration loader for Job Application Assistant."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESUMES_DIR = DATA_DIR / "resumes"
JOBS_DIR = DATA_DIR / "job_postings"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

load_dotenv(PROJECT_ROOT / ".env")

LEHMUS_API_KEY: str = os.getenv("LEHMUS_API_KEY", "").strip()
LEHMUS_ENDPOINT: str = os.getenv(
    "LEHMUS_ENDPOINT", "https://api.lehmus-ai.oulu.fi/v1/responses"
).strip()
LEHMUS_FAST_MODEL: str = os.getenv(
    "LEHMUS_FAST_MODEL", os.getenv("LEHMUS_MODEL", "wnofibsjlomanbprgbdp")
).strip()
LEHMUS_STRONG_MODEL: str = os.getenv(
    "LEHMUS_STRONG_MODEL", LEHMUS_FAST_MODEL
).strip()
LEHMUS_TIMEOUT_SECONDS: float = float(os.getenv("LEHMUS_TIMEOUT_SECONDS", "90"))
