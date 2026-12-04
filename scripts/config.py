"""Shared paths and environment settings for the evaluation scripts."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORT_DIR = PROJECT_ROOT / "report"

TESTSET_PATH = DATA_DIR / "testset.json"
RESPONSES_PATH = DATA_DIR / "responses.jsonl"
TESTSET_WITH_GOLD_PATH = DATA_DIR / "testset_with_gold.json"
DOCUMENT_CATALOG_PATH = DATA_DIR / "document_catalog.csv"
RAGAS_RESULTS_PATH = RESULTS_DIR / "ragas_results.csv"
RAGAS_SUMMARY_PATH = RESULTS_DIR / "ragas_summary.json"
RAGAS_REPORT_PATH = RESULTS_DIR / "ragas_report.md"
SYSTEM_TEST_RESULTS_PATH = RESULTS_DIR / "system_test_results.json"
RESPONSE_ANALYSIS_PATH = RESULTS_DIR / "response_analysis.md"
GOLD_GENERATION_REPORT_PATH = RESULTS_DIR / "gold_generation_report.md"

_ENV_FIELDS: dict[str, str] = {
    "endpoint_api_key": "ENDPOINT_API_KEY",
    "endpoint_base_url": "ENDPOINT_BASE_URL",
    "lehmus_api_key": "LEHMUS_API_KEY",
    "lehmus_base_url": "LEHMUS_BASE_URL",
    "lehmus_model": "LEHMUS_MODEL",
}


@dataclass(frozen=True)
class Settings:
    """Values read from the process environment and an optional `.env` file."""

    endpoint_api_key: str
    endpoint_base_url: str
    lehmus_api_key: str
    lehmus_base_url: str
    lehmus_model: str

    def missing(self, *field_names: str) -> list[str]:
        """Return environment variable names that are unset for the given fields."""
        missing_names: list[str] = []
        for field_name in field_names:
            env_name = _ENV_FIELDS[field_name]
            if not getattr(self, field_name):
                missing_names.append(env_name)
        return missing_names


def load_settings() -> Settings:
    """Load settings from `.env` at the project root, then the environment."""
    load_dotenv(PROJECT_ROOT / ".env")
    values = {
        field_name: os.getenv(env_name, "").strip()
        for field_name, env_name in _ENV_FIELDS.items()
    }
    return Settings(**values)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure a single console log format for the CLI scripts."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
