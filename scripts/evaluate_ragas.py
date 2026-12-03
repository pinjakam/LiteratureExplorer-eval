"""Score collected RAG responses with RAGAS.

Later this script will read ``data/responses.jsonl``, compute the chosen RAGAS
metrics, and write ``results/ragas_results.csv``. It does not score anything yet.
"""

from __future__ import annotations

import logging

from scripts.config import (
    RAGAS_RESULTS_PATH,
    RESPONSES_PATH,
    configure_logging,
    load_settings,
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Entry point for RAGAS evaluation."""
    configure_logging()
    settings = load_settings()
    missing = settings.missing("lehmus_api_key", "lehmus_base_url")
    if missing:
        logger.warning("Model settings are not set yet: %s", ", ".join(missing))

    logger.info("Responses path: %s", RESPONSES_PATH)
    logger.info("RAGAS results path: %s", RAGAS_RESULTS_PATH)
    logger.info("RAGAS evaluation is not implemented yet.")

    # TODO: Load raw responses from RESPONSES_PATH.
    # TODO: Build a RAGAS dataset from questions, answers, contexts, and references.
    # TODO: Run the selected metrics and write RAGAS_RESULTS_PATH.


if __name__ == "__main__":
    main()
