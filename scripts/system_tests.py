"""Run system-level checks against LiteratureExplorer.

Later this script will record pass/fail checks that sit outside RAGAS scores,
such as endpoint reachability and response shape, in
``results/system_test_results.json``. It does not run those checks yet.
"""

from __future__ import annotations

import logging

from scripts.config import (
    SYSTEM_TEST_RESULTS_PATH,
    configure_logging,
    load_settings,
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Entry point for system tests."""
    configure_logging()
    settings = load_settings()
    missing = settings.missing("endpoint_api_key", "endpoint_base_url")
    if missing:
        logger.warning("Endpoint settings are not set yet: %s", ", ".join(missing))

    logger.info("System test results path: %s", SYSTEM_TEST_RESULTS_PATH)
    logger.info("System tests are not implemented yet.")

    # TODO: Define the system checks and their expected outcomes.
    # TODO: Execute the checks against the configured endpoint.
    # TODO: Write a structured summary to SYSTEM_TEST_RESULTS_PATH.


if __name__ == "__main__":
    main()
