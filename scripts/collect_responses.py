"""Collect raw LiteratureExplorer endpoint responses for the test set.

Reads ``data/testset.json``, skips questions already stored in
``data/responses.jsonl``, and for each remaining item calls:

- ``POST /v1/context`` for retrieved chunks
- ``POST /v1/chat/completions`` for the generated answer

Results are appended as one JSON object per line. Cached rows are reused so
the assignment's endpoint budget is not spent twice.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

import requests
from tqdm import tqdm

from scripts.config import (
    RESPONSES_PATH,
    TESTSET_PATH,
    Settings,
    configure_logging,
    load_settings,
)

logger = logging.getLogger(__name__)

CONTEXT_PATH = "/v1/context"
CHAT_PATH = "/v1/chat/completions"
DEFAULT_MAX_WORKERS = 2
MAX_HTTP_IN_FLIGHT = 3
MAX_ATTEMPTS = 5
BACKOFF_BASE_SECONDS = 1.0
BACKOFF_CAP_SECONDS = 16.0
REQUEST_TIMEOUT_SECONDS = 60.0
RETRYABLE_STATUS_CODES = frozenset({429, 502})


class TestItem(TypedDict):
    question: str
    question_type: str
    reference_answer: str
    source_document: str


class ResponseRecord(TypedDict):
    question: str
    question_type: str
    reference_answer: str
    source_document: str
    contexts: list[str]
    answer: str
    timestamp: str
    latency_context: float
    latency_chat: float


class CollectionStats(TypedDict):
    total_questions: int
    cached_reused: int
    new_endpoint_calls: int
    average_latency: float | None


class EndpointError(RuntimeError):
    """Raised when the LiteratureExplorer endpoint cannot complete a request."""


def log_event(event: str, **fields: object) -> None:
    """Emit a single structured log line of ``key=value`` pairs."""
    extras = " ".join(f"{key}={value!r}" for key, value in fields.items())
    logger.info("%s %s", event, extras)


def join_endpoint_url(base_url: str, path: str) -> str:
    """Join the configured base URL with an API path without duplicating ``/v1``."""
    base = base_url.rstrip("/")
    suffix = path if path.startswith("/") else f"/{path}"
    if base.endswith("/v1") and suffix.startswith("/v1/"):
        suffix = suffix[3:]
    return f"{base}{suffix}"


def parse_retry_after(response: requests.Response, fallback: float) -> float:
    """Use ``Retry-After`` when present, otherwise the exponential fallback."""
    header = response.headers.get("Retry-After")
    if header is None:
        return fallback
    try:
        return max(0.0, float(header))
    except ValueError:
        return fallback


def extract_contexts(payload: Any) -> list[str]:
    """Normalise a ``/v1/context`` body into a list of chunk strings."""
    if isinstance(payload, list):
        return [_as_text(item) for item in payload]
    if not isinstance(payload, dict):
        return [_as_text(payload)]

    for key in ("chunks", "contexts", "documents", "results", "data"):
        value = payload.get(key)
        if isinstance(value, list):
            return [_as_text(item) for item in value]
        if isinstance(value, dict):
            nested = extract_contexts(value)
            if nested:
                return nested
    return []


def extract_answer(payload: Any) -> str:
    """Normalise a ``/v1/chat/completions`` body into a single answer string."""
    if isinstance(payload, str):
        return payload
    if not isinstance(payload, dict):
        return _as_text(payload)

    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict) and message.get("content") is not None:
                return _as_text(message["content"])
            if first.get("text") is not None:
                return _as_text(first["text"])

    for key in ("answer", "response", "content", "output"):
        if key in payload and payload[key] is not None:
            return _as_text(payload[key])
    return json.dumps(payload, ensure_ascii=False)


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("text", "content", "chunk", "page_content", "document"):
            inner = value.get(key)
            if isinstance(inner, str):
                return inner
        return json.dumps(value, ensure_ascii=False)
    return str(value)


class LiteratureExplorerClient:
    """Thin HTTP client with bounded concurrency and finite retries."""

    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.endpoint_base_url
        self._headers = {
            "Authorization": f"Bearer {settings.endpoint_api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        self._tls = threading.local()
        self._http_slots = threading.BoundedSemaphore(MAX_HTTP_IN_FLIGHT)

    def _session(self) -> requests.Session:
        session = getattr(self._tls, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update(self._headers)
            self._tls.session = session
        return session

    def close(self) -> None:
        session = getattr(self._tls, "session", None)
        if session is not None:
            session.close()

    def retrieve_context(self, question: str) -> tuple[list[str], float]:
        payload, latency = self._post_json(
            CONTEXT_PATH,
            {"query": question},
        )
        return extract_contexts(payload), latency

    def generate_answer(self, question: str) -> tuple[str, float]:
        payload, latency = self._post_json(
            CHAT_PATH,
            {
                "messages": [{"role": "user", "content": question}],
                "stream": False,
            },
        )
        return extract_answer(payload), latency

    def _post_json(self, path: str, body: dict[str, Any]) -> tuple[Any, float]:
        url = join_endpoint_url(self._base_url, path)
        last_error: Exception | None = None

        for attempt in range(1, MAX_ATTEMPTS + 1):
            started = time.perf_counter()
            try:
                with self._http_slots:
                    response = self._session().post(
                        url,
                        json=body,
                        timeout=REQUEST_TIMEOUT_SECONDS,
                    )
            except requests.RequestException as exc:
                last_error = exc
                delay = _backoff_seconds(attempt)
                log_event(
                    "http_transport_retry",
                    path=path,
                    attempt=attempt,
                    max_attempts=MAX_ATTEMPTS,
                    delay_seconds=round(delay, 3),
                    error=str(exc),
                )
                if attempt == MAX_ATTEMPTS:
                    raise EndpointError(f"{path} failed after {MAX_ATTEMPTS} attempts: {exc}") from exc
                time.sleep(delay)
                continue

            latency = time.perf_counter() - started
            if response.status_code in RETRYABLE_STATUS_CODES:
                delay = parse_retry_after(response, _backoff_seconds(attempt))
                log_event(
                    "http_status_retry",
                    path=path,
                    status=response.status_code,
                    attempt=attempt,
                    max_attempts=MAX_ATTEMPTS,
                    delay_seconds=round(delay, 3),
                    latency_seconds=round(latency, 3),
                )
                if attempt == MAX_ATTEMPTS:
                    raise EndpointError(
                        f"{path} returned HTTP {response.status_code} after {MAX_ATTEMPTS} attempts"
                    )
                time.sleep(delay)
                continue

            if not response.ok:
                raise EndpointError(
                    f"{path} returned HTTP {response.status_code}: {response.text[:500]}"
                )

            try:
                payload: Any = response.json()
            except ValueError as exc:
                raise EndpointError(f"{path} returned non-JSON body") from exc

            log_event(
                "http_ok",
                path=path,
                status=response.status_code,
                attempt=attempt,
                latency_seconds=round(latency, 3),
            )
            return payload, latency

        raise EndpointError(f"{path} failed: {last_error}")


def _backoff_seconds(attempt: int) -> float:
    return min(BACKOFF_CAP_SECONDS, BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))


def load_testset(path: Path) -> list[TestItem]:
    """Load and validate the evaluation questions."""
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list):
        raise ValueError(f"{path} must contain a JSON array")

    items: list[TestItem] = []
    for index, row in enumerate(raw):
        if not isinstance(row, dict) or not str(row.get("question", "")).strip():
            raise ValueError(f"{path} item {index} is missing a question")
        items.append(
            {
                "question": str(row["question"]),
                "question_type": str(row.get("question_type", "")),
                "reference_answer": str(row.get("reference_answer", "")),
                "source_document": str(row.get("source_document", "")),
            }
        )
    return items


def load_cached_responses(path: Path) -> dict[str, ResponseRecord]:
    """Index complete JSONL records by question text. The first hit wins."""
    cache: dict[str, ResponseRecord] = {}
    if not path.exists() or path.stat().st_size == 0:
        return cache

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                logger.warning("Skipping malformed cache line %s", line_number)
                continue
            record = _as_response_record(row)
            if record is None:
                logger.warning("Skipping incomplete cache line %s", line_number)
                continue
            cache.setdefault(record["question"], record)
    return cache


def _as_response_record(row: Any) -> ResponseRecord | None:
    if not isinstance(row, dict):
        return None
    question = row.get("question")
    contexts = row.get("contexts")
    if not isinstance(question, str) or not question.strip():
        return None
    if not isinstance(contexts, list):
        return None
    if "answer" not in row or "latency_context" not in row or "latency_chat" not in row:
        return None
    return {
        "question": question,
        "question_type": str(row.get("question_type", "")),
        "reference_answer": str(row.get("reference_answer", "")),
        "source_document": str(row.get("source_document", "")),
        "contexts": [_as_text(item) for item in contexts],
        "answer": _as_text(row.get("answer")),
        "timestamp": str(row.get("timestamp", "")),
        "latency_context": float(row["latency_context"]),
        "latency_chat": float(row["latency_chat"]),
    }


def append_record(path: Path, record: ResponseRecord) -> None:
    """Append one JSONL record. Callers must serialise writes."""
    encoded = json.dumps(record, ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(encoded)
        handle.flush()


def collect_one(
    item: TestItem,
    client: LiteratureExplorerClient,
    cache: dict[str, ResponseRecord],
    cache_lock: threading.Lock,
    output_path: Path,
) -> tuple[ResponseRecord, bool]:
    """Return ``(record, from_cache)`` for a single test item."""
    question = item["question"]
    with cache_lock:
        cached = cache.get(question)
        if cached is not None:
            return cached, True

    log_event("collect_start", question=question, question_type=item["question_type"])
    try:
        contexts, latency_context = client.retrieve_context(question)
        answer, latency_chat = client.generate_answer(question)
    except Exception as exc:
        raise EndpointError(f"Failed for question {question!r}: {exc}") from exc
    record: ResponseRecord = {
        "question": question,
        "question_type": item["question_type"],
        "reference_answer": item["reference_answer"],
        "source_document": item["source_document"],
        "contexts": contexts,
        "answer": answer,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "latency_context": round(latency_context, 6),
        "latency_chat": round(latency_chat, 6),
    }

    with cache_lock:
        if question in cache:
            return cache[question], True
        cache[question] = record
        append_record(output_path, record)

    log_event(
        "collect_stored",
        question=question,
        n_contexts=len(contexts),
        latency_context=record["latency_context"],
        latency_chat=record["latency_chat"],
    )
    return record, False


def collect_responses(
    settings: Settings,
    testset_path: Path = TESTSET_PATH,
    output_path: Path = RESPONSES_PATH,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> tuple[CollectionStats, int]:
    """Collect or reuse a response for every test-set question."""
    missing = settings.missing("endpoint_api_key", "endpoint_base_url")
    if missing:
        raise SystemExit(
            "Missing required environment variables: " + ", ".join(missing)
        )
    if max_workers < 1 or max_workers > 3:
        raise ValueError("max_workers must be between 1 and 3")

    items = load_testset(testset_path)
    cache = load_cached_responses(output_path)
    cache_lock = threading.Lock()
    client = LiteratureExplorerClient(settings)

    cached_reused = 0
    new_questions = 0
    failed_questions = 0
    new_latencies: list[float] = []

    log_event(
        "collection_begin",
        n_questions=len(items),
        n_cached=len(cache),
        max_workers=max_workers,
        output=str(output_path),
    )

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    collect_one,
                    item,
                    client,
                    cache,
                    cache_lock,
                    output_path,
                )
                for item in items
            ]
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Collecting responses",
            ):
                try:
                    record, from_cache = future.result()
                except Exception:
                    failed_questions += 1
                    logger.exception("Question collection failed")
                    continue
                if from_cache:
                    cached_reused += 1
                    log_event("cache_hit", question=record["question"])
                else:
                    new_questions += 1
                    new_latencies.append(record["latency_context"] + record["latency_chat"])
    finally:
        client.close()

    average_latency = (
        sum(new_latencies) / len(new_latencies) if new_latencies else None
    )
    stats: CollectionStats = {
        "total_questions": len(items),
        "cached_reused": cached_reused,
        "new_endpoint_calls": new_questions * 2,
        "average_latency": average_latency,
    }
    log_event("collection_done", failed_questions=failed_questions, **stats)
    return stats, failed_questions


def print_summary(stats: CollectionStats) -> None:
    """Print the required run summary to stdout."""
    average = stats["average_latency"]
    average_text = f"{average:.3f}s" if average is not None else "n/a (no new calls)"
    print(f"total questions: {stats['total_questions']}")
    print(f"cached responses reused: {stats['cached_reused']}")
    print(f"new endpoint calls made: {stats['new_endpoint_calls']}")
    print(f"average latency: {average_text}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect LiteratureExplorer responses for the evaluation test set."
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help="Parallel questions to process (1-3, default: 2).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for response collection."""
    configure_logging()
    args = parse_args()
    settings = load_settings()
    stats, failed_questions = collect_responses(settings, max_workers=args.max_workers)
    print_summary(stats)
    if failed_questions:
        raise SystemExit(
            f"{failed_questions} question(s) failed. Cached and successful rows were kept."
        )


if __name__ == "__main__":
    main()
