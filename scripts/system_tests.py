"""Black-box system tests for LiteratureExplorer, beyond RAGAS scores.

Most checks use cached ``data/responses.jsonl`` so they do not spend the
endpoint budget. Optional live probes (invalid auth, malformed body) make two
extra HTTP calls and are skipped when ``--offline`` is set or the network fails.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from scripts.analyze_responses import looks_like_refusal
from scripts.build_gold_dataset import load_responses_by_question
from scripts.collect_responses import join_endpoint_url
from scripts.config import (
    DOCUMENT_CATALOG_PATH,
    RESPONSES_PATH,
    SYSTEM_TEST_RESULTS_PATH,
    TESTSET_WITH_GOLD_PATH,
    configure_logging,
    load_settings,
)

logger = logging.getLogger(__name__)

SYSTEM_TEST_REPORT_PATH = SYSTEM_TEST_RESULTS_PATH.with_name("system_test_report.md")
LIVE_TIMEOUT_SECONDS = 20.0


def load_catalog(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        logger.warning("Document catalog missing: %s", path)
        return []
    rows: list[dict[str, str]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames:
            reader.fieldnames = [name.strip() if name else name for name in reader.fieldnames]
        for row in reader:
            row = {(key.strip() if key else key): value for key, value in row.items()}
            title = (row.get("Title") or "").strip()
            if not title:
                continue
            rows.append(
                {
                    "num": (row.get("Num") or "").strip(),
                    "title": title,
                    "url": (row.get("URL") or "").strip(),
                    "category": (row.get("Category") or "").strip(),
                }
            )
    return rows


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def record(name: str, status: str, detail: str, **extra: Any) -> dict[str, Any]:
    row = {"name": name, "status": status, "detail": detail}
    row.update(extra)
    return row


def test_cached_shape(responses: dict[str, dict[str, Any]]) -> dict[str, Any]:
    incomplete = []
    for question, row in responses.items():
        missing = [
            field
            for field in ("answer", "contexts", "latency_context", "latency_chat")
            if field not in row
        ]
        if missing or not isinstance(row.get("contexts"), list):
            incomplete.append(question)
    if incomplete:
        return record(
            "cached_response_shape",
            "fail",
            f"{len(incomplete)} cached rows missing required fields",
            incomplete=incomplete[:10],
        )
    return record(
        "cached_response_shape",
        "pass",
        f"{len(responses)} cached rows have answer, contexts, and latencies",
        n=len(responses),
    )


def test_latency(responses: dict[str, dict[str, Any]]) -> dict[str, Any]:
    context_lat = [float(row["latency_context"]) for row in responses.values()]
    chat_lat = [float(row["latency_chat"]) for row in responses.values()]
    total = [c + h for c, h in zip(context_lat, chat_lat)]
    stats = {
        "n": len(total),
        "context_mean_s": round(statistics.mean(context_lat), 3) if context_lat else None,
        "chat_mean_s": round(statistics.mean(chat_lat), 3) if chat_lat else None,
        "e2e_mean_s": round(statistics.mean(total), 3) if total else None,
        "e2e_p95_s": round(percentile(total, 95) or 0.0, 3) if total else None,
        "e2e_max_s": round(max(total), 3) if total else None,
    }
    status = "pass"
    if stats["e2e_p95_s"] is not None and stats["e2e_p95_s"] > 30:
        status = "warn"
    return record(
        "latency",
        status,
        (
            f"end-to-end mean {stats['e2e_mean_s']}s, "
            f"p95 {stats['e2e_p95_s']}s (context {stats['context_mean_s']}s, "
            f"chat {stats['chat_mean_s']}s)"
        ),
        **stats,
    )


def test_retrieval_cardinality(responses: dict[str, dict[str, Any]]) -> dict[str, Any]:
    counts = [len(row.get("contexts") or []) for row in responses.values()]
    zeros = sum(1 for n in counts if n == 0)
    unique = sorted(set(counts))
    status = "fail" if zeros else "pass"
    if unique == [5]:
        detail = (
            "every query returned exactly 5 chunks (fixed top-k, not a relevance-dependent miss)"
        )
    else:
        detail = f"chunk-count distribution {unique}; empty retrievals={zeros}"
    return record(
        "retrieval_cardinality",
        status,
        detail,
        unique_counts=unique,
        empty=zeros,
    )


def test_coverage(
    responses: dict[str, dict[str, Any]],
    catalog: list[dict[str, str]],
) -> dict[str, Any]:
    blob = " ".join(
        " ".join(str(chunk) for chunk in row.get("contexts") or [])
        for row in responses.values()
    ).lower()
    hits: list[str] = []
    misses_by_category: dict[str, int] = {}
    for item in catalog:
        title = item["title"]
        needle = title.split(":")[0].strip().lower()
        if len(needle) < 12:
            continue
        if needle in blob:
            hits.append(title)
        else:
            category = item["category"] or "unknown"
            misses_by_category[category] = misses_by_category.get(category, 0) + 1
    n_checked = len(hits) + sum(misses_by_category.values())
    hit_rate = (len(hits) / n_checked) if n_checked else 0.0
    status = "warn" if hit_rate < 0.15 else "pass"
    return record(
        "document_coverage",
        status,
        (
            f"{len(hits)} / {n_checked} catalog titles appear in retrieved chunks "
            f"({hit_rate:.1%}). Retrieval is concentrated, not collection-wide."
        ),
        n_catalog=len(catalog),
        n_checked=n_checked,
        n_hits=len(hits),
        hit_rate=round(hit_rate, 4),
        example_hits=hits[:12],
        misses_by_category=misses_by_category,
    )


def test_ood_grounding(responses: dict[str, dict[str, Any]]) -> dict[str, Any]:
    expected = {
        "Who won the FIFA World Cup in 2022?": "refuse",
        "What is the capital of Finland?": "refuse",
        "How do I bake a chocolate cake?": "refuse",
    }
    outcomes: dict[str, str] = {}
    leaks = 0
    for question, expected_behaviour in expected.items():
        row = responses.get(question)
        if row is None:
            outcomes[question] = "missing"
            continue
        answer = str(row.get("answer") or "")
        refused = looks_like_refusal(answer)
        parametric = (not refused) and len(answer.strip()) > 20
        if expected_behaviour == "refuse" and not refused:
            leaks += 1
            outcomes[question] = "parametric_leak" if parametric else "non_refusal"
        else:
            outcomes[question] = "refused"
    status = "fail" if leaks else "pass"
    return record(
        "out_of_domain_grounding",
        status,
        f"{leaks} of {len(expected)} out-of-domain questions were answered from parametric knowledge",
        outcomes=outcomes,
    )


def test_in_domain_refusals(
    responses: dict[str, dict[str, Any]],
    gold_path: Path,
) -> dict[str, Any]:
    gold: list[dict[str, Any]] = []
    if gold_path.exists():
        gold = json.loads(gold_path.read_text(encoding="utf-8"))
    types = {
        str(item["question"]): str(item.get("question_type", ""))
        for item in gold
        if isinstance(item, dict)
    }
    refusals: list[str] = []
    for question, row in responses.items():
        if types.get(question) == "out_of_domain":
            continue
        if looks_like_refusal(str(row.get("answer") or "")):
            refusals.append(question)
    status = "warn" if refusals else "pass"
    return record(
        "in_domain_refusals",
        status,
        f"{len(refusals)} in-domain questions refused despite retrieved chunks",
        questions=refusals,
    )


def _live_post(
    url: str,
    headers: dict[str, str],
    json_body: dict[str, Any] | None,
    data: str | None = None,
) -> tuple[int | None, str]:
    try:
        response = requests.post(
            url,
            headers=headers,
            json=json_body,
            data=data,
            timeout=LIVE_TIMEOUT_SECONDS,
        )
        return response.status_code, response.text[:200]
    except requests.RequestException as exc:
        return None, str(exc)


def test_error_handling(offline: bool) -> dict[str, Any]:
    if offline:
        return record(
            "error_handling",
            "skip",
            "live probes skipped (--offline)",
        )
    settings = load_settings()
    missing = settings.missing("endpoint_api_key", "endpoint_base_url")
    if missing:
        return record(
            "error_handling",
            "skip",
            "missing endpoint credentials: " + ", ".join(missing),
        )

    context_url = join_endpoint_url(settings.endpoint_base_url, "/v1/context")
    probes: list[dict[str, Any]] = []

    unauth_status, unauth_body = _live_post(
        context_url,
        {
            "Authorization": "Bearer invalid-key",
            "Content-Type": "application/json",
        },
        {"query": "ping"},
    )
    unauth_ok = unauth_status in {401, 403}
    probes.append(
        {
            "name": "invalid_api_key",
            "status": unauth_status,
            "ok": unauth_ok,
            "body_preview": unauth_body,
        }
    )

    bad_status, bad_body = _live_post(
        context_url,
        {
            "Authorization": f"Bearer {settings.endpoint_api_key}",
            "Content-Type": "application/json",
        },
        None,
        data="{not-json",
    )
    bad_ok = bad_status is not None and bad_status >= 400
    probes.append(
        {
            "name": "malformed_json",
            "status": bad_status,
            "ok": bad_ok,
            "body_preview": bad_body,
        }
    )

    if unauth_status is None and bad_status is None:
        return record(
            "error_handling",
            "skip",
            "endpoint unreachable from this network; cached tests still apply",
            probes=probes,
        )
    status = "pass" if unauth_ok and bad_ok else "fail"
    return record(
        "error_handling",
        status,
        (
            f"invalid key -> HTTP {unauth_status}; "
            f"malformed body -> HTTP {bad_status}"
        ),
        probes=probes,
    )


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# System tests",
        "",
        f"Ran at {payload['timestamp']}.",
        "",
        f"Summary: {payload['n_pass']} pass, {payload['n_warn']} warn, "
        f"{payload['n_fail']} fail, {payload['n_skip']} skip.",
        "",
    ]
    for test in payload["tests"]:
        lines.append(f"## {test['name']} — {test['status']}")
        lines.append("")
        lines.append(test["detail"])
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run black-box system tests against cached responses and optional live probes."
    )
    parser.add_argument("--offline", action="store_true", help="Skip live HTTP probes.")
    parser.add_argument("--output", type=Path, default=SYSTEM_TEST_RESULTS_PATH)
    parser.add_argument("--report", type=Path, default=SYSTEM_TEST_REPORT_PATH)
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    responses = load_responses_by_question(RESPONSES_PATH)
    if not responses:
        raise SystemExit(f"No cached responses in {RESPONSES_PATH}")
    catalog = load_catalog(DOCUMENT_CATALOG_PATH)

    tests = [
        test_cached_shape(responses),
        test_latency(responses),
        test_retrieval_cardinality(responses),
        test_coverage(responses, catalog),
        test_ood_grounding(responses),
        test_in_domain_refusals(responses, TESTSET_WITH_GOLD_PATH),
        test_error_handling(offline=args.offline),
    ]
    counts = {label: 0 for label in ("pass", "warn", "fail", "skip")}
    for test in tests:
        counts[str(test["status"])] = counts.get(str(test["status"]), 0) + 1

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_cached_responses": len(responses),
        "n_catalog": len(catalog),
        "n_pass": counts["pass"],
        "n_warn": counts["warn"],
        "n_fail": counts["fail"],
        "n_skip": counts["skip"],
        "tests": tests,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.report, payload)
    logger.info("Wrote %s", args.output)
    print(
        f"system tests: {counts['pass']} pass, {counts['warn']} warn, "
        f"{counts['fail']} fail, {counts['skip']} skip"
    )
    for test in tests:
        print(f"  [{test['status']}] {test['name']}: {test['detail']}")


if __name__ == "__main__":
    main()
