"""Draft RAGAS gold labels from cached retrieval, using the Lehmus judge model.

Reads ``data/testset.json`` and ``data/responses.jsonl``. Does not call the
LiteratureExplorer endpoint. Out-of-domain items get a fixed refusal gold label.
In-domain items get a concise reference answer grounded only in stored chunks.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, TypedDict

import requests

from scripts.analyze_responses import question_context_overlap
from scripts.collect_responses import join_endpoint_url, parse_retry_after
from scripts.config import (
    GOLD_GENERATION_REPORT_PATH,
    RESPONSES_PATH,
    TESTSET_PATH,
    TESTSET_WITH_GOLD_PATH,
    Settings,
    configure_logging,
    load_settings,
)

logger = logging.getLogger(__name__)

OUT_OF_DOMAIN = "out_of_domain"
OOD_REFERENCE = "This question is outside the knowledge base scope."
OOD_SOURCE = "N/A"

MAX_ATTEMPTS = 5
BACKOFF_BASE_SECONDS = 1.0
BACKOFF_CAP_SECONDS = 16.0
REQUEST_TIMEOUT_SECONDS = 90.0
RETRYABLE_STATUS_CODES = frozenset({429, 502})
MAX_CHUNK_CHARS = 1200
MAX_CHUNKS_IN_PROMPT = 5
LOW_OVERLAP_THRESHOLD = 0.25
UNKNOWN_SOURCES = frozenset({"", "unknown", "n/a", "none", "not found", "unspecified"})

SYSTEM_PROMPT = """You help build a RAG evaluation gold set.
Use ONLY the retrieved passages. Do not use outside knowledge.
If the passages do not support a faithful answer, say so.
Reply with JSON only, no markdown."""


class TestItem(TypedDict):
    question: str
    question_type: str
    reference_answer: str
    source_document: str


class GoldItem(TypedDict):
    question: str
    question_type: str
    reference_answer: str
    source_document: str
    generated_gold: bool


class JudgeDraft(TypedDict):
    reference_answer: str
    source_document: str
    source_confidence: str
    context_related: bool
    supported: bool


class GoldClient:
    """OpenAI-compatible chat client for the Lehmus model gateway."""

    def __init__(self, settings: Settings, model: str) -> None:
        self._base_url = settings.lehmus_base_url
        self.model = model
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {settings.lehmus_api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
        )

    def close(self) -> None:
        self._session.close()

    def complete_json(self, user_prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        body = self._post_json("/chat/completions", payload)
        content = _message_content(body)
        return _parse_json_object(content)

    def list_model_ids(self) -> list[str]:
        body = self._get_json("/models")
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list):
            return []
        ids: list[str] = []
        for item in data:
            if isinstance(item, dict) and item.get("id"):
                ids.append(str(item["id"]))
        return ids

    def _post_json(self, path: str, body: dict[str, Any]) -> Any:
        return self._request_json("POST", path, json_body=body)

    def _get_json(self, path: str) -> Any:
        return self._request_json("GET", path)

    def _request_json(
        self,
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        url = join_endpoint_url(self._base_url, path)
        last_error: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self._session.request(
                    method,
                    url,
                    json=json_body,
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
            except requests.RequestException as exc:
                last_error = exc
                delay = min(BACKOFF_CAP_SECONDS, BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
                logger.warning(
                    "lehmus_transport_retry attempt=%s delay=%.1f error=%s",
                    attempt,
                    delay,
                    exc,
                )
                if attempt == MAX_ATTEMPTS:
                    raise RuntimeError(f"Lehmus {path} failed: {exc}") from exc
                time.sleep(delay)
                continue

            if response.status_code in RETRYABLE_STATUS_CODES:
                delay = parse_retry_after(
                    response,
                    min(BACKOFF_CAP_SECONDS, BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))),
                )
                logger.warning(
                    "lehmus_status_retry path=%s status=%s attempt=%s delay=%.1f",
                    path,
                    response.status_code,
                    attempt,
                    delay,
                )
                if attempt == MAX_ATTEMPTS:
                    raise RuntimeError(
                        f"Lehmus {path} returned HTTP {response.status_code} after {MAX_ATTEMPTS} attempts"
                    )
                time.sleep(delay)
                continue

            if not response.ok:
                raise RuntimeError(
                    f"Lehmus {path} returned HTTP {response.status_code}: {response.text[:500]}"
                )
            try:
                return response.json()
            except ValueError as exc:
                raise RuntimeError(f"Lehmus {path} returned non-JSON") from exc
        raise RuntimeError(f"Lehmus {path} failed: {last_error}")


def _message_content(payload: Any) -> str:
    if not isinstance(payload, dict):
        return str(payload)
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if isinstance(message, dict) and message.get("content") is not None:
            return str(message["content"])
    raise RuntimeError("Lehmus chat response did not include message content")


def _parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", stripped, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else stripped
    try:
        payload = json.loads(candidate)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start >= 0 and end > start:
        payload = json.loads(candidate[start : end + 1])
        if isinstance(payload, dict):
            return payload
    raise ValueError(f"Model did not return JSON: {text[:300]}")


def load_testset(path: Path) -> list[TestItem]:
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


def load_responses_by_question(path: Path) -> dict[str, dict[str, Any]]:
    """Index the first complete JSONL record per question."""
    index: dict[str, dict[str, Any]] = {}
    if not path.exists():
        raise FileNotFoundError(f"Response file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                logger.warning("Skipping malformed response line %s", line_number)
                continue
            if not isinstance(row, dict):
                continue
            question = str(row.get("question", "")).strip()
            contexts = row.get("contexts")
            if not question or not isinstance(contexts, list):
                continue
            index.setdefault(question, row)
    return index


def load_existing_gold(path: Path) -> dict[str, GoldItem]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        logger.warning("Could not parse existing gold file %s; starting fresh", path)
        return {}
    if not isinstance(raw, list):
        return {}
    existing: dict[str, GoldItem] = {}
    for row in raw:
        if not isinstance(row, dict) or not row.get("question"):
            continue
        existing[str(row["question"])] = {
            "question": str(row["question"]),
            "question_type": str(row.get("question_type", "")),
            "reference_answer": str(row.get("reference_answer", "")),
            "source_document": str(row.get("source_document", "")),
            "generated_gold": bool(row.get("generated_gold", False)),
        }
    return existing


def contexts_from_response(row: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for item in row.get("contexts") or []:
        if isinstance(item, str):
            values.append(item)
        elif isinstance(item, dict):
            for key in ("text", "content", "chunk", "page_content"):
                if isinstance(item.get(key), str):
                    values.append(item[key])
                    break
            else:
                values.append(json.dumps(item, ensure_ascii=False))
        elif item is not None:
            values.append(str(item))
    return values


def infer_source_hint(contexts: list[str]) -> str:
    """Best-effort title or filename from chunk text when no metadata exists."""
    blob = "\n".join(contexts)
    pdf = re.search(r"[\w.\- ]+\.pdf", blob, flags=re.IGNORECASE)
    if pdf:
        return pdf.group(0).strip()
    titled = re.search(
        r"(?:Title|Paper|Source|Document)\s*[:\-]\s*(.+)",
        blob,
        flags=re.IGNORECASE,
    )
    if titled:
        return titled.group(1).strip().split("\n")[0][:200]
    return ""


def build_user_prompt(question: str, question_type: str, contexts: list[str]) -> str:
    numbered: list[str] = []
    for index, chunk in enumerate(contexts[:MAX_CHUNKS_IN_PROMPT], start=1):
        clipped = chunk.strip()
        if len(clipped) > MAX_CHUNK_CHARS:
            clipped = clipped[:MAX_CHUNK_CHARS].rstrip() + "…"
        numbered.append(f"[{index}]\n{clipped}")
    passages = "\n\n".join(numbered) if numbered else "(no retrieved passages)"
    return (
        f"Question type: {question_type}\n"
        f"Question: {question}\n\n"
        f"Retrieved passages:\n{passages}\n\n"
        "Return a JSON object with these keys:\n"
        '- "reference_answer": concise 2-4 sentence gold answer, or one sentence explaining that the passages are insufficient\n'
        '- "source_document": short paper title, filename, or venue found in the passages; use "unknown" if none\n'
        '- "source_confidence": "high", "low", or "none"\n'
        '- "context_related": true if the passages are about the question, else false\n'
        '- "supported": true if the answer is grounded in the passages, else false\n'
    )


def draft_from_payload(payload: dict[str, Any], fallback_source: str) -> JudgeDraft:
    source = str(payload.get("source_document") or fallback_source or "unknown").strip()
    confidence = str(payload.get("source_confidence") or "none").strip().lower()
    if confidence not in {"high", "low", "none"}:
        confidence = "none"
    related = payload.get("context_related")
    if isinstance(related, str):
        related_flag = related.strip().lower() in {"true", "yes", "1"}
    else:
        related_flag = bool(related)
    supported = payload.get("supported")
    if isinstance(supported, str):
        supported_flag = supported.strip().lower() in {"true", "yes", "1"}
    else:
        supported_flag = bool(supported)
    answer = str(payload.get("reference_answer") or "").strip()
    if not answer:
        answer = "The retrieved passages do not contain a reliable answer to this question."
        supported_flag = False
    return {
        "reference_answer": answer,
        "source_document": source,
        "source_confidence": confidence,
        "context_related": related_flag,
        "supported": supported_flag,
    }


def source_is_unknown(value: str) -> bool:
    return value.strip().lower() in UNKNOWN_SOURCES


def make_ood_item(item: TestItem) -> GoldItem:
    return {
        "question": item["question"],
        "question_type": item["question_type"],
        "reference_answer": OOD_REFERENCE,
        "source_document": OOD_SOURCE,
        "generated_gold": False,
    }


def resolve_model(client: GoldClient, configured: str, override: str) -> str:
    if override.strip():
        return override.strip()
    if configured.strip():
        return configured.strip()
    raise SystemExit(
        "LEHMUS_MODEL is not set.\n"
        "Copy the chat model's Public Model ID from the Lehmus portal "
        "(Models tab), then either:\n"
        "  - add LEHMUS_MODEL=<id> to .env, or\n"
        "  - pass --model <id>\n"
        "Do not use the embedding id sxnzyzvwqxurdogkfxoe as the chat model."
    )


def render_report(
    gold_items: list[GoldItem],
    generated: list[str],
    missing_source: list[str],
    unrelated: list[str],
    skipped: list[str],
    reused: list[str],
    model: str,
) -> str:
    def bullets(values: list[str], empty: str) -> list[str]:
        if not values:
            return [f"- {empty}"]
        return [f"- {item}" for item in values]

    in_domain = [row for row in gold_items if row["question_type"] != OUT_OF_DOMAIN]
    ood = [row for row in gold_items if row["question_type"] == OUT_OF_DOMAIN]
    lines = [
        "# Gold generation report",
        "",
        f"- Model: `{model}`",
        f"- Total items: **{len(gold_items)}**",
        f"- In-domain: **{len(in_domain)}**",
        f"- Out-of-domain (fixed gold): **{len(ood)}**",
        f"- Newly generated drafts: **{len(generated)}**",
        f"- Reused existing gold rows: **{len(reused)}**",
        f"- Skipped (no cached response): **{len(skipped)}**",
        "",
        "## Questions that received generated gold answers",
        "",
        *bullets(generated, "none in this run"),
        "",
        "## Questions that could not confidently identify a source document",
        "",
        "Retrieved chunks are stored as plain strings, with no file-id metadata from the RAG endpoint.",
        "A source is treated as unidentified when the judge returns `unknown` / empty or `source_confidence` is `none`.",
        "",
        *bullets(missing_source, "none"),
        "",
        "## Questions whose retrieved context appears unrelated",
        "",
        "Flagged when the judge sets `context_related=false` or when fewer than 25% of question content terms appear in the chunks.",
        "",
        *bullets(unrelated, "none"),
        "",
        "## Out-of-domain items",
        "",
        "These were not sent to Lehmus. Gold is the fixed refusal string.",
        "",
        *bullets([row["question"] for row in ood], "none"),
        "",
        "## Assumptions and limitations",
        "",
        "- Draft gold is **silver labels**: the judge only sees the already retrieved chunks, not the original PDFs.",
        "- If retrieval is off-topic, the gold answer will be abstaining or wrong. Do not treat this file as human-verified ground truth until you review it.",
        "- Generating the reference from the same contexts used at evaluation time inflates RAGAS **context recall** by construction. Prefer a human-written reference, or a reference tied to a known source document, before reporting recall.",
        "- The LiteratureExplorer `/v1/context` cache did not include `files` metadata, so `source_document` is inferred from wording in the chunk (title, `.pdf` name) and is often low confidence.",
        "- Out-of-domain items always use the same refusal gold, even if the chat endpoint answered from parametric knowledge.",
        "- Re-run with `--force` after editing the test set or replacing cached responses.",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draft gold answers from cached LiteratureExplorer contexts using Lehmus."
    )
    parser.add_argument("--testset", type=Path, default=TESTSET_PATH)
    parser.add_argument("--responses", type=Path, default=RESPONSES_PATH)
    parser.add_argument("--output", type=Path, default=TESTSET_WITH_GOLD_PATH)
    parser.add_argument("--report", type=Path, default=GOLD_GENERATION_REPORT_PATH)
    parser.add_argument("--model", default="", help="Lehmus public model id (overrides LEHMUS_MODEL).")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate in-domain gold even if data/testset_with_gold.json already has a row.",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    settings = load_settings()
    missing = settings.missing("lehmus_api_key", "lehmus_base_url")
    if missing:
        raise SystemExit("Missing required environment variables: " + ", ".join(missing))

    items = load_testset(args.testset)
    responses = load_responses_by_question(args.responses)
    existing = {} if args.force else load_existing_gold(args.output)

    client = GoldClient(settings, model=args.model or settings.lehmus_model or "")
    generated: list[str] = []
    missing_source: list[str] = []
    unrelated: list[str] = []
    skipped: list[str] = []
    reused: list[str] = []
    gold_items: list[GoldItem] = []
    model_id = ""

    try:
        model_id = resolve_model(client, settings.lehmus_model, args.model)
        client.model = model_id

        for item in items:
            question = item["question"]
            if item["question_type"] == OUT_OF_DOMAIN:
                gold_items.append(make_ood_item(item))
                logger.info("ood_fixed question=%r", question)
                continue

            cached = existing.get(question)
            if cached and cached["generated_gold"] and cached["reference_answer"].strip():
                gold_items.append(cached)
                reused.append(question)
                if source_is_unknown(cached["source_document"]):
                    missing_source.append(question)
                logger.info("gold_reused question=%r", question)
                continue

            response = responses.get(question)
            if response is None:
                skipped.append(question)
                logger.warning("no_cached_response question=%r", question)
                gold_items.append(
                    {
                        "question": question,
                        "question_type": item["question_type"],
                        "reference_answer": "",
                        "source_document": "",
                        "generated_gold": False,
                    }
                )
                continue

            contexts = contexts_from_response(response)
            overlap = question_context_overlap(question, contexts)
            hint = infer_source_hint(contexts)
            logger.info(
                "gold_generate question=%r n_contexts=%s overlap=%.2f",
                question,
                len(contexts),
                overlap,
            )
            payload = client.complete_json(
                build_user_prompt(question, item["question_type"], contexts)
            )
            draft = draft_from_payload(payload, hint)
            source = draft["source_document"]
            if source_is_unknown(source) and hint:
                source = hint
            gold_items.append(
                {
                    "question": question,
                    "question_type": item["question_type"],
                    "reference_answer": draft["reference_answer"],
                    "source_document": "unknown" if source_is_unknown(source) else source,
                    "generated_gold": True,
                }
            )
            generated.append(question)
            if source_is_unknown(source) or draft["source_confidence"] == "none":
                missing_source.append(question)
            if (not draft["context_related"]) or overlap < LOW_OVERLAP_THRESHOLD:
                unrelated.append(question)
    finally:
        client.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(gold_items, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report = render_report(
        gold_items,
        generated,
        missing_source,
        unrelated,
        skipped,
        reused,
        model=model_id or args.model or settings.lehmus_model,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    logger.info("Wrote %s and %s", args.output, args.report)
    print(f"gold items: {len(gold_items)}")
    print(f"generated: {len(generated)}")
    print(f"reused: {len(reused)}")
    print(f"missing source: {len(missing_source)}")
    print(f"unrelated context: {len(unrelated)}")
    print(f"skipped: {len(skipped)}")
    print(f"output: {args.output}")
    print(f"report: {args.report}")


if __name__ == "__main__":
    main()
