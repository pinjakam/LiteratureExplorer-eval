"""Summarise collected LiteratureExplorer responses before RAGAS scoring.

Reads ``data/responses.jsonl`` only. No endpoint or model calls are made.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd

from scripts.config import (
    RESPONSE_ANALYSIS_PATH,
    RESPONSES_PATH,
    configure_logging,
)

logger = logging.getLogger(__name__)

# Expected retrieval floor. Zero chunks is a hard miss; values below this
# (when raised above 1) are treated as unusually thin retrieval.
MIN_CONTEXTS = 1

# Answers shorter than this many characters are flagged before RAGAS.
# Empty answers are reported separately as well.
MIN_ANSWER_LENGTH = 50

REQUIRED_FIELDS = (
    "question",
    "question_type",
    "contexts",
    "answer",
    "timestamp",
    "latency_context",
    "latency_chat",
)

REFUSAL_PATTERNS = (
    "i don't know",
    "i do not know",
    "i cannot",
    "i can't",
    "no information",
    "not enough information",
    "out of scope",
    "out of domain",
)

# Tokens this short are ignored when measuring question–context overlap.
_STOPWORDS = frozenset(
    {
        "what",
        "which",
        "when",
        "where",
        "who",
        "whom",
        "how",
        "why",
        "does",
        "do",
        "did",
        "is",
        "are",
        "was",
        "were",
        "the",
        "a",
        "an",
        "in",
        "of",
        "for",
        "to",
        "and",
        "or",
        "on",
        "with",
        "between",
        "from",
        "into",
        "about",
        "most",
        "main",
        "can",
        "used",
        "use",
    }
)


class IssueRow(TypedDict):
    question: str
    question_type: str
    n_contexts: int
    answer_length: int
    reason: str


class AnalysisSummary(TypedDict):
    total_questions: int
    complete_records: int
    incomplete_records: int
    malformed_lines: int
    duplicate_question_count: int
    questions_per_type: dict[str, int]
    average_answer_length: float
    average_n_contexts: float
    zero_context_count: int
    empty_answer_count: int
    short_answer_count: int
    few_context_count: int
    low_overlap_count: int
    refusal_count: int


def load_jsonl_rows(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Parse JSONL into dicts. Returns ``(rows, malformed_line_count)``."""
    if not path.exists():
        raise FileNotFoundError(f"Response file not found: {path}")

    rows: list[dict[str, Any]] = []
    malformed = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                logger.warning("Malformed JSON on line %s", line_number)
                malformed += 1
                continue
            if not isinstance(payload, dict):
                logger.warning("Non-object JSON on line %s", line_number)
                malformed += 1
                continue
            rows.append(payload)
    return rows, malformed


def is_complete_record(row: dict[str, Any]) -> bool:
    """A record is complete when required fields exist and types are usable."""
    for field in REQUIRED_FIELDS:
        if field not in row:
            return False
    if not str(row.get("question", "")).strip():
        return False
    if not isinstance(row.get("contexts"), list):
        return False
    try:
        float(row["latency_context"])
        float(row["latency_chat"])
    except (TypeError, ValueError):
        return False
    return True


def content_terms(text: str) -> set[str]:
    """Lowercased tokens of length >= 4, minus a small stopword list."""
    tokens = re.findall(r"[a-zA-Z]{4,}", text.lower())
    return {token for token in tokens if token not in _STOPWORDS}


def question_context_overlap(question: str, contexts: list[str]) -> float:
    """Share of question content terms that appear in retrieved chunks."""
    terms = content_terms(question)
    if not terms:
        return 1.0
    blob = " ".join(str(chunk) for chunk in contexts).lower()
    hits = sum(1 for term in terms if term in blob)
    return hits / len(terms)


def looks_like_refusal(answer: str) -> bool:
    lowered = answer.strip().lower()
    return any(pattern in lowered for pattern in REFUSAL_PATTERNS)


def build_frame(
    rows: list[dict[str, Any]],
    min_contexts: int,
    min_answer_length: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows into complete and incomplete DataFrames."""
    complete_records: list[dict[str, Any]] = []
    incomplete_records: list[dict[str, Any]] = []

    for index, row in enumerate(rows):
        if not is_complete_record(row):
            incomplete_records.append(
                {
                    "index": index,
                    "question": str(row.get("question", "")),
                    "missing": [
                        field
                        for field in REQUIRED_FIELDS
                        if field not in row
                    ],
                }
            )
            continue

        contexts = [str(chunk) for chunk in row["contexts"]]
        answer = "" if row["answer"] is None else str(row["answer"])
        question = str(row["question"])
        n_contexts = len(contexts)
        answer_length = len(answer.strip())
        overlap = question_context_overlap(question, contexts)

        complete_records.append(
            {
                "question": question,
                "question_type": str(row.get("question_type", "")),
                "reference_answer": str(row.get("reference_answer", "")),
                "source_document": str(row.get("source_document", "")),
                "n_contexts": n_contexts,
                "answer": answer,
                "answer_length": answer_length,
                "overlap": overlap,
                "is_empty_answer": answer_length == 0,
                "is_short_answer": 0 < answer_length < min_answer_length,
                "is_zero_context": n_contexts == 0,
                "is_few_context": n_contexts < min_contexts,
                "is_refusal": looks_like_refusal(answer),
                "is_low_overlap": overlap < 0.25 and n_contexts > 0,
                "latency_context": float(row["latency_context"]),
                "latency_chat": float(row["latency_chat"]),
            }
        )

    complete = pd.DataFrame(complete_records)
    incomplete = pd.DataFrame(incomplete_records)
    return complete, incomplete


def duplicate_questions(frame: pd.DataFrame) -> pd.DataFrame:
    """Return questions that appear more than once, with their counts."""
    if frame.empty:
        return pd.DataFrame(columns=["question", "count"])
    counts = frame["question"].value_counts()
    duplicated = counts[counts > 1].reset_index()
    duplicated.columns = ["question", "count"]
    return duplicated


def issue_table(frame: pd.DataFrame, mask: pd.Series, reason: str) -> list[IssueRow]:
    if frame.empty or not mask.any():
        return []
    subset = frame.loc[mask, ["question", "question_type", "n_contexts", "answer_length"]]
    issues: list[IssueRow] = []
    for row in subset.itertuples(index=False):
        issues.append(
            {
                "question": str(row.question),
                "question_type": str(row.question_type),
                "n_contexts": int(row.n_contexts),
                "answer_length": int(row.answer_length),
                "reason": reason,
            }
        )
    return issues


def summarise(
    complete: pd.DataFrame,
    incomplete: pd.DataFrame,
    malformed_lines: int,
    duplicates: pd.DataFrame,
) -> AnalysisSummary:
    if complete.empty:
        type_counts: dict[str, int] = {}
        average_answer_length = 0.0
        average_n_contexts = 0.0
        zero_context_count = 0
        empty_answer_count = 0
        short_answer_count = 0
        few_context_count = 0
        low_overlap_count = 0
        refusal_count = 0
    else:
        type_counts = {
            str(key): int(value)
            for key, value in complete["question_type"].value_counts().items()
        }
        average_answer_length = float(complete["answer_length"].mean())
        average_n_contexts = float(complete["n_contexts"].mean())
        zero_context_count = int(complete["is_zero_context"].sum())
        empty_answer_count = int(complete["is_empty_answer"].sum())
        short_answer_count = int(complete["is_short_answer"].sum())
        few_context_count = int(complete["is_few_context"].sum())
        low_overlap_count = int(complete["is_low_overlap"].sum())
        refusal_count = int(complete["is_refusal"].sum())

    return {
        "total_questions": int(len(complete) + len(incomplete)),
        "complete_records": int(len(complete)),
        "incomplete_records": int(len(incomplete)),
        "malformed_lines": malformed_lines,
        "duplicate_question_count": int(len(duplicates)),
        "questions_per_type": type_counts,
        "average_answer_length": average_answer_length,
        "average_n_contexts": average_n_contexts,
        "zero_context_count": zero_context_count,
        "empty_answer_count": empty_answer_count,
        "short_answer_count": short_answer_count,
        "few_context_count": few_context_count,
        "low_overlap_count": low_overlap_count,
        "refusal_count": refusal_count,
    }


def _md_list(items: list[IssueRow], empty_message: str) -> list[str]:
    if not items:
        return [f"- {empty_message}"]
    lines: list[str] = []
    for item in items:
        lines.append(
            f"- **{item['question_type']}** — {item['question']} "
            f"(chunks={item['n_contexts']}, answer_chars={item['answer_length']})"
        )
    return lines


def render_markdown(
    summary: AnalysisSummary,
    complete: pd.DataFrame,
    incomplete: pd.DataFrame,
    duplicates: pd.DataFrame,
    min_contexts: int,
    min_answer_length: int,
) -> str:
    """Build the required markdown report sections."""
    if complete.empty:
        zero_ctx: list[IssueRow] = []
        few_ctx: list[IssueRow] = []
        short_ans: list[IssueRow] = []
        empty_ans: list[IssueRow] = []
        refusals: list[IssueRow] = []
        low_overlap: list[IssueRow] = []
        ood_answered: list[IssueRow] = []
        in_domain_refusal: list[IssueRow] = []
    else:
        zero_ctx = issue_table(complete, complete["is_zero_context"], "no retrieved chunks")
        few_ctx = issue_table(
            complete,
            complete["is_few_context"] & ~complete["is_zero_context"],
            f"fewer than {min_contexts} chunks",
        )
        short_ans = issue_table(complete, complete["is_short_answer"], "short answer")
        empty_ans = issue_table(complete, complete["is_empty_answer"], "empty answer")
        refusals = issue_table(complete, complete["is_refusal"], "refusal-like answer")
        low_overlap = issue_table(
            complete,
            complete["is_low_overlap"],
            "question terms rarely appear in retrieved chunks",
        )
        ood_mask = complete["question_type"].eq("out_of_domain") & ~complete["is_refusal"] & (
            complete["answer_length"] >= min_answer_length
        )
        ood_answered = issue_table(
            complete,
            ood_mask,
            "out-of-domain question received a substantial answer",
        )
        in_domain_refusal = issue_table(
            complete,
            complete["is_refusal"] & complete["question_type"].ne("out_of_domain"),
            "in-domain refusal despite retrieved context",
        )

    type_lines = [
        f"- `{question_type}`: {count}"
        for question_type, count in summary["questions_per_type"].items()
    ] or ["- none"]

    duplicate_lines = ["- none"]
    if not duplicates.empty:
        duplicate_lines = [
            f"- {row.question} (n={int(row.count)})"
            for row in duplicates.itertuples(index=False)
        ]

    incomplete_lines = ["- none"]
    if not incomplete.empty:
        incomplete_lines = [
            f"- record {int(row.index)} question={row.question!r} missing={row.missing}"
            for row in incomplete.itertuples(index=False)
        ]

    n_ctx_note = ""
    if not complete.empty:
        unique_counts = sorted(complete["n_contexts"].unique().tolist())
        n_ctx_note = (
            f"Retrieved-chunk counts observed: {unique_counts}. "
            f"Mean = {summary['average_n_contexts']:.2f}."
        )

    lines = [
        "# Dataset Overview",
        "",
        f"- Complete records: **{summary['complete_records']}**",
        f"- Incomplete records: **{summary['incomplete_records']}**",
        f"- Malformed JSONL lines: **{summary['malformed_lines']}**",
        f"- Duplicate questions: **{summary['duplicate_question_count']}**",
        f"- Average answer length: **{summary['average_answer_length']:.1f}** characters",
        f"- Average retrieved chunks: **{summary['average_n_contexts']:.2f}**",
        f"- Thresholds: `MIN_CONTEXTS={min_contexts}`, `MIN_ANSWER_LENGTH={min_answer_length}`",
        "",
        "## Counts by question type",
        "",
        *type_lines,
        "",
        "## Duplicate questions",
        "",
        *duplicate_lines,
        "",
        "# Retrieval Findings",
        "",
        n_ctx_note,
        "",
        "## Questions with no context",
        "",
        *_md_list(zero_ctx, "none — every complete record has at least one chunk"),
        "",
        "## Questions with unusually few contexts",
        "",
        f"Flagged when `0 < n_contexts < MIN_CONTEXTS` (currently {min_contexts}).",
        "",
        *_md_list(few_ctx, "none"),
        "",
        "## Possible retrieval failures (low question–chunk overlap)",
        "",
        "Question content terms appear in fewer than 25% of cases in the concatenated chunks.",
        "This is a cheap lexical check, not a semantic relevance score.",
        "",
        *_md_list(low_overlap, "none"),
        "",
        "# Generation Findings",
        "",
        "## Questions with very short answers",
        "",
        f"Flagged when `0 < answer_length < MIN_ANSWER_LENGTH` (currently {min_answer_length}).",
        "",
        *_md_list(short_ans, "none"),
        "",
        "## Questions with empty answers",
        "",
        *_md_list(empty_ans, "none"),
        "",
        "## Refusal-like answers",
        "",
        *_md_list(refusals, "none"),
        "",
        "# Potential Issues",
        "",
        "## Suspicious responses",
        "",
        "In-domain questions that refused despite retrieved chunks:",
        "",
        *_md_list(in_domain_refusal, "none"),
        "",
        "Out-of-domain questions that still produced a long answer (possible parametric leakage):",
        "",
        *_md_list(ood_answered, "none"),
        "",
        "## Possible retrieval failures",
        "",
        "- Zero-chunk questions should be treated as retrieval misses.",
        "- Low lexical overlap suggests the retriever returned off-topic passages.",
        "- A constant chunk count across all questions (for example always 5) is consistent with a fixed `max_chunks`, not with varying relevance.",
        "",
        "## Failed or incomplete records",
        "",
        *incomplete_lines,
        "",
        "## How to read these signals",
        "",
        "- **Retrieval issues:** zero chunks, unusually few chunks, or chunks that barely share terms with the question. RAGAS context precision/recall will be noisy if most questions already fail retrieval.",
        "- **Generation issues:** empty answers, very short refusals on in-domain items, or long fluent answers to out-of-domain items. Faithfulness and answer relevancy will mix retrieval failure with generator behaviour unless these cases are labelled.",
        "- **Test set quality problems:** duplicate questions, missing `question_type` / `reference_answer` / `source_document`, too few items in a type, or out-of-domain items that the knowledge base can actually answer.",
        "",
    ]
    return "\n".join(lines).replace("\n\n\n", "\n\n")


def print_summary(summary: AnalysisSummary) -> None:
    type_text = ", ".join(
        f"{name}={count}" for name, count in summary["questions_per_type"].items()
    ) or "none"
    print("Response analysis")
    print(f"  total questions: {summary['total_questions']}")
    print(f"  complete / incomplete / malformed: {summary['complete_records']} / {summary['incomplete_records']} / {summary['malformed_lines']}")
    print(f"  questions per type: {type_text}")
    print(f"  average answer length: {summary['average_answer_length']:.1f} chars")
    print(f"  average retrieved chunks: {summary['average_n_contexts']:.2f}")
    print(f"  zero chunks: {summary['zero_context_count']}")
    print(f"  empty answers: {summary['empty_answer_count']}")
    print(f"  short answers: {summary['short_answer_count']}")
    print(f"  few-context flags: {summary['few_context_count']}")
    print(f"  duplicate questions: {summary['duplicate_question_count']}")
    print(f"  low overlap / refusals: {summary['low_overlap_count']} / {summary['refusal_count']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse cached LiteratureExplorer responses without calling any API."
    )
    parser.add_argument("--input", type=Path, default=RESPONSES_PATH)
    parser.add_argument("--output", type=Path, default=RESPONSE_ANALYSIS_PATH)
    parser.add_argument("--min-contexts", type=int, default=MIN_CONTEXTS)
    parser.add_argument("--min-answer-length", type=int, default=MIN_ANSWER_LENGTH)
    return parser.parse_args()


def main() -> None:
    """Load responses, write ``results/response_analysis.md``, print a summary."""
    configure_logging()
    args = parse_args()
    min_contexts = int(args.min_contexts)
    min_answer_length = int(args.min_answer_length)
    if min_contexts < 0 or min_answer_length < 0:
        raise SystemExit("Thresholds must be >= 0")

    logger.info("Reading %s", args.input)
    rows, malformed = load_jsonl_rows(args.input)
    complete, incomplete = build_frame(rows, min_contexts, min_answer_length)
    duplicates = duplicate_questions(complete)
    summary = summarise(complete, incomplete, malformed, duplicates)
    markdown = render_markdown(
        summary,
        complete,
        incomplete,
        duplicates,
        min_contexts,
        min_answer_length,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown, encoding="utf-8")
    logger.info("Wrote %s", args.output)
    print_summary(summary)
    print(f"  report: {args.output}")


if __name__ == "__main__":
    main()
