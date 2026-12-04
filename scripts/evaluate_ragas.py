"""Evaluate cached LiteratureExplorer answers with RAGAS.

Joins ``data/testset_with_gold.json`` with ``data/responses.jsonl``. Uses the
Lehmus OpenAI-compatible gateway for the judge LLM and embeddings. Does not
call the LiteratureExplorer endpoint.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.build_gold_dataset import (
    GoldClient,
    load_responses_by_question,
    load_testset,
    resolve_model,
)
from scripts.config import (
    RAGAS_REPORT_PATH,
    RAGAS_RESULTS_PATH,
    RAGAS_SUMMARY_PATH,
    RESPONSES_PATH,
    TESTSET_WITH_GOLD_PATH,
    Settings,
    configure_logging,
    load_settings,
)

logger = logging.getLogger(__name__)

OUT_OF_DOMAIN = "out_of_domain"
QUESTION_TYPE_ORDER = (
    "factual",
    "conceptual",
    "comparison",
    "multi_hop",
    "out_of_domain",
)
METRIC_COLUMNS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)
DEFAULT_EMBEDDING_MODEL = "sxnzyzvwqxurdogkfxoe"
MAX_WORKERS = 4
# Lehmus embeddings accept at most 512 tokens (~4 characters/token, with margin).
MAX_EMBEDDING_CHARS = 1500

# RAGAS / pandas may emit slightly different column names across versions.
METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "faithfulness": ("faithfulness",),
    "answer_relevancy": (
        "answer_relevancy",
        "answer_relevance",
        "response_relevancy",
        "nv_response_relevancy",
    ),
    "context_precision": (
        "context_precision",
        "llm_context_precision_with_reference",
        "llm_context_precision_without_reference",
    ),
    "context_recall": (
        "context_recall",
        "llm_context_recall",
        "context_recall_with_reference",
    ),
}


def _import_ragas() -> dict[str, Any]:
    """Import RAGAS pieces with names that differ across 0.2/0.3 releases."""
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.run_config import RunConfig

    from ragas.metrics import Faithfulness

    try:
        from ragas.metrics import AnswerRelevancy as answer_relevancy_cls
    except ImportError:  # pragma: no cover - version fork
        from ragas.metrics import ResponseRelevancy as answer_relevancy_cls

    try:
        from ragas.metrics import ContextPrecision as context_precision_cls
    except ImportError:  # pragma: no cover - version fork
        from ragas.metrics import LLMContextPrecisionWithReference as context_precision_cls

    try:
        from ragas.metrics import ContextRecall as context_recall_cls
    except ImportError:  # pragma: no cover - version fork
        from ragas.metrics import LLMContextRecall as context_recall_cls

    return {
        "EvaluationDataset": EvaluationDataset,
        "SingleTurnSample": SingleTurnSample,
        "evaluate": evaluate,
        "LangchainEmbeddingsWrapper": LangchainEmbeddingsWrapper,
        "LangchainLLMWrapper": LangchainLLMWrapper,
        "RunConfig": RunConfig,
        "Faithfulness": Faithfulness,
        "AnswerRelevancy": answer_relevancy_cls,
        "ContextPrecision": context_precision_cls,
        "ContextRecall": context_recall_cls,
    }


def contexts_as_strings(value: Any) -> list[str] | None:
    if not isinstance(value, list) or not value:
        if value == []:
            return []
        return None
    chunks: list[str] = []
    for item in value:
        if isinstance(item, str):
            chunks.append(item)
        elif isinstance(item, dict):
            text = item.get("text") or item.get("content") or item.get("chunk")
            chunks.append(str(text) if text is not None else json.dumps(item))
        elif item is not None:
            chunks.append(str(item))
    return chunks


def join_eval_rows(
    gold_path: Path,
    responses_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Return ``(scored_rows, skipped_rows)``. Skipped rows keep a reason."""
    gold_items = load_testset(gold_path)
    responses = load_responses_by_question(responses_path)
    ready: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for item in gold_items:
        question = item["question"]
        question_type = item["question_type"]
        reference = item["reference_answer"].strip()
        if not reference:
            skipped.append(
                {
                    "question": question,
                    "question_type": question_type,
                    "reason": "missing reference_answer",
                }
            )
            continue

        response = responses.get(question)
        if response is None:
            skipped.append(
                {
                    "question": question,
                    "question_type": question_type,
                    "reason": "no matching row in responses.jsonl",
                }
            )
            continue

        if "answer" not in response or response["answer"] is None:
            skipped.append(
                {
                    "question": question,
                    "question_type": question_type,
                    "reason": "missing answer",
                }
            )
            continue

        contexts = contexts_as_strings(response.get("contexts"))
        if contexts is None:
            skipped.append(
                {
                    "question": question,
                    "question_type": question_type,
                    "reason": "missing contexts",
                }
            )
            continue

        ready.append(
            {
                "question": question,
                "question_type": question_type,
                "reference_answer": reference,
                "answer": str(response["answer"]),
                "contexts": contexts,
            }
        )
    return ready, skipped


def clip_for_embeddings(text: str, max_chars: int = MAX_EMBEDDING_CHARS) -> str:
    """Keep embedding inputs under the Lehmus 512-token limit."""
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped
    return stripped[:max_chars].rstrip() + "…"


def build_dataset(rows: list[dict[str, Any]], ragas: dict[str, Any]) -> Any:
    sample_cls = ragas["SingleTurnSample"]
    dataset_cls = ragas["EvaluationDataset"]
    samples = [
        sample_cls(
            user_input=clip_for_embeddings(row["question"], 512),
            response=clip_for_embeddings(row["answer"]),
            retrieved_contexts=[clip_for_embeddings(chunk) for chunk in row["contexts"]],
            reference=clip_for_embeddings(row["reference_answer"]),
        )
        for row in rows
    ]
    return dataset_cls(samples=samples)


def _make_metric(cls: Any, llm: Any, embeddings: Any) -> Any:
    """Instantiate a metric, then attach llm/embeddings if the constructor differs."""
    metric = None
    for kwargs in (
        {"llm": llm, "embeddings": embeddings},
        {"llm": llm},
        {},
    ):
        try:
            metric = cls(**kwargs)
            break
        except TypeError:
            continue
    if metric is None:
        raise TypeError(f"Could not construct RAGAS metric {cls}")
    if getattr(metric, "llm", None) is None and hasattr(metric, "llm"):
        metric.llm = llm
    if hasattr(metric, "embeddings"):
        metric.embeddings = embeddings
    return metric


def build_models(settings: Settings, embedding_model: str) -> tuple[Any, Any]:
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    chat = ChatOpenAI(
        model=settings.lehmus_model,
        api_key=settings.lehmus_api_key,
        base_url=settings.lehmus_base_url,
        temperature=0,
        max_retries=5,
        timeout=120,
    )
    embeddings = OpenAIEmbeddings(
        model=embedding_model,
        api_key=settings.lehmus_api_key,
        base_url=settings.lehmus_base_url,
        max_retries=5,
        timeout=120,
        check_embedding_ctx_length=False,
    )
    return chat, embeddings


def pick_column(frame: pd.DataFrame, aliases: tuple[str, ...]) -> str | None:
    lower = {str(col).lower(): str(col) for col in frame.columns}
    for alias in aliases:
        if alias in lower:
            return lower[alias]
    return None


def normalise_results(
    raw: pd.DataFrame,
    rows: list[dict[str, Any]],
) -> pd.DataFrame:
    """Map RAGAS output onto the required per-question columns."""
    question_col = pick_column(raw, ("user_input", "question"))
    if question_col is None:
        raise RuntimeError(f"RAGAS result is missing a question column: {list(raw.columns)}")

    type_by_question = {row["question"]: row["question_type"] for row in rows}
    out = pd.DataFrame(
        {
            "question": raw[question_col].astype(str),
        }
    )
    out["question_type"] = out["question"].map(type_by_question)

    for metric, aliases in METRIC_ALIASES.items():
        source = pick_column(raw, aliases)
        if source is None:
            logger.warning("RAGAS did not return a %s column; filling NaN. columns=%s", metric, list(raw.columns))
            out[metric] = pd.NA
        else:
            out[metric] = pd.to_numeric(raw[source], errors="coerce")
    return out[list(("question", "question_type") + METRIC_COLUMNS)]


def mean_metrics(frame: pd.DataFrame) -> dict[str, float | None]:
    scores: dict[str, float | None] = {}
    for metric in METRIC_COLUMNS:
        series = pd.to_numeric(frame[metric], errors="coerce") if metric in frame.columns else pd.Series(dtype=float)
        scores[metric] = None if series.dropna().empty else float(series.mean())
    return scores


def format_score(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def write_report(
    path: Path,
    overall: dict[str, float | None],
    in_domain: dict[str, float | None],
    out_of_domain: dict[str, float | None],
    by_type: dict[str, dict[str, float | None]],
    type_counts: dict[str, int],
    skipped: list[dict[str, str]],
    n_scored: int,
) -> None:
    lines = [
        "# Overall Results",
        "",
        f"Scored questions: **{n_scored}**. Skipped: **{len(skipped)}**.",
        "",
        "| Metric | All scored | In-domain | Out-of-domain |",
        "| --- | --- | --- | --- |",
    ]
    for metric in METRIC_COLUMNS:
        lines.append(
            f"| {metric} | {format_score(overall[metric])} | "
            f"{format_score(in_domain[metric])} | {format_score(out_of_domain[metric])} |"
        )
    lines.extend(
        [
            "",
            "Out-of-domain items use a fixed refusal gold label. Their context recall/precision",
            "describe whether retrieved chunks support that refusal, not whether the system",
            "answered a world-knowledge question correctly. Read them separately from in-domain scores.",
            "",
            "# By Question Type",
            "",
        ]
    )
    for question_type in QUESTION_TYPE_ORDER:
        lines.append(f"## {question_type}")
        lines.append("")
        if question_type not in by_type:
            lines.append("- no scored rows")
            lines.append("")
            continue
        count = type_counts.get(question_type, 0)
        lines.append(f"n = {count}")
        lines.append("")
        for metric in METRIC_COLUMNS:
            lines.append(f"- {metric}: {format_score(by_type[question_type][metric])}")
        lines.append("")

    extra_types = [name for name in by_type if name not in QUESTION_TYPE_ORDER]
    for question_type in extra_types:
        lines.append(f"## {question_type}")
        lines.append("")
        lines.append(f"n = {type_counts.get(question_type, 0)}")
        lines.append("")
        for metric in METRIC_COLUMNS:
            lines.append(f"- {metric}: {format_score(by_type[question_type][metric])}")
        lines.append("")

    lines.extend(["# Skipped rows", ""])
    if not skipped:
        lines.append("- none")
    else:
        for row in skipped:
            lines.append(
                f"- **{row['question_type']}** — {row['question']} ({row['reason']})"
            )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score LiteratureExplorer responses with RAGAS via Lehmus."
    )
    parser.add_argument("--gold", type=Path, default=TESTSET_WITH_GOLD_PATH)
    parser.add_argument("--responses", type=Path, default=RESPONSES_PATH)
    parser.add_argument("--results", type=Path, default=RAGAS_RESULTS_PATH)
    parser.add_argument("--summary", type=Path, default=RAGAS_SUMMARY_PATH)
    parser.add_argument("--report", type=Path, default=RAGAS_REPORT_PATH)
    parser.add_argument("--max-workers", type=int, default=MAX_WORKERS)
    parser.add_argument(
        "--model",
        default="",
        help="Lehmus chat model id (overrides LEHMUS_MODEL).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run the judge even if results/ragas_results.csv already exists.",
    )
    return parser.parse_args()


def _write_outputs(
    args: argparse.Namespace,
    scored: pd.DataFrame,
    rows: list[dict[str, Any]],
    skipped: list[dict[str, str]],
) -> None:
    if "question_type" not in scored.columns or scored["question_type"].isna().all():
        scored = scored.copy()
        type_by_question = {row["question"]: row["question_type"] for row in rows}
        scored["question_type"] = scored["question"].map(type_by_question)
    in_mask = scored["question_type"].ne(OUT_OF_DOMAIN)
    ood_mask = scored["question_type"].eq(OUT_OF_DOMAIN)
    overall = mean_metrics(scored)
    in_domain = mean_metrics(scored.loc[in_mask])
    out_of_domain = mean_metrics(scored.loc[ood_mask])
    by_type: dict[str, dict[str, float | None]] = {}
    type_counts: dict[str, int] = {}
    for question_type, group in scored.groupby("question_type", dropna=False):
        key = str(question_type)
        by_type[key] = mean_metrics(group)
        type_counts[key] = int(len(group))

    args.results.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.results, index=False)
    summary = {metric: overall[metric] for metric in METRIC_COLUMNS}
    summary["n_scored"] = int(len(scored))
    summary["n_skipped"] = int(len(skipped))
    summary["in_domain"] = in_domain
    summary["out_of_domain"] = out_of_domain
    summary["by_question_type"] = by_type
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_report(
        args.report,
        overall,
        in_domain,
        out_of_domain,
        by_type,
        type_counts,
        skipped,
        n_scored=len(scored),
    )
    logger.info("Wrote %s", args.results)
    logger.info("Wrote %s", args.summary)
    logger.info("Wrote %s", args.report)
    print("RAGAS overall")
    for metric in METRIC_COLUMNS:
        print(f"  {metric}: {format_score(overall[metric])}")
    print(f"  scored: {len(scored)}")
    print(f"  skipped: {len(skipped)}")
    print(f"  results: {args.results}")
    print(f"  summary: {args.summary}")
    print(f"  report: {args.report}")


def main() -> None:
    configure_logging()
    args = parse_args()
    settings = load_settings()
    if not args.gold.exists():
        raise SystemExit(
            f"Gold file not found: {args.gold}. Run python -m scripts.build_gold_dataset first."
        )
    if args.max_workers < 1:
        raise SystemExit("--max-workers must be >= 1")

    logger.info("Loading gold from %s and responses from %s", args.gold, args.responses)
    rows, skipped = join_eval_rows(args.gold, args.responses)
    logger.info("Ready to score %s questions; skipped %s", len(rows), len(skipped))
    for row in skipped:
        logger.warning("skip question=%r reason=%s", row["question"], row["reason"])
    if not rows:
        raise SystemExit("No complete rows to evaluate.")

    if args.results.exists() and not args.force:
        logger.info("Reusing cached RAGAS scores from %s (pass --force to re-run)", args.results)
        scored = pd.read_csv(args.results)
        _write_outputs(args, scored, rows, skipped)
        return

    missing_judge = settings.missing("lehmus_api_key", "lehmus_base_url")
    if missing_judge:
        raise SystemExit("Missing required environment variables: " + ", ".join(missing_judge))

    embedding_model = os.getenv("LEHMUS_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip() or DEFAULT_EMBEDDING_MODEL
    client = GoldClient(settings, model=args.model or settings.lehmus_model)
    try:
        model_id = resolve_model(client, settings.lehmus_model, args.model)
    finally:
        client.close()
    settings = replace(settings, lehmus_model=model_id)
    logger.info("Using Lehmus chat model %s", settings.lehmus_model)

    logger.info("Importing RAGAS")
    ragas = _import_ragas()
    dataset = build_dataset(rows, ragas)
    chat, embeddings = build_models(settings, embedding_model)
    llm = ragas["LangchainLLMWrapper"](chat)
    emb = ragas["LangchainEmbeddingsWrapper"](embeddings)
    metrics = [
        _make_metric(ragas["Faithfulness"], llm, emb),
        _make_metric(ragas["AnswerRelevancy"], llm, emb),
        _make_metric(ragas["ContextPrecision"], llm, emb),
        _make_metric(ragas["ContextRecall"], llm, emb),
    ]
    run_config = ragas["RunConfig"](
        max_workers=args.max_workers,
        max_retries=5,
        max_wait=30,
        timeout=180,
        log_tenacity=True,
    )
    logger.info(
        "Starting RAGAS evaluate n=%s max_workers=%s llm=%s embeddings=%s",
        len(rows),
        args.max_workers,
        settings.lehmus_model,
        embedding_model,
    )
    evaluate_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "metrics": metrics,
        "llm": llm,
        "embeddings": emb,
        "run_config": run_config,
        "raise_exceptions": False,
    }
    try:
        result = ragas["evaluate"](show_progress=True, **evaluate_kwargs)
    except TypeError:
        result = ragas["evaluate"](**evaluate_kwargs)

    raw = result.to_pandas()
    scored = normalise_results(raw, rows)
    _write_outputs(args, scored, rows, skipped)


if __name__ == "__main__":
    main()
