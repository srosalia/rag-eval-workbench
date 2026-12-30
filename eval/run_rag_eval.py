from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.config import Settings
from app.rag.pipeline import RAGPipeline
from app.rag.synthesizer import calculate_model_cost_usd
from app.schemas import (
    CitationMetrics,
    EvalMethodMetrics,
    EvalQuestionResult,
    EvalReportResponse,
    RetrievalMethod,
    RAGQueryResponse,
)

EVAL_METHODS: tuple[RetrievalMethod, ...] = (
    "bm25",
    "vector",
    "hybrid",
    "hybrid_rerank",
)


def load_golden_dataset(path: Path) -> list[dict]:
    """Load the JSONL golden evaluation set."""
    if not path.exists():
        raise FileNotFoundError(f"Golden dataset not found at {path}")
    items: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            items.append(json.loads(stripped))
    if not items:
        raise ValueError(f"Golden dataset at {path} is empty.")
    return items


def clean_refusal(response: RAGQueryResponse) -> bool:
    return (
        response.refused and not response.grounded and not response.citations
        and response.citation_audit is not None and not response.citation_audit.attempts
    )


def citation_metrics(traces: list[EvalQuestionResult]) -> CitationMetrics:
    audits = [t.citation_audit for t in traces if t.answerable and not t.refused]
    if any(a is None for a in audits):
        raise ValueError("Missing citation provenance in a new evaluation")
    attempts = [item for audit in audits for item in audit.attempts]
    present = sum(bool(a.attempts) for a in audits)
    valid = sum(item.status == "valid" for item in attempts)
    appended = sum(a.appended_chunk_id is not None for a in audits)
    return CitationMetrics(
        answered=len(audits),
        with_attempts=present,
        attempts=len(attempts),
        valid_attempts=valid,
        with_append=appended,
        with_inference=sum(bool(a.inferred_chunk_ids) for a in audits),
        raw_presence=present / len(audits) if audits else None,
        raw_validity=valid / len(attempts) if attempts else None,
        automatic_rate=appended / len(audits) if audits else None,
    )


def run_evaluation(
    pipeline: RAGPipeline,
    golden_path: Path | None = None,
    report_path: Path | None = None,
    top_k: int = 3,
) -> EvalReportResponse:
    """Run the 4-method evaluation benchmark on the golden dataset and optionally save JSON output."""
    if top_k != 3:
        raise ValueError("The @3 benchmark requires top_k=3")
    dataset_path = golden_path or pipeline.settings.eval_golden_path
    questions = load_golden_dataset(dataset_path)

    method_metrics: list[EvalMethodMetrics] = []
    details_by_method: dict[str, list[EvalQuestionResult]] = {}

    for method in EVAL_METHODS:
        answerable_total = 0
        unanswerable_total = 0
        hits_at_3 = 0
        rr_sum = 0.0
        grounded_answerable = 0
        false_refusals = 0
        traps_refused = 0

        latencies_ms: list[float] = []
        claude_costs: list[float] = []
        gpt4o_mini_costs: list[float] = []
        question_traces: list[EvalQuestionResult] = []

        for item in questions:
            response = pipeline.query(
                question=item["question"],
                retrieval_method=method,
                top_k=top_k,
            )
            latencies_ms.append(response.latency_ms)
            claude_costs.append(calculate_model_cost_usd(response.tokens, "claude-sonnet-4-5"))
            gpt4o_mini_costs.append(calculate_model_cost_usd(response.tokens, "gpt-4o-mini"))

            retrieved_pairs = [(e.doc_id, e.section) for e in response.evidence[:3]]
            retrieved_labels = [f"{e.doc_id} · {e.section}" for e in response.evidence]

            if item["answerable"]:
                answerable_total += 1
                target = (item["expected_doc_id"], item["expected_section"])
                if target in retrieved_pairs:
                    hits_at_3 += 1
                    rank = retrieved_pairs.index(target) + 1
                    rr = 1.0 / rank
                    hit = True
                else:
                    rr = 0.0
                    hit = False
                rr_sum += rr

                if response.refused:
                    false_refusals += 1
                elif response.grounded and len(response.citations) > 0:
                    # Verify citations reference real retrieved chunks
                    evidence_ids = {e.chunk_id for e in response.evidence}
                    if all(c.chunk_id in evidence_ids for c in response.citations):
                        grounded_answerable += 1

                question_traces.append(
                    EvalQuestionResult(
                        id=item["id"],
                        question=item["question"],
                        answerable=True,
                        expected_doc_id=item["expected_doc_id"],
                        expected_section=item["expected_section"],
                        retrieved_sections=retrieved_labels,
                        hit_at_3=hit,
                        reciprocal_rank=round(rr, 4),
                        citation_audit=response.citation_audit,
                        grounded=response.grounded,
                        refused=response.refused,
                        latency_ms=response.latency_ms,
                    )
                )
            else:
                unanswerable_total += 1
                if clean_refusal(response):
                    traps_refused += 1

                question_traces.append(
                    EvalQuestionResult(
                        id=item["id"],
                        question=item["question"],
                        answerable=False,
                        expected_doc_id=None,
                        expected_section=None,
                        retrieved_sections=retrieved_labels,
                        hit_at_3=None,
                        reciprocal_rank=None,
                        citation_audit=response.citation_audit,
                        grounded=response.grounded,
                        refused=response.refused,
                        latency_ms=response.latency_ms,
                    )
                )

        p50 = float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0
        p95 = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
        mean_claude_100 = (sum(claude_costs) / max(len(claude_costs), 1)) * 100.0
        mean_gpt_100 = (sum(gpt4o_mini_costs) / max(len(gpt4o_mini_costs), 1)) * 100.0

        method_metrics.append(
            EvalMethodMetrics(
                method=method,
                answerable_count=answerable_total,
                unanswerable_count=unanswerable_total,
                recall_at_3=round(hits_at_3 / max(answerable_total, 1), 4),
                mrr_at_3=round(rr_sum / max(answerable_total, 1), 4),
                citation_metrics=citation_metrics(question_traces),
                citation_grounding_rate=round(grounded_answerable / max(answerable_total, 1), 4),
                unanswerable_refusal_rate=round(traps_refused / max(unanswerable_total, 1), 4),
                false_refusal_rate=round(false_refusals / max(answerable_total, 1), 4),
                p50_latency_ms=round(p50, 2),
                p95_latency_ms=round(p95, 2),
                projected_cost_100_claude_sonnet_usd=round(mean_claude_100, 4),
                projected_cost_100_gpt4o_mini_usd=round(mean_gpt_100, 4),
            )
        )
        details_by_method[method] = question_traces

    report = EvalReportResponse(
        report_version=2,
        generated_at=datetime.now(timezone.utc).isoformat(),
        dataset_path=str(dataset_path),
        total_questions=len(questions),
        llm_provider=pipeline.synthesizer.active_provider,
        embedding_provider=pipeline.embedder.provider_name,
        storage_backend=pipeline.store.backend_name,
        methods=method_metrics,
        details=details_by_method,
    )

    output_path = report_path or pipeline.settings.eval_report_path
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    return report


def load_latest_report(report_path: Path) -> EvalReportResponse | None:
    """Load the latest saved benchmark report from disk, if available."""
    if not report_path.exists():
        return None
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    return EvalReportResponse.model_validate(raw)


def format_markdown_table(report: EvalReportResponse) -> str:
    """Render a clean Markdown benchmark table for terminal logs and README docs."""
    lines = [
        f"RAG Eval Workbench — 4-Method Benchmark ({report.total_questions} questions)",
        f"Mode: llm={report.llm_provider} | embeddings={report.embedding_provider} | storage={report.storage_backend}",
        "",
        "| Method | Recall@3 | MRR@3 | Legacy citation coverage | Raw presence | Raw validity | Auto-added | Trap refusal | False refusal | p50 Latency (ms) | p95 Latency (ms) | Est. / 100q (Claude Sonnet 4.5) | Est. / 100q (GPT-4o-mini) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    def percent(value: float | None) -> str:
        return "N/A" if value is None else f"{value * 100:.1f}%"

    for m in report.methods:
        c = m.citation_metrics
        lines.append(
            f"| `{m.method}` "
            f"| {m.recall_at_3 * 100:.1f}% "
            f"| {m.mrr_at_3:.3f} "
            f"| {m.citation_grounding_rate * 100:.1f}% "
            f"| {percent(c.raw_presence if c else None)} "
            f"| {percent(c.raw_validity if c else None)} "
            f"| {percent(c.automatic_rate if c else None)} "
            f"| {m.unanswerable_refusal_rate * 100:.1f}% "
            f"| {m.false_refusal_rate * 100:.1f}% "
            f"| {m.p50_latency_ms:.2f} "
            f"| {m.p95_latency_ms:.2f} "
            f"| ${m.projected_cost_100_claude_sonnet_usd:.4f} "
            f"| ${m.projected_cost_100_gpt4o_mini_usd:.4f} |"
        )
    lines.extend(["", "Claim-level factual support is unmeasured."])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the 22-question offline RAG evaluation benchmark across 4 retrieval methods."
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=Path("data/eval_golden.jsonl"),
        help="Path to golden JSONL evaluation dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval_latest.json"),
        help="Output path for the JSON evaluation report.",
    )
    parser.add_argument(
        "--database-url",
        type=str,
        default="sqlite:///:memory:",
        help="Database URL (defaults to in-memory SQLite for clean reproducible runs).",
    )
    args = parser.parse_args()

    settings = Settings(
        llm_provider="mock",
        embedding_provider="local",
        database_url=args.database_url,
        eval_golden_path=args.golden,
        eval_report_path=args.output,
    )
    pipeline = RAGPipeline(settings=settings)
    pipeline.seed_corpus()

    report = run_evaluation(
        pipeline=pipeline,
        golden_path=args.golden,
        report_path=args.output,
    )
    print(format_markdown_table(report))
    print(f"\nSaved JSON report to: {args.output}")

    rerank = next(m for m in report.methods if m.method == "hybrid_rerank")
    if rerank.recall_at_3 < 0.90 or rerank.unanswerable_refusal_rate < 1.0:
        print(
            "FAIL: hybrid_rerank did not meet quality gates (Recall@3 >= 0.90, Refusal Rate = 100%).",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
