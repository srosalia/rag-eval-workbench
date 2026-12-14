from __future__ import annotations

from pathlib import Path

from app.rag.pipeline import RAGPipeline
from eval.run_rag_eval import run_evaluation


def test_offline_eval_harness_meets_quality_gates(seeded_pipeline: RAGPipeline, tmp_path: Path) -> None:
    report_file = tmp_path / "eval_report.json"
    report = run_evaluation(
        pipeline=seeded_pipeline,
        golden_path=Path("data/eval_golden.jsonl"),
        report_path=report_file,
    )

    assert report_file.exists()
    assert report.total_questions == 22

    by_method = {m.method: m for m in report.methods}
    assert set(by_method.keys()) == {"bm25", "vector", "hybrid", "hybrid_rerank"}

    bm25 = by_method["bm25"]
    hybrid_rerank = by_method["hybrid_rerank"]

    # Hard quality gates required by specification
    assert hybrid_rerank.unanswerable_count == 7
    assert hybrid_rerank.recall_at_3 >= 0.90
    assert hybrid_rerank.unanswerable_refusal_rate == 1.0
    assert hybrid_rerank.citation_grounding_rate == 1.0
    assert hybrid_rerank.false_refusal_rate == 0.0

    # Verify hybrid_rerank genuinely outperforms sparse-only BM25
    assert hybrid_rerank.recall_at_3 >= bm25.recall_at_3
    assert hybrid_rerank.mrr_at_3 > bm25.mrr_at_3

    # Verify telemetry and cost projections are populated
    assert hybrid_rerank.p50_latency_ms >= 0.0
    assert hybrid_rerank.p95_latency_ms >= hybrid_rerank.p50_latency_ms
    assert hybrid_rerank.projected_cost_100_claude_sonnet_usd > 0.0
    assert hybrid_rerank.projected_cost_100_gpt4o_mini_usd > 0.0
    assert (
        hybrid_rerank.projected_cost_100_claude_sonnet_usd
        > hybrid_rerank.projected_cost_100_gpt4o_mini_usd
    )
