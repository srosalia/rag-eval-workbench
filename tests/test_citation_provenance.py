import json

import pytest

from app.rag.synthesizer import audit_citations
from app.schemas import CitationAudit, EvalQuestionResult, EvidenceChunk, TokenUsage
from eval.run_rag_eval import (
    citation_metrics, clean_refusal, format_markdown_table, load_latest_report, run_evaluation,
)


def chunk(chunk_id="first", doc_id="policy"):
    return EvidenceChunk(rank=1, chunk_id=chunk_id, doc_id=doc_id, title="Test",
                         section="Sec. 11", content="Report within 72 hours.", support_score=1)


def trace(audit, refused=False):
    return EvalQuestionResult(id="q", question="How soon?", answerable=True, grounded=False,
                              refused=refused, latency_ms=1, citation_audit=audit)


def test_raw_attempts_include_mixed_unknown_malformed_and_duplicate_tags():
    audit = audit_citations(
        "48 hours [policy · Sec. 11] [other · Sec. 11] [broken] [policy · Sec. 11] [unfinished",
        [chunk()],
    )
    assert [a.status for a in audit.attempts] == [
        "valid", "unknown", "malformed", "valid", "malformed"
    ]
    # A wrong time with a valid tag still has no measured factual support.
    metrics = citation_metrics([trace(audit), trace(CitationAudit()), trace(audit, refused=True)])
    assert metrics.raw_validity == 2 / 5
    assert metrics.raw_presence == 1 / 2
    assert metrics.claim_support is None


def test_ambiguous_section_and_empty_denominators():
    audit = audit_citations("[policy · Sec. 11]", [chunk(), chunk("second")])
    assert audit.attempts[0].status == "ambiguous"
    assert citation_metrics([trace(audit)]).raw_validity == 0
    assert citation_metrics([trace(CitationAudit())]).raw_validity is None
    assert citation_metrics([]).raw_presence is None
    assert citation_metrics([]).automatic_rate is None


@pytest.mark.parametrize("answer, source", [
    ("Within 72 hours.", "appended"),
    ("See Sec. 11 for details.", "inferred"),
    ("Within 72 hours [policy · Sec. 11]", "explicit"),
])
def test_provenance_before_attachment(monkeypatch, seeded_pipeline, answer, source):
    synth = seeded_pipeline.synthesizer
    monkeypatch.setattr(synth, "_synthesize_mock", lambda *args: (answer, TokenUsage()))
    result = synth.synthesize("How soon?", [chunk()], "hybrid_rerank")
    assert result.grounded and result.citations  # Legacy signal remains available.
    metrics = citation_metrics([trace(result.citation_audit)])
    assert metrics.raw_presence == int(source == "explicit")
    assert metrics.automatic_rate == int(source == "appended")
    assert metrics.with_inference == int(source == "inferred")


def test_refusal_with_citation_attempt_does_not_pass(seeded_pipeline):
    response = seeded_pipeline.query(question="What is the HIPAA privacy rule?",
                                     retrieval_method="hybrid_rerank", top_k=3)
    assert clean_refusal(response)
    response.citation_audit = audit_citations("[unknown · unknown]", [])
    assert not clean_refusal(response)


def test_v2_and_old_report_roundtrip(seeded_pipeline, tmp_path):
    path = tmp_path / "report.json"
    report = run_evaluation(seeded_pipeline, report_path=path)
    assert report.report_version == 2
    rerank = next(m for m in report.methods if m.method == "hybrid_rerank")
    assert rerank.citation_metrics.answered == rerank.citation_metrics.with_attempts == 15
    assert rerank.citation_metrics.valid_attempts == rerank.citation_metrics.attempts == 20
    assert rerank.citation_metrics.with_append == 0
    assert load_latest_report(path) == report
    saved = json.loads(path.read_text())
    del saved["report_version"]
    for method in saved["methods"]:
        del method["citation_metrics"]
    for rows in saved["details"].values():
        for row in rows:
            del row["citation_audit"]
    path.write_text(json.dumps(saved))
    legacy = load_latest_report(path)
    assert legacy.report_version == 1
    assert legacy.methods[0].citation_metrics is None
    assert "N/A" in format_markdown_table(legacy)
    with pytest.raises(ValueError, match="top_k"):
        run_evaluation(seeded_pipeline, top_k=5)


def test_wrong_document_cannot_get_validity_from_section_match(monkeypatch, seeded_pipeline):
    synth = seeded_pipeline.synthesizer
    monkeypatch.setattr(synth, "_synthesize_mock",
                        lambda *args: ("See [wrong · Sec. 11]", TokenUsage()))
    result = synth.synthesize("How soon?", [chunk()], "hybrid_rerank")
    assert result.citation_audit.inferred_chunk_ids == ["first"]
    assert result.citation_audit.attempts[0].status == "unknown"
    assert citation_metrics([trace(result.citation_audit)]).raw_validity == 0
