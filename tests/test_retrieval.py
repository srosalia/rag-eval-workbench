from __future__ import annotations

import math

from app.rag.embeddings import LocalSemanticEmbedder
from app.rag.pipeline import RAGPipeline


def test_local_embedder_produces_unit_normalized_vectors() -> None:
    embedder = LocalSemanticEmbedder(dim=384)
    vec = embedder.embed_query("Mandatory 72-hour personal data breach notification to NPC")
    assert len(vec) == 384
    norm = math.sqrt(sum(v * v for v in vec))
    assert math.isclose(norm, 1.0, rel_tol=1e-4)


def test_local_embedder_captures_semantic_paraphrase_similarity() -> None:
    embedder = LocalSemanticEmbedder(dim=384)
    v_query = embedder.embed_query("How fast must offboarded workers lose workspace logins after resigning?")
    v_target = embedder.embed_query(
        "SOC2-CC6.2 SCIM 2.0 Automated Provisioning and Deprovisioning SLAs. "
        "When an employee leaves voluntarily, revoke application sessions within four hours."
    )
    v_unrelated = embedder.embed_query(
        "GPPB-IRR Sec. 21 Invitation to Bid must be posted continuously for seven calendar days on PhilGEPS."
    )

    sim_target = sum(a * b for a, b in zip(v_query, v_target, strict=True))
    sim_unrelated = sum(a * b for a, b in zip(v_query, v_unrelated, strict=True))
    assert sim_target > sim_unrelated + 0.15


def test_bm25_exact_lookup_returns_expected_section(seeded_pipeline: RAGPipeline) -> None:
    evidence = seeded_pipeline.retriever.retrieve(
        "How long must the Invitation to Bid be posted on PhilGEPS?",
        method="bm25",
        top_k=3,
    )
    assert len(evidence) == 3
    assert evidence[0].doc_id == "gppb_public_bidding"
    assert evidence[0].section == "GPPB-IRR Sec. 21"
    assert evidence[0].bm25_score > 0.0


def test_hybrid_rerank_promotes_exact_section_and_populates_all_scores(seeded_pipeline: RAGPipeline) -> None:
    evidence = seeded_pipeline.retriever.retrieve(
        "How soon must a company report a serious leak of sensitive customer records to the privacy regulator?",
        method="hybrid_rerank",
        top_k=3,
    )
    assert evidence[0].doc_id == "npc_breach_rules"
    assert evidence[0].section == "NPC-16-03 Sec. 11"
    assert evidence[0].rrf_score > 0.0
    assert evidence[0].rerank_score > 0.0
    assert evidence[0].vector_score > 0.0
    assert evidence[0].support_score >= seeded_pipeline.settings.refusal_threshold


def test_unanswerable_trap_scores_below_refusal_threshold(seeded_pipeline: RAGPipeline) -> None:
    result = seeded_pipeline.query(
        "What is the annual employee dental and orthodontic reimbursement cap in the HR benefits handbook?",
        retrieval_method="hybrid_rerank",
        top_k=3,
    )
    assert result.refused is True
    assert result.grounded is False
    assert result.citations == []
    assert result.refusal_reason is not None


def test_domain_adjacent_hipaa_and_ccpa_traps_refuse_cleanly(seeded_pipeline: RAGPipeline) -> None:
    traps = [
        (
            "What are the HIPAA Business Associate Agreement notification deadlines for US healthcare providers?",
            "HIPAA",
        ),
        (
            "Under California CCPA, how many days does a business have to fulfill a consumer personal data deletion request?",
            "CCPA",
        ),
    ]
    for question, expected_entity in traps:
        for method in ("bm25", "vector", "hybrid", "hybrid_rerank"):
            result = seeded_pipeline.query(question, retrieval_method=method, top_k=3)
            assert result.refused is True, f"{method} failed to refuse: {question}"
            assert result.grounded is False
            assert result.citations == []
            assert result.refusal_reason is not None
            assert expected_entity in result.refusal_reason
