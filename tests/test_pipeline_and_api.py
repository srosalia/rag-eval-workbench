from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_and_web_ui_served(api_client: TestClient) -> None:
    health = api_client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["storage_backend"] == "sqlite"
    assert body["document_count"] == 4
    assert body["chunk_count"] >= 20

    index_resp = api_client.get("/")
    assert index_resp.status_code == 200
    assert "RAG Eval Workbench" in index_resp.text


def test_query_endpoint_returns_grounded_answer_with_verified_citations(api_client: TestClient) -> None:
    resp = api_client.post(
        "/api/query",
        json={
            "question": "What are the acceptable Bid Security forms and required percentage rates under GPPB-IRR Sec. 27?",
            "retrieval_method": "hybrid_rerank",
            "top_k": 3,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["grounded"] is True
    assert data["refused"] is False
    assert data["retrieval_method"] == "hybrid_rerank"
    assert len(data["citations"]) >= 1
    assert data["citations"][0]["doc_id"] == "gppb_public_bidding"
    assert data["citations"][0]["section"] == "GPPB-IRR Sec. 27"
    assert "[gppb_public_bidding · GPPB-IRR Sec. 27]" in data["answer"]
    assert data["tokens"]["total_tokens"] > 0
    assert data["latency_ms"] >= 0.0


def test_query_endpoint_refuses_unanswerable_trap_question(api_client: TestClient) -> None:
    resp = api_client.post(
        "/api/query",
        json={
            "question": "What is the withholding tax rate on long-term cryptocurrency staking rewards?",
            "retrieval_method": "hybrid_rerank",
            "top_k": 3,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["refused"] is True
    assert data["grounded"] is False
    assert data["citations"] == []
    assert "cannot answer" in data["answer"].lower()


def test_document_upload_deduplication_and_live_retrieval(api_client: TestClient) -> None:
    policy_md = (
        "# Travel Expense Policy\n"
        "Document ID: travel_expense_policy\n\n"
        "## TRV-1 · International Meal Per Diem\n"
        "Employees traveling internationally receive a flat meal per diem of USD 85 per calendar day. "
        "Receipts must be uploaded to the finance portal within 14 calendar days of return.\n"
    ).encode("utf-8")

    first = api_client.post(
        "/api/documents",
        files={"file": ("travel_policy.md", policy_md, "text/markdown")},
        data={"chunk_size": "600", "chunk_overlap": "100"},
    )
    assert first.status_code == 200
    first_data = first.json()
    assert first_data["doc_id"] == "travel_expense_policy"
    assert first_data["deduplicated"] is False
    assert first_data["chunk_count"] == 1

    # Re-uploading identical content must deduplicate via SHA-256
    second = api_client.post(
        "/api/documents",
        files={"file": ("travel_policy_duplicate.md", policy_md, "text/markdown")},
    )
    assert second.status_code == 200
    assert second.json()["deduplicated"] is True

    # Newly indexed policy must be immediately retrievable with citations
    query_resp = api_client.post(
        "/api/query",
        json={
            "question": "What is the international meal per diem and receipt upload deadline?",
            "retrieval_method": "hybrid_rerank",
            "top_k": 3,
        },
    )
    assert query_resp.status_code == 200
    q_data = query_resp.json()
    assert q_data["refused"] is False
    assert q_data["grounded"] is True
    assert q_data["citations"][0]["doc_id"] == "travel_expense_policy"
    assert "85" in q_data["answer"]


def test_paste_text_upload_inline_validation_and_delete_document(api_client: TestClient) -> None:
    # Submitting neither a file nor pasted text must return a clear 400 validation error
    empty_resp = api_client.post("/api/documents", data={"title": "", "pasted_text": ""})
    assert empty_resp.status_code == 400
    assert "Select a file or paste policy text" in empty_resp.json()["detail"]

    # Paste policy text with inline CODE-YYYY Sec. X.Y marker
    pasted = (
        "SEC-2026 Sec. 9.1: All engineering laptops must lock automatically after five (5) minutes "
        "of screen inactivity and enforce FileVault disk encryption."
    )
    paste_resp = api_client.post(
        "/api/documents",
        data={
            "title": "Laptop Endpoint Standard",
            "pasted_text": pasted,
            "chunk_size": "800",
            "chunk_overlap": "100",
        },
    )
    assert paste_resp.status_code == 200
    paste_data = paste_resp.json()
    assert paste_data["doc_id"] == "laptop_endpoint_standard"
    assert paste_data["deduplicated"] is False
    assert paste_data["chunk_count"] == 1

    # Query the newly pasted policy and verify extracted section label (not Overview)
    q_resp = api_client.post(
        "/api/query",
        json={
            "question": "After how many minutes of inactivity must engineering laptops lock?",
            "retrieval_method": "hybrid_rerank",
            "top_k": 3,
        },
    )
    assert q_resp.status_code == 200
    q_data = q_resp.json()
    assert q_data["refused"] is False
    assert q_data["citations"][0]["doc_id"] == "laptop_endpoint_standard"
    assert q_data["citations"][0]["section"] == "SEC-2026 Sec. 9.1"

    # Delete the uploaded document and confirm corpus count drops and 404 on second delete
    del_resp = api_client.delete("/api/documents/laptop_endpoint_standard")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    docs = api_client.get("/api/documents").json()
    assert all(d["doc_id"] != "laptop_endpoint_standard" for d in docs)

    missing_del = api_client.delete("/api/documents/laptop_endpoint_standard")
    assert missing_del.status_code == 404


def test_eval_endpoints_run_and_cache_report(api_client: TestClient) -> None:
    run_resp = api_client.post("/api/eval/run")
    assert run_resp.status_code == 200
    report = run_resp.json()
    assert report["total_questions"] == 22
    assert len(report["methods"]) == 4

    latest_resp = api_client.get("/api/eval/latest")
    assert latest_resp.status_code == 200
    assert latest_resp.json()["generated_at"] == report["generated_at"]
