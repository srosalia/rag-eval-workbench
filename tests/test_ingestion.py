from __future__ import annotations

import io

import pytest
from pypdf import PdfWriter

from app.ingestion.chunker import chunk_document, extract_text_from_bytes, sha256_text
from app.rag.pipeline import RAGPipeline


def test_chunk_document_preserves_sections_and_determinism() -> None:
    md = """# Sample Compliance Policy
Document ID: sample_policy

## POL-1 · Retention Rule
Records must stay archived for five (5) years after closure.

## POL-2 · Encryption Rule
All traffic must use TLS 1.3 and AES-256-GCM at rest.
"""
    first = chunk_document(md, filename="sample.md", chunk_size=500, chunk_overlap=80)
    second = chunk_document(md, filename="sample.md", chunk_size=500, chunk_overlap=80)

    assert first.doc_id == "sample_policy"
    assert first.title == "Sample Compliance Policy"
    assert first.content_hash == second.content_hash
    assert [c.chunk_id for c in first.chunks] == [c.chunk_id for c in second.chunks]
    assert [c.section for c in first.chunks] == ["POL-1", "POL-2"]


def test_chunk_document_splits_long_section_with_overlap() -> None:
    sentences = [f"Clause number {i} defines mandatory audit evidence checks for enterprise tenants." for i in range(1, 25)]
    text = "# Long Policy\n\n## LONG-1 · Extended Section\n" + " ".join(sentences)

    parsed = chunk_document(text, filename="long.md", chunk_size=300, chunk_overlap=60)
    assert len(parsed.chunks) >= 4
    assert all(len(c.content) <= 300 for c in parsed.chunks)
    assert all(c.section == "LONG-1" for c in parsed.chunks)


def test_sha256_deduplication_skips_duplicate_ingestion(seeded_pipeline: RAGPipeline) -> None:
    content = "# Vendor Risk Policy\n\n## VR-1 · Annual Review\nCritical vendors undergo annual SOC 2 review.\n"
    first = seeded_pipeline.ingest_text(content, filename="vendor_risk.md")
    second = seeded_pipeline.ingest_text(content, filename="vendor_risk_copy.md")

    assert first.deduplicated is False
    assert second.deduplicated is True
    assert first.content_hash == second.content_hash == sha256_text(content)
    assert first.doc_id == second.doc_id


def test_unsupported_file_extension_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported file format"):
        extract_text_from_bytes("archive.zip", b"PK\x03\x04")


def test_pdf_without_text_raises_clean_error() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)

    with pytest.raises(ValueError, match="no extractable text"):
        extract_text_from_bytes("blank.pdf", buf.getvalue())


def test_uploaded_markdown_and_inline_section_markers_avoid_overview_fallback() -> None:
    # Case 1: Markdown with # Title only (no ## headings) uses title instead of Overview
    title_only_md = "# Remote Work Policy\n\nEmployees working remotely must enable full-disk encryption.\n"
    parsed_title = chunk_document(title_only_md, filename="remote.md")
    assert len(parsed_title.chunks) == 1
    assert parsed_title.chunks[0].section == "Remote Work Policy"
    assert parsed_title.chunks[0].section != "Overview"

    # Case 2: Plain text with inline CODE-YYYY Sec. X.Y markers extracts real section codes
    inline_txt = (
        "HR-2026 Sec. 4.2: Employees receive a monthly home-office connectivity stipend of USD 60.\n\n"
        "HR-2026 Sec. 4.3 — Equipment Refresh\n"
        "Company laptops are replaced every three (3) years.\n"
    )
    parsed_inline = chunk_document(inline_txt, filename="hr_stipends.txt")
    assert [c.section for c in parsed_inline.chunks] == ["HR-2026 Sec. 4.2", "HR-2026 Sec. 4.3"]

    # Case 3: Markdown with ## CODE-YYYY Sec. X.Y and paragraph-embedded marker
    embedded_md = (
        "# Vendor Onboarding Standard\n\n"
        "Under VND-2026 Sec. 2.1, every tier-1 supplier must submit an annual SOC 2 report.\n"
    )
    parsed_embedded = chunk_document(embedded_md, filename="vendor_onboarding.md")
    assert parsed_embedded.chunks[0].section == "VND-2026 Sec. 2.1"
