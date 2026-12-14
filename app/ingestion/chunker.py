from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class ChunkDraft:
    """Deterministic text chunk ready for embedding and storage."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    chunk_index: int
    content: str
    content_hash: str


@dataclass(frozen=True)
class ParsedDocument:
    """Normalized document with deterministic SHA-256 hash and chunk list."""

    doc_id: str
    title: str
    source_path: str
    content_hash: str
    chunks: list[ChunkDraft]


def sha256_text(text: str) -> str:
    """Compute a stable SHA-256 hex digest over normalized UTF-8 text."""
    normalized = text.replace("\r\n", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def slugify_doc_id(name: str) -> str:
    """Convert a filename or title into a clean, URL-safe document identifier."""
    stem = Path(name).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return slug or "uploaded_doc"


def extract_text_from_bytes(filename: str, raw_bytes: bytes) -> str:
    """Extract UTF-8 text from Markdown, plain text, or PDF bytes."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                pages.append(f"## Page {idx}\n{page_text}")
        if not pages:
            raise ValueError("PDF file contains no extractable text.")
        return "\n\n".join(pages)

    if suffix in {".md", ".markdown", ".txt", ""}:
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = raw_bytes.decode("latin-1")
        if not text.strip():
            raise ValueError("Uploaded document is empty.")
        return text

    raise ValueError(f"Unsupported file format '{suffix}'. Upload .md, .txt, or .pdf.")


def _extract_title_and_doc_id(text: str, filename: str, explicit_doc_id: str | None = None) -> tuple[str, str]:
    title = Path(filename).stem.replace("_", " ").replace("-", " ").title()
    doc_id = explicit_doc_id or slugify_doc_id(filename)

    for line in text.splitlines()[:15]:
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
        elif stripped.lower().startswith("document id:") and not explicit_doc_id:
            candidate = stripped.split(":", 1)[1].strip()
            if candidate:
                doc_id = slugify_doc_id(candidate)
    return title, doc_id


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split text by level-2/3 headings while preserving section IDs and titles."""
    lines = text.replace("\r\n", "\n").splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_section = "Overview"
    current_lines: list[str] = []
    seen_heading = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and not seen_heading:
            # Skip top-level title line; already captured in document metadata.
            continue
        if stripped.lower().startswith("document id:") and not seen_heading:
            continue
        if stripped.lower().startswith("source:") and not seen_heading:
            continue

        heading_match = re.match(r"^#{2,3}\s+(.+)$", stripped)
        if heading_match:
            if current_lines and any(l.strip() for l in current_lines):
                sections.append((current_section, current_lines))
            seen_heading = True
            raw_heading = heading_match.group(1).strip()
            # Preserve exact section code before "·" if present, while also keeping full heading in body.
            if "·" in raw_heading:
                sec_code, sec_desc = [part.strip() for part in raw_heading.split("·", 1)]
                current_section = sec_code
                current_lines = [f"{sec_code} — {sec_desc}."]
            else:
                current_section = raw_heading
                current_lines = [f"{raw_heading}."]
        else:
            if stripped:
                current_lines.append(stripped)

    if current_lines and any(l.strip() for l in current_lines):
        sections.append((current_section, current_lines))

    cleaned: list[tuple[str, str]] = []
    for sec_name, sec_lines in sections:
        body = " ".join(sec_lines).strip()
        if body:
            cleaned.append((sec_name, body))
    return cleaned


def _window_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Deterministically slice long text into overlapping windows on word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= chunk_size:
        return [clean] if clean else []

    chunks: list[str] = []
    start = 0
    length = len(clean)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Prefer breaking on a sentence end or whitespace near the window edge.
            sentence_break = clean.rfind(". ", start + int(chunk_size * 0.55), end)
            if sentence_break != -1:
                end = sentence_break + 1
            else:
                space_break = clean.rfind(" ", start + int(chunk_size * 0.5), end)
                if space_break != -1:
                    end = space_break

        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break
        next_start = max(end - chunk_overlap, start + 1)
        # Align overlap start cleanly to a word boundary if possible.
        if next_start > 0 and clean[next_start - 1] != " ":
            aligned = clean.find(" ", next_start)
            if aligned != -1 and aligned < end:
                next_start = aligned + 1
        start = next_start

    return chunks


def chunk_document(
    text: str,
    filename: str,
    source_path: str | None = None,
    doc_id: str | None = None,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> ParsedDocument:
    """Parse and deterministically chunk a Markdown, TXT, or PDF-extracted document."""
    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        raise ValueError("Document text cannot be empty.")

    content_hash = sha256_text(normalized)
    title, resolved_doc_id = _extract_title_and_doc_id(normalized, filename, explicit_doc_id=doc_id)
    sections = _split_markdown_sections(normalized)
    if not sections:
        sections = [("Section 1", normalized)]

    chunk_drafts: list[ChunkDraft] = []
    chunk_index = 0
    for section_label, section_body in sections:
        # Keep coherent single-section chunks together unless they exceed chunk_size + small buffer
        windows = _window_text(section_body, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for window in windows:
            chunk_index += 1
            c_hash = sha256_text(f"{resolved_doc_id}|{section_label}|{window}")
            chunk_id = f"{resolved_doc_id}::c{chunk_index:03d}"
            chunk_drafts.append(
                ChunkDraft(
                    chunk_id=chunk_id,
                    doc_id=resolved_doc_id,
                    title=title,
                    section=section_label,
                    chunk_index=chunk_index,
                    content=window,
                    content_hash=c_hash,
                )
            )

    return ParsedDocument(
        doc_id=resolved_doc_id,
        title=title,
        source_path=source_path or filename,
        content_hash=content_hash,
        chunks=chunk_drafts,
    )
