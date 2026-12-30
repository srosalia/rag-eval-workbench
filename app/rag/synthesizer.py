from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import httpx

from app.rag.bm25 import tokenize
from app.schemas import Citation, CitationAttempt, CitationAudit, EvidenceChunk, RetrievalMethod, TokenUsage

# Published reference list pricing (USD per 1M tokens) for cost projection
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "claude-sonnet-4-5": (3.00, 15.00),
    "gpt-4o-mini": (0.15, 0.60),
}

# Common uppercase abbreviations that are generic rather than external regulatory frameworks.
_SAFE_GENERIC_ACRONYMS: frozenset[str] = frozenset(
    {
        "AM",
        "PM",
        "OK",
        "VS",
        "OR",
        "AND",
        "THE",
        "FOR",
        "NOT",
        "FAQ",
        "ID",
        "IT",
        "HR",
        "UI",
        "API",
        "URL",
        "PDF",
        "TXT",
        "CSV",
        "JSON",
        "SQL",
        "HTTP",
        "HTTPS",
        "UTC",
        "QA",
        "AI",
    }
)

# Known regulatory frameworks, legal regimes, and external jurisdictions checked case-insensitively.
# Because grounding checks whether the matched term appears in the retrieved evidence, uploading a
# policy covering any of these frameworks automatically allows grounded answers for it.
_TRACKED_FRAMEWORKS_AND_JURISDICTIONS: tuple[str, ...] = (
    "hipaa",
    "hitech",
    "business associate agreement",
    "gdpr",
    "ccpa",
    "cpra",
    "pci-dss",
    "pci dss",
    "iso 27001",
    "iso27001",
    "iso 9001",
    "ferpa",
    "osha",
    "pipeda",
    "lgpd",
    "fedramp",
    "nist",
    "glba",
    "sarbanes-oxley",
    "fisma",
    "finra",
    "pdpa",
    "dpdp",
    "medicare",
    "medicaid",
    "california",
    "spain",
    "united states",
    "united kingdom",
    "european union",
    "germany",
    "france",
    "canada",
    "australia",
    "singapore",
    "japan",
    "texas",
    "new york",
)

_UPPERCASE_ACRONYM_RE = re.compile(r"\b([A-Z]{2,}(?:-[A-Z0-9]+)*)\b")


def find_ungrounded_frameworks(question: str, evidence_text: str) -> list[str]:
    """Return regulatory frameworks, uppercase acronyms, or jurisdictions asked about but absent from evidence."""
    evidence_lower = evidence_text.lower()
    question_lower = question.lower()
    missing: list[str] = []
    seen_lower: set[str] = set()

    # 1. Check uppercase acronyms and regulatory codes (e.g., HIPAA, GDPR, CCPA, PCI-DSS, US, UK, EU, BAA)
    for match in _UPPERCASE_ACRONYM_RE.findall(question):
        if match in _SAFE_GENERIC_ACRONYMS:
            continue
        key = match.lower()
        if key in seen_lower:
            continue
        pattern = r"\b" + re.escape(key) + r"\b"
        if not re.search(pattern, evidence_lower):
            seen_lower.add(key)
            missing.append(match)

    # 2. Check known regulatory frameworks and external jurisdictions case-insensitively
    for phrase in _TRACKED_FRAMEWORKS_AND_JURISDICTIONS:
        if phrase in seen_lower:
            continue
        pattern = r"\b" + re.escape(phrase) + r"\b"
        if re.search(pattern, question_lower) and not re.search(pattern, evidence_lower):
            seen_lower.add(phrase)
            missing.append(phrase.upper() if len(phrase) <= 5 and " " not in phrase else phrase.title())

    return missing


@dataclass(frozen=True)
class SynthesisResult:
    """Output of the grounded synthesizer + refusal guard."""

    answer: str
    grounded: bool
    refused: bool
    refusal_reason: str | None
    citations: list[Citation]
    tokens: TokenUsage
    estimated_cost_usd: float
    llm_provider: str
    citation_audit: CitationAudit = field(default_factory=CitationAudit)


def audit_citations(answer: str, evidence: list[EvidenceChunk]) -> CitationAudit:
    """Count bracket attempts before any inference or appended source changes the answer."""
    audit = CitationAudit()
    for match in re.finditer(r"\[[^\[\]\n]*\]?", answer):
        tag = match.group()
        if not re.fullmatch(r"\[[^·\[\]]+ · [^·\[\]]+\]", tag):
            audit.attempts.append(CitationAttempt(tag=tag, status="malformed"))
            continue
        ids = {e.chunk_id for e in evidence if tag == f"[{e.doc_id} · {e.section}]"}
        if len(ids) == 1:
            audit.attempts.append(CitationAttempt(tag=tag, status="valid", chunk_id=ids.pop()))
        else:
            audit.attempts.append(CitationAttempt(
                tag=tag, status="ambiguous" if ids else "unknown"
            ))
    return audit


def estimate_tokens(text: str) -> int:
    """Deterministic word/subword token approximation (~1.3 tokens per word)."""
    words = len(re.findall(r"\S+", text))
    return max(1, int(math.ceil(words * 1.32))) if words else 0


def calculate_model_cost_usd(tokens: TokenUsage, pricing_key: str) -> float:
    """Compute projected USD cost for a single query under a reference LLM pricing tier."""
    in_price, out_price = MODEL_PRICING_PER_1M[pricing_key]
    cost = (tokens.prompt_tokens / 1_000_000.0) * in_price + (
        tokens.completion_tokens / 1_000_000.0
    ) * out_price
    return round(cost, 6)


def _split_sentences(text: str) -> list[str]:
    """Split chunk text into clean sentences without breaking decimal numbers or Sec. abbreviations."""
    protected = re.sub(r"\b(Sec|No|Art|Inc|Ltd|v\d)\.", r"\1<DOT>", text)
    raw = re.split(r"(?<=[.!?])\s+", protected.strip())
    return [s.replace("<DOT>", ".").strip() for s in raw if s.strip()]


def _make_excerpt(content: str, max_chars: int = 220) -> str:
    clean = re.sub(r"\s+", " ", content).strip()
    if len(clean) <= max_chars:
        return clean
    cutoff = clean.rfind(" ", 0, max_chars)
    return (clean[: cutoff if cutoff > 80 else max_chars]).rstrip(".,;:") + "..."


def _build_system_prompt() -> str:
    return (
        "You are a compliance research assistant. Answer using ONLY the provided evidence chunks. "
        "Write in Simplified Technical English: short active sentences and plain words. "
        "Cite every factual claim inline using the exact bracket format [doc_id · section]. "
        "If the evidence does not directly answer the question, reply with: "
        "'Insufficient evidence in the indexed documents to answer this question.'"
    )


def _build_user_prompt(question: str, evidence: list[EvidenceChunk]) -> str:
    context_blocks = [
        f"[{chunk.doc_id} · {chunk.section}] ({chunk.title})\n{chunk.content}"
        for chunk in evidence
    ]
    context = "\n\n".join(context_blocks)
    return f"Question:\n{question}\n\nEvidence:\n{context}\n\nGrounded Answer:"


class GroundedSynthesizer:
    """Grounded answer synthesizer with deterministic mock mode, live LLM adapters, and refusal guard."""

    def __init__(
        self,
        llm_provider: str = "mock",
        anthropic_api_key: str = "",
        anthropic_model: str = "claude-sonnet-4-5-20250929",
        openai_api_key: str = "",
        openai_model: str = "gpt-4o-mini",
        refusal_threshold: float = 0.22,
    ) -> None:
        self._requested_provider = llm_provider
        self._anthropic_api_key = anthropic_api_key
        self._anthropic_model = anthropic_model
        self._openai_api_key = openai_api_key
        self._openai_model = openai_model
        self._refusal_threshold = refusal_threshold

    @property
    def active_provider(self) -> str:
        if self._requested_provider == "anthropic" and self._anthropic_api_key.strip():
            return f"anthropic:{self._anthropic_model}"
        if self._requested_provider == "openai" and self._openai_api_key.strip():
            return f"openai:{self._openai_model}"
        return "mock-deterministic"

    def _should_refuse(
        self,
        question: str,
        evidence: list[EvidenceChunk],
        retrieval_method: RetrievalMethod,
    ) -> tuple[bool, str | None]:
        if not evidence:
            return True, "No indexed chunks matched the question."

        top = evidence[0]
        top_evidence_text = f"{top.title} {top.section} {top.content}"
        missing_frameworks = find_ungrounded_frameworks(question, top_evidence_text)
        if missing_frameworks:
            listed = ", ".join(missing_frameworks[:4])
            return (
                True,
                (
                    f"Question references external framework or entity ({listed}) "
                    "not found in the top retrieved policy evidence."
                ),
            )

        if retrieval_method == "bm25" and top.bm25_score <= 0.0:
            return True, "BM25 found no lexical overlap with the indexed documents."

        if top.support_score < self._refusal_threshold:
            return (
                True,
                (
                    f"Top evidence support score ({top.support_score:.2f}) is below "
                    f"the refusal threshold ({self._refusal_threshold:.2f})."
                ),
            )
        return False, None

    def _select_citing_chunks(self, evidence: list[EvidenceChunk]) -> list[EvidenceChunk]:
        """Keep the top chunk and any secondary chunks that remain strongly relevant."""
        if not evidence:
            return []
        top = evidence[0]
        selected = [top]
        for chunk in evidence[1:]:
            if chunk.support_score >= max(self._refusal_threshold, top.support_score * 0.72):
                selected.append(chunk)
        return selected[:2]

    def _synthesize_mock(
        self,
        question: str,
        selected_chunks: list[EvidenceChunk],
        prompt_text: str,
    ) -> tuple[str, TokenUsage]:
        """Deterministic extractive synthesis that quotes/summarizes only verified evidence sentences."""
        q_tokens = set(tokenize(question, remove_stopwords=True, stem=True))
        primary = selected_chunks[0]
        sentences = _split_sentences(primary.content)

        # Skip pure heading-echo first sentence if body sentences exist
        candidate_sentences = sentences[1:] if len(sentences) > 1 else sentences
        scored: list[tuple[float, int, str]] = []
        for idx, sentence in enumerate(candidate_sentences):
            s_tokens = set(tokenize(sentence, remove_stopwords=True, stem=True))
            overlap = len(q_tokens & s_tokens)
            # Small bonus for concrete numbers/thresholds in compliance policies
            has_metric = 0.5 if re.search(r"\b\d+(?:[.,]\d+)?%?", sentence) else 0.0
            scored.append((overlap + has_metric, -idx, sentence))

        scored.sort(reverse=True)
        chosen_indices = sorted(-item[1] for item in scored[:2])
        chosen_sentences = [candidate_sentences[i] for i in chosen_indices]
        primary_body = " ".join(chosen_sentences).strip()
        primary_tag = f"[{primary.doc_id} · {primary.section}]"

        answer_parts = [f"{primary_body} {primary_tag}"]

        if len(selected_chunks) > 1:
            secondary = selected_chunks[1]
            sec_sentences = _split_sentences(secondary.content)
            sec_body = sec_sentences[1] if len(sec_sentences) > 1 else sec_sentences[0]
            sec_tag = f"[{secondary.doc_id} · {secondary.section}]"
            answer_parts.append(f"Related guidance: {sec_body} {sec_tag}")

        answer = " ".join(answer_parts).strip()
        prompt_tokens = estimate_tokens(prompt_text)
        completion_tokens = estimate_tokens(answer)
        tokens = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        return answer, tokens

    def _synthesize_anthropic(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, TokenUsage, float]:
        headers = {
            "x-api-key": self._anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": self._anthropic_model,
            "max_tokens": 450,
            "temperature": 0.0,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        with httpx.Client(timeout=40.0) as client:
            resp = client.post("https://api.anthropic.com/v1/messages", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        text_blocks = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        answer = "\n".join(text_blocks).strip()
        usage = data.get("usage", {})
        in_tok = int(usage.get("input_tokens", estimate_tokens(system_prompt + user_prompt)))
        out_tok = int(usage.get("output_tokens", estimate_tokens(answer)))
        tokens = TokenUsage(
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            total_tokens=in_tok + out_tok,
        )
        cost = calculate_model_cost_usd(tokens, "claude-sonnet-4-5")
        return answer, tokens, cost

    def _synthesize_openai(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, TokenUsage, float]:
        headers = {
            "Authorization": f"Bearer {self._openai_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._openai_model,
            "temperature": 0.0,
            "max_tokens": 450,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=40.0) as client:
            resp = client.post("https://api.openai.com/v1/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        answer = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", estimate_tokens(system_prompt + user_prompt)))
        out_tok = int(usage.get("completion_tokens", estimate_tokens(answer)))
        tokens = TokenUsage(
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            total_tokens=in_tok + out_tok,
        )
        cost = calculate_model_cost_usd(tokens, "gpt-4o-mini")
        return answer, tokens, cost

    def synthesize(
        self,
        question: str,
        evidence: list[EvidenceChunk],
        retrieval_method: RetrievalMethod,
    ) -> SynthesisResult:
        """Apply refusal guard, generate a grounded answer, and verify source citations."""
        refused, reason = self._should_refuse(question, evidence, retrieval_method)
        if refused:
            refusal_answer = (
                "I cannot answer this question from the indexed compliance documents. "
                "No retrieved section meets the evidence threshold. "
                "Upload a relevant policy document or rephrase your question."
            )
            p_tokens = estimate_tokens(question)
            c_tokens = estimate_tokens(refusal_answer)
            return SynthesisResult(
                answer=refusal_answer,
                grounded=False,
                refused=True,
                refusal_reason=reason,
                citations=[],
                tokens=TokenUsage(
                    prompt_tokens=p_tokens,
                    completion_tokens=c_tokens,
                    total_tokens=p_tokens + c_tokens,
                ),
                estimated_cost_usd=0.0,
                llm_provider=self.active_provider,
            )

        selected = self._select_citing_chunks(evidence)
        system_prompt = _build_system_prompt()
        user_prompt = _build_user_prompt(question, evidence)
        full_prompt = f"{system_prompt}\n\n{user_prompt}"

        provider = self.active_provider
        cost_usd = 0.0
        if provider.startswith("anthropic:"):
            answer, tokens, cost_usd = self._synthesize_anthropic(system_prompt, user_prompt)
        elif provider.startswith("openai:"):
            answer, tokens, cost_usd = self._synthesize_openai(system_prompt, user_prompt)
        else:
            answer, tokens = self._synthesize_mock(question, selected, full_prompt)
            cost_usd = 0.0

        audit = audit_citations(answer, evidence)
        # Keep legacy section matching separate from exact raw tag validation.
        cited_chunks: list[EvidenceChunk] = []
        for chunk in evidence:
            expected_tag = f"[{chunk.doc_id} · {chunk.section}]"
            if expected_tag in answer or chunk.section in answer:
                cited_chunks.append(chunk)
                if expected_tag not in answer:
                    audit.inferred_chunk_ids.append(chunk.chunk_id)

        if not cited_chunks and selected:
            # Preserve the existing refusal and attachment paths.
            if "insufficient evidence" in answer.lower():
                return SynthesisResult(
                    answer=answer,
                    grounded=False,
                    refused=True,
                    citation_audit=audit,
                    refusal_reason="Model declined to answer due to insufficient evidence.",
                    citations=[],
                    tokens=tokens,
                    estimated_cost_usd=cost_usd,
                    llm_provider=provider,
                )
            audit.appended_chunk_id = selected[0].chunk_id
            cited_chunks = [selected[0]]
            answer = f"{answer} [{selected[0].doc_id} · {selected[0].section}]"

        citations = [
            Citation(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                title=chunk.title,
                section=chunk.section,
                score=chunk.final_score,
                excerpt=_make_excerpt(chunk.content),
            )
            for chunk in cited_chunks
        ]

        return SynthesisResult(
            answer=answer,
            grounded=len(citations) > 0,
            refused=False,
            refusal_reason=None,
            citations=citations,
            citation_audit=audit,
            tokens=tokens,
            estimated_cost_usd=cost_usd,
            llm_provider=provider,
        )
