from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod

import httpx
import numpy as np

from app.rag.bm25 import STOPWORDS, simple_stem, tokenize

# Clean semantic concept clusters for deterministic local dense embeddings.
# Each tuple maps semantically related terms/phrases onto shared dense dimensions
# so local vector retrieval handles genuine paraphrasing without external API calls.
SEMANTIC_CONCEPTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("breach_leak", ("breach", "leak", "leaked", "compromise", "exposed", "exposure", "intrusion", "cyber", "unauthorized", "disclosure")),
    ("breach_mandatory_trigger", ("mandatory", "trigger", "serious", "harm", "sensitive", "identity fraud", "seventy-two", "72-hour", "concealment", "how soon", "how quickly")),
    ("breach_required_contents", ("four", "elements", "required contents", "nature of the breach", "follow-up", "full incident report", "five")),
    ("privacy_regulator", ("npc", "privacy", "commission", "regulator", "regulators", "authority", "dpa", "ra 10173", "10173")),
    ("notify_inform", ("notify", "notification", "inform", "report", "reporting", "tell", "telling", "alert", "alerting", "disclose")),
    ("data_subjects", ("subjects", "consumers", "individuals", "customers", "customer", "affected", "records")),
    ("delay_exemption", ("delay", "postpone", "postponement", "pause", "skip", "exempt", "exemption", "waive", "defer", "criminal", "investigation")),
    ("dpo_team", ("dpo", "protection officer", "response team", "liaison", "playbook", "drill", "simulation")),
    ("retention_archive", ("retain", "retention", "preserve", "preserved", "archive", "archived", "keep", "kept", "years", "cold", "frozen", "hot", "online")),
    ("forensic_evidence", ("forensic", "timelines", "chain-of-custody", "evidence", "investigation")),
    ("annual_register", ("annual", "annually", "register", "summary", "calendar year", "minor")),
    ("public_bidding", ("gppb", "bidding", "bid", "bids", "bidder", "bidders", "procurement", "bac", "ra 9184", "9184", "philgeps")),
    ("invitation_posting", ("invitation", "posted", "posting", "advertise", "philgeps", "bulletin")),
    ("pre_bid_conference", ("pre-bid", "prebid", "conference", "mandatory", "abc", "1,000,000", "clarification")),
    ("bid_security", ("bid security", "bid securing", "bsd", "disqualification", "2%", "5%", "preliminary")),
    ("bid_validity", ("validity", "valid", "120", "extend", "extension", "expiration", "forfeiting")),
    ("post_qualification", ("post-qualification", "verification", "lcb", "hrb", "twg", "45", "12")),
    ("award_contract", ("notice of award", "noa", "notice to proceed", "ntp", "signing", "contract", "winner", "winning", "contractor", "construction")),
    ("performance_security", ("performance security", "upfront", "deposit", "surety", "bond", "guarantee", "infrastructure", "public works", "goods", "consulting", "10%", "30%")),
    ("uptime_availability", ("uptime", "availability", "downtime", "sla", "99.95", "99.90", "99.50", "99.30", "tier", "enterprise", "dips")),
    ("service_credits", ("credit", "credits", "rebate", "discount", "refund", "invoice", "billing", "claim", "filing", "25%", "50%", "30")),
    ("incident_severity", ("sev-1", "sev-2", "sev-3", "severity", "critical", "outage", "response", "updates", "intervals", "war-room")),
    ("rca_postmortem", ("rca", "root cause", "postmortem", "post-incident", "summary", "timeline", "business days")),
    ("disaster_recovery", ("rpo", "rto", "disaster", "recovery", "failover", "switchover", "regional", "multi-region", "replication", "backup", "backups", "loss", "lost", "transaction")),
    ("maintenance_window", ("maintenance", "patching", "sunday", "utc", "advance notice", "scheduled", "emergency")),
    ("sso_saml_mfa", ("saml", "sso", "oidc", "idp", "mfa", "webauthn", "fido2", "sha-256", "phishing", "idle")),
    ("employee_exit", ("departed", "departure", "departures", "offboarding", "offboarded", "resign", "resigning", "fired", "exit", "exits", "voluntary", "involuntary", "termination", "leaves")),
    ("scim_revocation", ("scim", "provisioning", "deprovisioning", "revoke", "revoked", "suspension", "sessions", "tokens", "logins", "workers", "staff", "employee")),
    ("rbac_access_review", ("rbac", "least privilege", "jit", "just-in-time", "quarterly", "access review", "uar", "entitlements")),
    ("encryption_kms", ("encrypt", "encryption", "tls", "tls 1.3", "aes-256-gcm", "aes", "kms", "rotate", "rotation", "transit", "rest", "algorithms", "keys")),
    ("audit_siem_logs", ("siem", "audit", "logging", "logs", "trail", "trails", "activity", "tamper-proof", "immutable", "append-only", "searchable", "search", "365", "hot", "frozen")),
    ("change_management", ("change management", "pull request", "peer", "code review", "sast", "separation of duties", "ci", "deploy")),
)


def _hash_bucket(key: str, num_buckets: int) -> tuple[int, float]:
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    bucket = val % num_buckets
    sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
    return bucket, sign


class Embedder(ABC):
    """Abstract interface for dense text embedding providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Name of the active embedding provider."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of output vectors."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of texts into unit-normalized dense vectors."""

    def embed_query(self, query: str) -> list[float]:
        """Encode a single query string."""
        return self.embed_texts([query])[0]


class LocalSemanticEmbedder(Embedder):
    """Deterministic local dense embedder combining char n-grams, word n-grams, and concept axes."""

    def __init__(self, dim: int = 384) -> None:
        if dim < 64:
            raise ValueError("Embedding dimension must be at least 64.")
        self._dim = dim
        self._char_dims = int(dim * 0.35)
        self._word_dims = int(dim * 0.25)
        self._concept_dims = dim - self._char_dims - self._word_dims
        self._word_offset = self._char_dims
        self._concept_offset = self._char_dims + self._word_dims

        # Precompute normalized concept token lookup for fast matching.
        self._concept_lookup: list[tuple[str, set[str], list[str]]] = []
        for concept_name, terms in SEMANTIC_CONCEPTS:
            single_terms: set[str] = set()
            phrase_terms: list[str] = []
            for t in terms:
                clean = t.lower().strip()
                if " " in clean:
                    phrase_terms.append(clean)
                else:
                    single_terms.add(clean)
                    single_terms.add(simple_stem(clean))
            self._concept_lookup.append((concept_name, single_terms, phrase_terms))

    @property
    def provider_name(self) -> str:
        return "local-deterministic-384d"

    @property
    def dimension(self) -> int:
        return self._dim

    def extract_concepts(self, text: str) -> set[str]:
        """Identify active semantic concepts present in text (also useful for refusal calibration)."""
        lowered = text.lower()
        raw_tokens = set(tokenize(lowered, remove_stopwords=True, stem=False))
        stemmed_tokens = set(tokenize(lowered, remove_stopwords=True, stem=True))
        all_tokens = raw_tokens | stemmed_tokens

        active: set[str] = set()
        for concept_name, single_terms, phrase_terms in self._concept_lookup:
            if all_tokens & single_terms:
                active.add(concept_name)
                continue
            if any(phrase in lowered for phrase in phrase_terms):
                active.add(concept_name)
        return active

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self._dim, dtype=np.float32)
        lowered = re.sub(r"\s+", " ", text.lower()).strip()
        if not lowered:
            return vec.tolist()

        # 1. Character 3-grams and 4-grams (morphological robustness)
        raw_words = [w for w in re.findall(r"[a-z0-9]+", lowered) if w not in STOPWORDS and len(w) >= 3]
        for word in raw_words:
            padded = f"<{word}>"
            for n in (3, 4):
                for i in range(len(padded) - n + 1):
                    gram = padded[i : i + n]
                    b, sign = _hash_bucket(f"c:{gram}", self._char_dims)
                    vec[b] += sign * 0.55

        # 2. Stemmed word unigrams and bigrams
        stemmed = tokenize(lowered, remove_stopwords=True, stem=True)
        for tok in stemmed:
            b, sign = _hash_bucket(f"w:{tok}", self._word_dims)
            vec[self._word_offset + b] += sign * 1.15
        for i in range(len(stemmed) - 1):
            bigram = f"{stemmed[i]}_{stemmed[i + 1]}"
            b, sign = _hash_bucket(f"bg:{bigram}", self._word_dims)
            vec[self._word_offset + b] += sign * 1.35

        # 3. Semantic concept projection (weighted by concept specificity / hit count)
        raw_token_set = set(tokenize(lowered, remove_stopwords=True, stem=False))
        stemmed_set = set(stemmed)
        all_tokens = raw_token_set | stemmed_set
        for concept_name, single_terms, phrase_terms in self._concept_lookup:
            hits = len(all_tokens & single_terms)
            phrase_hits = sum(1 for phrase in phrase_terms if phrase in lowered)
            total_hits = hits + 2 * phrase_hits
            if total_hits > 0:
                weight = 2.4 * (1.0 + math.log1p(total_hits))
                # Project each concept across 3 deterministic orthogonal-ish axes
                for proj_idx in range(3):
                    b, sign = _hash_bucket(f"concept:{concept_name}:{proj_idx}", self._concept_dims)
                    vec[self._concept_offset + b] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.astype(float).tolist()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]


class OpenAIEmbedder(Embedder):
    """Live OpenAI Embeddings API adapter via httpx."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small", dim: int = 384) -> None:
        self._api_key = api_key
        self._model = model
        self._dim = dim

    @property
    def provider_name(self) -> str:
        return f"openai:{self._model}"

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = {
            "model": self._model,
            "input": texts,
            "dimensions": self._dim,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post("https://api.openai.com/v1/embeddings", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()["data"]
        ordered = sorted(data, key=lambda item: item["index"])
        vectors: list[list[float]] = []
        for item in ordered:
            arr = np.asarray(item["embedding"], dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0.0:
                arr /= norm
            vectors.append(arr.astype(float).tolist())
        return vectors


def create_embedder(
    provider: str,
    dim: int = 384,
    openai_api_key: str = "",
    openai_model: str = "text-embedding-3-small",
) -> Embedder:
    """Instantiate either OpenAI or deterministic local embedder."""
    if provider == "openai" and openai_api_key.strip():
        return OpenAIEmbedder(api_key=openai_api_key, model=openai_model, dim=dim)
    return LocalSemanticEmbedder(dim=dim)
