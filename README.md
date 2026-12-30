# RAG Eval Workbench

[![CI](https://github.com/srosalia/rag-eval-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/srosalia/rag-eval-workbench/actions/workflows/ci.yml)

`rag-eval-workbench` compares four retrieval methods for policy documents (`bm25`, `vector`, `hybrid`, and `hybrid_rerank`). It returns answers with source references and uses a refusal guard when evidence is weak.

> **Honest Mode Notice:** By default, the app runs in **local deterministic mode** (`LLM_PROVIDER=mock`, `EMBEDDING_PROVIDER=local`, `DATABASE_URL=sqlite:///./data/rag_workbench.db`). You do not need an API key or Docker to run the UI, `pytest`, or the 22-question benchmark. Set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` and PostgreSQL `DATABASE_URL` to use live LLMs, OpenAI embeddings, and `pgvector`.

## Architecture

```mermaid
flowchart LR
    U["User or Eval Harness"] --> API["FastAPI Service (app/main.py)"]
    DOC["Policy Docs (.md / .txt / .pdf / Paste)"] --> ING["Chunker & SHA-256 Dedup"]
    ING --> EMB["Embedder (Local 384d or OpenAI)"]
    EMB --> DB["Dual Vector Store (SQLite or Postgres pgvector)"]
    API --> BM25["Okapi BM25 Sparse Retriever"]
    API --> DB
    BM25 --> RRF["Reciprocal Rank Fusion (k=60)"]
    DB --> RRF
    RRF --> RR["Cross-Feature Reranker"]
    RR --> GUARD["Refusal Guard<br/>(Support Threshold + Framework Check)"]
    GUARD -->|"Unsupported"| REF["Refusal Response (No Citations)"]
    GUARD -->|"Passes guard"| SYN["Answer Synthesizer (Mock / Claude / OpenAI)"]
    SYN --> OUT["Strict Pydantic v2 RAGQueryResponse"]
```

## Measured 4-Method Benchmark (Local Deterministic Mode)

The CLI pins mock synthesis and local embeddings even when live providers are configured. The Python benchmark requires `top_k=3`. The query API still accepts other depths.

These results come from running `PYTHONPATH=. python eval/run_rag_eval.py` on the 22-question golden set (`data/eval_golden.jsonl`). The set has 15 answerable policy questions and 7 unanswerable traps, including domain-adjacent HIPAA and CCPA questions.

- **Execution Mode:** `llm=mock-deterministic`, `embeddings=local-deterministic-384d`, `storage=sqlite`
- **Cost Projections:** Based on measured token counts and published list rates for Claude Sonnet 4.5 (`$3.00` / 1M input, `$15.00` / 1M output) and GPT-4o-mini (`$0.15` / 1M input, `$0.60` / 1M output). Local mock runtime cost is `$0.00`.

| Method | Recall@3 | MRR@3 | Retrieved-citation coverage (legacy) | Clean trap refusal | p50 (ms) | p95 (ms) | Claude / 100q | GPT-4o-mini / 100q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 93.3% | 0.811 | 93.3% | 100.0% | 7.50 | 8.48 | `$0.2459` | `$0.0109` |
| `vector` | 100.0% | 0.933 | 100.0% | 100.0% | 7.23 | 8.15 | `$0.2613` | `$0.0116` |
| `hybrid` | 100.0% | 0.900 | 100.0% | 100.0% | 7.17 | 8.10 | `$0.2666` | `$0.0118` |
| `hybrid_rerank` | **100.0%** | **0.967** | **100.0%** | **100.0%** | 7.49 | 8.52 | `$0.2718` | `$0.0121` |

### What the scores measure

- **Retrieval:** For each of the 15 answerable questions, Recall@3 counts a hit when the expected document and section appear in the top three. MRR@3 averages the reciprocal rank of the first match, with zero for a miss.
- **Retrieved-citation coverage (legacy):** The [evaluator](eval/run_rag_eval.py) counts an answerable case when the response is marked `grounded`, is not refused and has at least one citation, with every structured citation ID present in the retrieved chunks. The denominator is all 15 answerable questions. This is the `citation_grounding_rate` field labeled “Legacy coverage” in the UI.
- **Citation limits:** The [synthesizer](app/rag/synthesizer.py) can infer a citation from a section name or append a source tag when it finds no match. The score does not distinguish those paths from explicit citations or require a citation to the expected section. Claim-level factual support and live-model performance are unmeasured in this benchmark.
- **Refusals:** A clean refusal on one of the seven traps requires `refused=true`, `grounded=false` and no structured citations or raw attempts. Saved v1 reports checked only structured citations for this condition. False refusals are counted separately across the 15 answerable questions.

### Citation provenance in report v2

The query API and per-question traces expose `citation_audit`. The [parser](app/rag/synthesizer.py) records each opening square bracket in the original answer as an attempt, including repeats, malformed tags and ordinary bracketed text. It checks the exact `[doc_id · section]` string against retrieved chunks. Zero matches are unknown and multiple matching chunk IDs are ambiguous. Inferred section matches and automatically appended tags are tracked separately.

- **Raw presence** counts non-refused answerable responses with an attempt divided by all non-refused answerable responses. **Auto-added** uses that same denominator for responses with an appended tag.
- **Raw validity** counts attempts resolving to exactly one retrieved chunk divided by all attempts in those responses. A valid link can still accompany a false claim.
- In the offline hybrid-rerank run, 15/15 answers had raw tags, 20/20 attempts resolved uniquely and 0/15 answers needed automatic attachment. The mock synthesizer builds these tags from retrieved passages.
- Reports retain the legacy fields. Missing v2 metrics in saved v1 reports and empty denominators for new rates display as N/A. `claim_support` remains null.

### Retrieval results on this dataset

1. **`bm25` misses paraphrases.** It fails to find `SOC2-CC6.2` when a user asks about "workers losing logins after resigning." The policy uses "voluntary departures" and "SCIM deprovisioning."
2. **`vector` finds paraphrases but ties on sibling clauses.** It reaches 100% Recall@3. However, it ranks `NPC-16-03 Sec. 17` above `Sec. 11`, and `GPPB-IRR Sec. 37` above `Sec. 39`.
3. **Hybrid + rerank has the highest MRR@3 on this set.** Reranking raises MRR@3 from 0.900 to **0.967** while retaining 15/15 top-three hits. The pipeline cleanly refused 7/7 traps and refused 0/15 answerable questions.

## Seeded Compliance Corpus (`data/corpus/`)

The benchmark corpus contains four policy documents. The requested citation format is `[doc_id · section]`.

| Document ID | Title | Key Covered Rules |
| :--- | :--- | :--- |
| `npc_breach_rules` | Philippine Data Privacy Act & NPC Circular 16-03 | 72-hour breach notice, 4 required elements, delay grounds, DPO team, annual register, 5-year retention |
| `gppb_public_bidding` | RA 9184 & GPPB Revised IRR Public Bidding Rules | 7-day PhilGEPS posting, Pre-Bid rules, Bid Security (BSD / 2% / 5%), 120-day validity, post-qualification, Performance Security (5% / 10% / 30%) |
| `enterprise_saas_sla` | Enterprise SaaS SLA & Incident Response Policy | 99.95% / 99.90% / 99.50% uptime tiers, credits & 30-day claims, SEV-1/2/3 response SLAs, 5-day RCA, 15m RPO / 4h RTO |
| `soc2_saml_controls` | SOC 2 Type II Security Controls & SAML/SCIM Policy | SAML 2.0 + WebAuthn MFA, SCIM 2.0 4h/15m deprovisioning, RBAC + quarterly UAR, TLS 1.3 & AES-256-GCM rotation, 365d/7y SIEM logs |

## Quickstart

### 1. Local Zero-Key Run (SQLite + Deterministic Mode)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the full test suite
pytest -v

# Run the 22-question 4-method benchmark
PYTHONPATH=. python eval/run_rag_eval.py

# Start the FastAPI server and Web UI
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` to use **Search & Citations** and **Benchmark Comparison**.

### 2. Docker Compose Run (PostgreSQL 16 + `pgvector`)

```bash
docker compose up --build
```

Docker Compose loads [`db/init_pgvector.sql`](db/init_pgvector.sql). It creates an HNSW vector index (`vector_cosine_ops`) and a generated `tsvector` GIN index on `chunks`.

### 3. Live LLM & OpenAI Embeddings (Optional)

Copy `.env.example` to `.env` and add your keys:

```env
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...

# Or use OpenAI for both synthesis and embeddings:
# LLM_PROVIDER=openai
# EMBEDDING_PROVIDER=openai
# OPENAI_API_KEY=sk-...
```

If a key is blank, the app falls back to local deterministic/mock mode. It does not crash.

## API Reference

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/health` | `GET` | Show storage backend, LLM/embedding provider, doc count, and chunk count |
| `/api/query` | `POST` | Run search (`bm25`, `vector`, `hybrid`, `hybrid_rerank`), refusal guard, and answer synthesis |
| `/api/documents` | `GET` | List indexed docs with SHA-256 hashes and chunk counts |
| `/api/documents` | `POST` | Upload `.md`, `.txt`, or `.pdf`, or paste policy text, with SHA-256 dedup |
| `/api/documents/{doc_id}` | `DELETE` | Delete a doc and its chunks, then rebuild the BM25 index |
| `/api/eval/latest` | `GET` | Get the latest saved 4-method benchmark JSON report |
| `/api/eval/run` | `POST` | Run the 22-question benchmark with the configured providers and return metrics and traces |

## Design Decisions

- **Local embeddings vs. neural embeddings:** The local 384-dim embedder uses character n-grams, word n-grams, and compliance concepts. It runs offline in milliseconds for CI and demos. For broader topics, set `EMBEDDING_PROVIDER=openai` or plug in a local sentence-transformer.
- **SQLite + NumPy vs. PostgreSQL + `pgvector`:** SQLite runs exact NumPy cosine search. It needs zero setup for local tests. PostgreSQL + `pgvector` adds HNSW vector indexes and `tsvector` GIN full-text search for larger scale.
- **Mock synthesis and live LLMs:** Mock mode extracts sentences from retrieved chunks and adds source tags. The live prompts request `[doc_id · section]` citations. The table above reports mock synthesis only.
- **Refusal guard:** The guard checks the support threshold (`REFUSAL_THRESHOLD=0.22`) and looks for named frameworks in the retrieved evidence. Its results depend on the corpus and questions.

## License

MIT License. See [LICENSE](LICENSE).
