# RAG Eval Workbench

`rag-eval-workbench` is a Hybrid-RAG retrieval service and offline evaluation harness for compliance and policy documents. It compares four retrieval strategies (`bm25`, `vector`, `hybrid`, and `hybrid_rerank`), attaches verifiable `[doc_id · section]` citations to every grounded answer, and refuses out-of-scope questions when retrieved evidence is too weak.

> **Honest Mode Notice:** By default, the app runs in **local deterministic mode** (`LLM_PROVIDER=mock`, `EMBEDDING_PROVIDER=local`, `DATABASE_URL=sqlite:///./data/rag_workbench.db`). You do not need an API key or Docker to run the web UI, `pytest`, or the 22-question benchmark. Set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` and PostgreSQL `DATABASE_URL` to switch to live LLM synthesis, OpenAI embeddings, and `pgvector`.

## Architecture

```mermaid
flowchart LR
    U["User or Eval Harness"] --> API["FastAPI Service (app/main.py)"]
    DOC["Policy Docs (.md / .txt / .pdf)"] --> ING["Chunker & SHA-256 Dedup"]
    ING --> EMB["Embedder (Local 384d or OpenAI)"]
    EMB --> DB["Dual Vector Store (SQLite or Postgres pgvector)"]
    API --> BM25["Okapi BM25 Sparse Retriever"]
    API --> DB
    BM25 --> RRF["Reciprocal Rank Fusion (k=60)"]
    DB --> RRF
    RRF --> RR["Cross-Feature Reranker"]
    RR --> GUARD["Refusal Guard (Support Threshold)"]
    GUARD -->|"Below threshold"| REF["Refusal Response (No Citations)"]
    GUARD -->|"Supported"| SYN["Grounded Synthesizer (Mock / Claude / OpenAI)"]
    SYN --> OUT["Strict Pydantic v2 RAGQueryResponse"]
```

## Measured 4-Method Benchmark (Local Deterministic Mode)

Results below come directly from running `PYTHONPATH=. python eval/run_rag_eval.py` on the 22-question golden dataset (`data/eval_golden.jsonl`: 15 answerable compliance questions and 7 unanswerable traps, including domain-adjacent HIPAA and California CCPA questions).

- **Execution Mode:** `llm=mock-deterministic`, `embeddings=local-deterministic-384d`, `storage=sqlite`
- **Cost Projections:** Computed from real measured prompt and completion token counts using published list rates for Claude Sonnet 4.5 (`$3.00` / 1M input, `$15.00` / 1M output) and GPT-4o-mini (`$0.15` / 1M input, `$0.60` / 1M output). Local mock runtime cost is `$0.00`.

| Method | Recall@3 | MRR@3 | Grounding | Refusal | p50 (ms) | p95 (ms) | Claude / 100q | GPT-4o-mini / 100q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 93.3% | 0.811 | 93.3% | 100.0% | 7.50 | 8.48 | `$0.2459` | `$0.0109` |
| `vector` | 100.0% | 0.933 | 100.0% | 100.0% | 7.23 | 8.15 | `$0.2613` | `$0.0116` |
| `hybrid` | 100.0% | 0.900 | 100.0% | 100.0% | 7.17 | 8.10 | `$0.2666` | `$0.0118` |
| `hybrid_rerank` | **100.0%** | **0.967** | **100.0%** | **100.0%** | 7.49 | 8.52 | `$0.2718` | `$0.0121` |

### Why Hybrid + Rerank Wins

1. **Sparse `bm25` misses paraphrases.** When a user asks about "offboarded workers losing logins after resigning versus being fired," pure BM25 misses `SOC2-CC6.2` because the policy text uses "voluntary departures" and "SCIM deprovisioning."
2. **Dense `vector` recovers paraphrases but can tie on sibling clauses.** Vector search reaches 100% Recall@3, yet places `NPC-16-03 Sec. 17` ahead of `Sec. 11` and `GPPB-IRR Sec. 37` ahead of `Sec. 39`.
3. **Hybrid RRF + Cross-Feature Reranker pushes the exact section to rank #1.** Fusing BM25 and dense ranks (`k=60`) preserves 100% Recall@3, and the reranker scores section-heading alignment, exact phrases, policy codes, and concept coverage to lift MRR@3 to **0.967** while keeping **100%** refusal accuracy on all 7 out-of-scope and domain-adjacent traps.

## Seeded Compliance Corpus (`data/corpus/`)

Every answer cites verifiable `[doc_id · section]` tags from four domain-authentic policy documents:

| Document ID | Title | Key Covered Rules |
| :--- | :--- | :--- |
| `npc_breach_rules` | Philippine Data Privacy Act & NPC Circular 16-03 | 72-hour mandatory breach notification, 4 required elements, delay grounds, DPO team, annual incident register, 5-year retention |
| `gppb_public_bidding` | RA 9184 & GPPB Revised IRR Public Bidding Rules | 7-day PhilGEPS posting, Pre-Bid Conference threshold & 12-day rule, Bid Security (BSD / 2% / 5%), 120-day validity, post-qualification, Performance Security (5% / 10% / 30%) |
| `enterprise_saas_sla` | Enterprise SaaS SLA & Incident Response Policy | 99.95% / 99.90% / 99.50% uptime tiers, service credit schedule & 30-day claim window, SEV-1/2/3 response SLAs, 5-day RCA, 15m RPO / 4h RTO, maintenance notice |
| `soc2_saml_controls` | SOC 2 Type II Security Controls & SAML/SCIM Policy | SAML 2.0 SHA-256 + WebAuthn MFA, SCIM 2.0 4-hour/15-minute deprovisioning, RBAC + quarterly UAR, TLS 1.3 & AES-256-GCM annual KMS rotation, 365d/7y immutable SIEM logs, change management |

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

Open `http://127.0.0.1:8000` in your browser to use **Search & Citations** and **Benchmark Comparison**.

### 2. Docker Compose Run (PostgreSQL 16 + `pgvector`)

```bash
docker compose up --build
```

Docker Compose initializes PostgreSQL with [`db/init_pgvector.sql`](db/init_pgvector.sql), creating an HNSW vector index (`vector_cosine_ops`) and a generated `tsvector` GIN index on `chunks`.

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

If an API key is blank, the app automatically falls back to deterministic local/mock mode instead of crashing.

## API Reference

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/health` | `GET` | Report active storage backend, LLM/embedding provider, document count, and chunk count |
| `/api/query` | `POST` | Run retrieval (`bm25`, `vector`, `hybrid`, `hybrid_rerank`), refusal guard, and grounded synthesis |
| `/api/documents` | `GET` | List all indexed documents with SHA-256 hashes and chunk counts |
| `/api/documents` | `POST` | Upload `.md`, `.txt`, or `.pdf`—or submit pasted policy text—with configurable chunking and SHA-256 deduplication |
| `/api/documents/{doc_id}` | `DELETE` | Remove an indexed document and its chunks from storage and rebuild the BM25 index |
| `/api/eval/latest` | `GET` | Fetch the latest saved 4-method benchmark JSON report |
| `/api/eval/run` | `POST` | Run the 22-question 4-method benchmark live and return metrics + per-question traces |

## Design Trade-Offs

- **Local deterministic embeddings vs neural embeddings:** The local 384-dim embedder combines character n-grams, word n-grams, and compliance concept projections so CI and offline demos run in milliseconds with zero network calls. For arbitrary open-domain corpora beyond policy/compliance text, switch `EMBEDDING_PROVIDER=openai` (or plug in a local sentence-transformer behind the `Embedder` interface).
- **SQLite + NumPy vs PostgreSQL + `pgvector`:** SQLite performs exact NumPy matrix cosine similarity, which is fast for thousands of chunks and removes setup friction for local testing. PostgreSQL + `pgvector` adds HNSW approximate nearest-neighbor indexing and `tsvector` GIN full-text search for production scale.
- **Extractive mock synthesis vs live LLM generation:** Mock synthesis strictly extracts relevant sentences from verified chunks so citations are deterministic and reproducible in CI. Live Anthropic Claude or OpenAI modes produce smoother multi-clause prose while preserving the same `[doc_id · section]` citation contract and refusal guard.
- **Strict refusal guard (support score + framework grounding):** Setting `REFUSAL_THRESHOLD=0.22` and verifying that named regulatory frameworks, acronyms, and external jurisdictions (such as `HIPAA`, `CCPA`, `GDPR`, `US`, or `California`) actually appear in the top retrieved evidence catches 100% of out-of-scope and domain-adjacent trap questions with 0% false refusals. Uploading a policy covering that framework automatically satisfies the grounding check.

## License

MIT License. See [LICENSE](LICENSE).
