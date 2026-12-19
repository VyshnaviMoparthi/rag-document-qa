# docqa — grounded document Q&A

[![CI](https://github.com/VyshnaviMoparthi/rag-document-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/VyshnaviMoparthi/rag-document-qa/actions/workflows/ci.yml)
[![CodeQL](https://github.com/VyshnaviMoparthi/rag-document-qa/actions/workflows/codeql.yml/badge.svg)](https://github.com/VyshnaviMoparthi/rag-document-qa/actions/workflows/codeql.yml)

A production-style **retrieval-augmented generation (RAG)** service. Upload documents, ask
questions in plain English, and get short answers where **every sentence cites its source**.
If the documents don't contain the answer, it says so instead of guessing.

```text
$ docqa ask "How long is paid parental leave?"
Employees with at least 12 months of service get 12 weeks of paid parental leave
after the birth or adoption of a child. [1]
  [1] Time Off Policy › Parental leave

$ docqa ask "What's the capital of France?"
I don't know based on the provided documents.
```

It runs **fully offline with zero setup** (built-in embedder + extractive answerer), and
switches to any OpenAI-compatible model with two environment variables.

## Highlights

- **Hybrid retrieval**: dense vectors + BM25 keyword search, merged with Reciprocal Rank
  Fusion, then diversified with Maximal Marginal Relevance.
- **Structure-aware chunking**: splits at headings first, then packs whole sentences with
  overlap, so chunks never mix topics or cut a fact in half.
- **Grounded answers**: a relevance gate refuses out-of-scope questions, answers without
  citations are rejected, and citations pointing at passages that don't exist are stripped.
- **Prompt-injection defence**: chunks that look like injected instructions are flagged at
  ingest and never reach the model; the prompt also treats context as untrusted data.
- **Evaluation as a CI quality gate**: hit rate, MRR, answer keyword coverage, citation
  precision and refusal accuracy are measured on every push, and the build fails if they drop.
- **Production basics**: atomic index persistence, embedder-mismatch detection, idempotent
  ingest, API keys, request ids, JSON logs, Prometheus metrics, retries with backoff, Docker.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
      F[".md / .txt / .pdf"] --> L[Loader] --> C[Chunker<br/>headings → sentences]
      C --> G1[Injection<br/>screen]
      G1 --> E1[Embedder]
      E1 --> VI[(Vector index)]
      G1 --> BI[(BM25 index)]
    end
    subgraph Query
      Q[Question] --> E2[Embedder]
      E2 --> VI
      Q --> BI
      VI --> RRF[RRF fusion]
      BI --> RRF
      RRF --> MMR[MMR<br/>diversify]
      MMR --> GATE{Relevance gate<br/>+ drop flagged}
      GATE -- no --> NO[I don't know]
      GATE -- yes --> GEN[Generator]
      GEN --> CHK{Citations<br/>valid?}
      CHK -- no --> NO
      CHK -- yes --> A[Answer + citations]
    end
```

| Layer | Module | Notes |
| --- | --- | --- |
| Loading | `ingestion/loaders.py` | Markdown, text, PDF (pypdf). Title from first `#` heading or filename |
| Chunking | `ingestion/chunking.py` | Section split → sentence packing → overlap → hard split for huge sentences |
| Embeddings | `embeddings/` | `HashingEmbedder` (offline, deterministic) or `OpenAIEmbedder` (batched, retries) |
| Indexes | `index/` | Exact cosine search on a numpy matrix; BM25 with deletes |
| Store | `store.py` | Keeps docs, chunks and both indexes in sync under one lock; atomic saves |
| Retrieval | `retrieval.py` | Dense + BM25 → RRF → MMR |
| Generation | `generation/` | `ExtractiveGenerator` (offline, can't hallucinate) or `OpenAIGenerator` |
| Pipeline | `service.py` | Gate → generate → verify citations; per-step timings |
| Evaluation | `evaluation.py` | Metrics + thresholds used by CI |
| Interfaces | `api/app.py`, `cli.py` | FastAPI service and a CLI |

Every model dependency sits behind a small `Protocol` (`Embedder`, `Generator`), so swapping
in FAISS, pgvector, a reranker, or another LLM provider touches one module.

## Design decisions

- **Why hybrid search?** Dense vectors handle paraphrases; BM25 nails exact terms like
  policy names, codes and numbers. RRF fuses ranked lists without calibrating scores that
  live on different scales.
- **Why MMR?** The top results for a question are often near-duplicates. MMR keeps them
  relevant while covering more distinct facts, so the context window is used well.
- **Why refuse?** A wrong answer with a citation is worse than no answer. The relevance
  gate, the "distinctive term" check in the extractive answerer, and citation verification
  all exist to make "I don't know" the default when evidence is weak.
- **Why exact vector search?** Under a few hundred thousand chunks, a single matrix-vector
  product is fast and has perfect recall. The index class is the seam for ANN later.
- **Why the index stores the embedder name?** Mixing vectors from two models silently
  ruins retrieval. Loading an index built by a different embedder fails loudly instead.

## Evaluation

`data/eval/questions.jsonl` holds 20 cases: 17 answerable questions across 5 policy
documents and 3 out-of-scope questions that must be refused. Results with the offline
defaults (`hashing` + `extractive`):

| Metric | Score | CI gate |
| --- | --- | --- |
| Hit rate (right doc in top-k) | 1.00 | ≥ 0.95 |
| MRR | 1.00 | ≥ 0.90 |
| Answer keyword coverage | 1.00 | ≥ 0.90 |
| Citation precision | 0.97 | ≥ 0.90 |
| Refusal accuracy | 1.00 | ≥ 0.95 |

```bash
make eval    # or: docqa eval data/eval/questions.jsonl --corpus data/corpus --verbose
```

The sample corpus (`data/corpus`) describes a fictional company, Northwind Freight.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

docqa ingest data/corpus
docqa ask "When do I need a team lift?"
docqa serve            # http://127.0.0.1:8000/docs
```

With Docker:

```bash
docker compose up --build
curl -F "file=@data/corpus/shipping-policy.md" localhost:8000/v1/documents/upload
curl -s localhost:8000/v1/query -H 'content-type: application/json' \
  -d '{"question": "Which countries do you ship to?"}'
```

### Use an LLM

```bash
export OPENAI_API_KEY=sk-...
export DOCQA_EMBEDDER=openai     # semantic embeddings
export DOCQA_GENERATOR=openai    # fluent, cited answers
# Any OpenAI-compatible server works, e.g. a local Ollama:
export DOCQA_OPENAI_BASE_URL=http://localhost:11434/v1
```

Changing the embedder needs a re-ingest; the service tells you if you forget.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/v1/query` | `{"question": "...", "top_k": 4}` → answer, citations, sources, timings |
| POST | `/v1/documents` | Add a document as JSON `{title, text, source?, metadata?}` |
| POST | `/v1/documents/upload` | Upload a `.md`, `.txt` or `.pdf` file |
| GET | `/v1/documents` | List documents |
| GET / DELETE | `/v1/documents/{id}` | Get or delete one document |
| GET | `/health`, `/ready`, `/metrics` | Liveness, readiness, Prometheus metrics |

Re-uploading identical content returns the existing document (`200`, `created: false`).
Set `DOCQA_API_KEYS=key1,key2` to require an `X-API-Key` header. Every setting is in
[`.env.example`](.env.example).

## Development

```bash
make check   # ruff + mypy --strict + pytest + eval quality gate
```

```
src/docqa/
  api/            FastAPI app
  embeddings/     Embedder protocol, hashing + OpenAI embedders
  generation/     Generator protocol, extractive + OpenAI generators, prompts
  index/          vector index, BM25
  ingestion/      loaders, chunking
  cli.py          ingest / ask / eval / serve
  config.py       settings from DOCQA_* env vars
  evaluation.py   metrics and quality gates
  guardrails.py   prompt-injection screening
  retrieval.py    hybrid retrieval (RRF + MMR)
  service.py      the RAG pipeline
  store.py        documents, chunks, indexes, persistence
data/corpus       sample documents
data/eval         evaluation set
tests/            unit, integration and API tests
```

## Limitations and next steps

This is a portfolio project, not something running in production. It hasn't had real users or real load.

- The eval set is small (20 questions) and I wrote it myself against a fictional company's documents, so the
  perfect scores above mostly show the pipeline works. They don't show how it does on someone else's documents.
- The offline `HashingEmbedder` is lexical, so it misses pure synonyms (asking about
  "vacation" when the document says "paid time off"). Use `DOCQA_EMBEDDER=openai` for
  semantic search.
- The index lives in memory and on local disk, which suits one replica. For more, move it
  to pgvector or a vector database behind the same store interface.
- Next: a cross-encoder reranker stage, streaming answers, and per-tenant indexes.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch, pull request and release workflow.

## License

MIT
