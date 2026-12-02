# Enterprise Document Retrieval & Context Validation System

An end-to-end Retrieval-Augmented Generation (RAG) system built with **FastAPI**, **Gradio**, **LangChain**, **FAISS**, **BM25**, **Cross-Encoder Reranking**, and **Groq (`openai/gpt-oss-20b`)**, engineered to answer enterprise policy questions with **page-level citations** while refusing unsupported queries.

## Architecture & Key Features

- **Two-Stage Hybrid Retrieval Pipeline:** Combines dense semantic search (**FAISS** with `all-MiniLM-L6-v2`) and sparse lexical search (**BM25**) via **Reciprocal Rank Fusion (RRF)**, followed by **Cross-Encoder reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Page-Level Citations & Structured Refusal Contract:** Preserves 1-indexed PDF page metadata during ingestion and returns structured citations (`file`, `page`, `snippet`, `rerank_score`) alongside an explicit `refused: true/false` flag when queries fall below similarity/rerank thresholds.
- **Secondary Groundedness Guardrail:** Validates generated responses against retrieved context chunks and enforces strict refusal rules (`"I could not find sufficient information..."`) on out-of-scope queries.
- **Per-Request Telemetry & Observability:** Logs structured JSONL metrics (`logs/telemetry.jsonl`) tracking `retrieval_ms`, `rerank_ms`, `llm_ms`, `total_ms`, `chunks_accepted`, and `refused` status per request, plus a `/health` readiness endpoint.
- **Automated LLM-as-a-Judge CI/CD Gate:** Runs a 25-case benchmark suite (`tests/test_rag_eval.py`) via **GitHub Actions** using `pytest` and an **LLM-as-a-Judge** faithfulness/correctness evaluator enforcing an **85%+** quality gate.

## Evaluation Benchmarks & Ablation Study

Evaluated across **25 ground-truth test cases** (`tests/eval_dataset.json`) spanning direct factual lookups, paraphrased policy questions, multi-clause nuance checks, and 10 unanswerable hallucination traps:

### Retrieval & Reranking Ablation

| Configuration | Pass Rate | Unanswerable Rejection | Avg Retrieval | Avg Rerank | Avg LLM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BM25 Only (Sparse)** | 40% (10/25) | 100% (10/10) | < 1 ms | 0 ms | 0 ms |
| **Dense Only (FAISS)** | 92% (23/25) | 100% (10/10) | 14 ms | 0 ms | 1,995 ms |
| **Hybrid (FAISS + BM25 via RRF)** | 92% (23/25) | 100% (10/10) | 14 ms | 0 ms | 3,226 ms |
| **Hybrid + Cross-Encoder Reranker** | **92% (23/25)** | **100% (10/10)** | **13 ms** | **192 ms** | **2,233 ms** |

### Prompt & Threshold Calibration

| Iteration | Changes Applied | Pass Rate | Unanswerable Rejection |
| :--- | :--- | :---: | :---: |
| **Baseline** | `MIN_COSINE_SIMILARITY = 0.35`, `k = 3`, uncached vector store | 76% (19/25) | 100% (10/10) |
| **Tuned** | Synonym-aware system prompt, calibrated threshold (`0.15`), hybrid RRF + Cross-Encoder, cached indexes | **92% (23/25)** | **100% (10/10)** |

## Known Failures & Limitations

- **Over-Conservative Refusals (`TC08`, `TC11` — 2/25 cases):** On 2 answerable edge cases where relevant policy clauses were retrieved, the strict grounding prompt caused the generator to abstain (`"I could not find sufficient information..."`) rather than synthesize across phrasing differences. Zero hallucinations (`faithfulness = 1` across all 25 cases) occurred.
- **Scanned PDFs:** Ingestion relies on `pypdf` text extraction; image-only scanned PDFs require an OCR preprocessing step.

## Project Structure

```text
├── app/
│   ├── services/
│   │   ├── document_loader.py    # Page-aware PDF/TXT extraction (1-indexed page metadata)
│   │   ├── text_splitter.py      # Recursive chunking
│   │   ├── document_pipeline.py  # End-to-end ingestion with per-chunk page metadata
│   │   ├── vector_store.py       # FAISS index persistence & deletion
│   │   ├── rag_service.py        # Hybrid RRF + Cross-Encoder retrieval, citations & JSONL telemetry
│   │   └── validation_service.py # Secondary LLM groundedness verifier
│   ├── document_routes.py        # Document upload & indexing endpoints
│   ├── question_routes.py        # Grounded Q&A endpoint returning citations & latency breakdown
│   └── main.py                   # FastAPI entrypoint & /health readiness check
├── tests/
│   ├── eval_dataset.json         # 25-case ground-truth evaluation dataset
│   ├── test_rag_eval.py          # Pytest + LLM-as-a-Judge faithfulness & correctness suite
│   ├── test_rag_service.py       # Unit tests for refusal, caching & page-level citations
│   └── run_eval.py               # CI quality-gate runner (>= 85% pass threshold)
├── .github/workflows/
│   └── eval.yml                  # Automated GitHub Actions evaluation & Docker build pipeline
├── app.py                        # Gradio interactive UI with page-level source citations
├── Dockerfile                    # Containerized FastAPI + Gradio deployment
└── requirements.txt

pip install -r requirements.txt
# Add GROQ_API_KEY=your_key to .env

# Run FastAPI backend
uvicorn app.main:app --reload

# Run Gradio UI
python app.py

# Run test & evaluation suite
python -m pytest -v