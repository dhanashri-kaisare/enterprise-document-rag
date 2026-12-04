# Enterprise Policy Intelligence & Agentic RAG Auditor (v2)

An end-to-end **Agentic Retrieval-Augmented Generation (RAG)** system built with **LangGraph**, **FastAPI**, **Streamlit**, **FAISS**, **BM25**, **Cross-Encoder Reranking**, and **Groq (`qwen/qwen3.8-27b` with `openai/gpt-oss-120b` fallback)**, engineered to answer enterprise policy questions with **page-level inline citations**, **self-correcting query rewrites**, and **structured hallucination refusals**.

## Architecture & Key Features

- **LangGraph Corrective RAG (CRAG) Loop (`app/services/agent_service.py`):** Stateful `Retrieve → Grade → Rewrite → Synthesize` workflow that grades retrieved chunks for factual sufficiency and automatically rewrites queries with enterprise policy synonyms before synthesizing or refusing.
- **Two-Stage Hybrid Retrieval Pipeline (`app/services/rag_service.py`):** Combines dense semantic search (**FAISS** with `all-MiniLM-L6-v2`) and sparse lexical search (**BM25**) via **Reciprocal Rank Fusion (RRF)**, followed by **Cross-Encoder reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) and automatic multi-model LLM fallback.
- **Audited Document Ingestion Pipeline (`app/services/document_pipeline.py`):** Page-aware PDF/TXT extraction preserving 1-indexed page metadata, automatic retry handling, and structured JSONL ingestion audit logs (`logs/ingestion_audit.jsonl`).
- **Interactive Streamlit Auditor (`streamlit_app.py`):**
  - Switch live between **Agentic RAG (LangGraph Self-Correcting)** and **Standard Hybrid RAG (Single-Pass)**.
  - Inspect the step-by-step **Agent Execution Trace** (`Retrieve`, `Grade`, `Rewrite`, `Synthesize`) and page-level source citations.
  - Run **Cross-Document Conflict Detection** and export **Executive Compliance Briefs**.
- **Automated LLM-as-a-Judge CI/CD Gate (`.github/workflows/eval.yml`):** Runs a **35-case benchmark suite** (`tests/test_rag_eval.py`) via **GitHub Actions** enforcing an **85%+** faithfulness/correctness quality gate.

## Evaluation Benchmarks (v1 vs v2)

Evaluated across **35 ground-truth test cases** (`tests/eval_dataset.json`) spanning direct factual lookups, paraphrased policy questions, multi-fact queries, synonym rewrites, and 15 unanswerable hallucination traps:

| Version | Pipeline Architecture | Dataset Size | Pass Rate | Unanswerable Rejection | Hallucinations |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v1 (Baseline)** | Hybrid RRF + Cross-Encoder (Single-Pass) | 25 cases | 92.0% (23/25) | 100% (10/10) | 0 |
| **v2 (Agentic)** | **LangGraph Corrective RAG (`Retrieve → Grade → Rewrite`)** | **35 cases** | **94.3% (33/35)** | **100% (15/15)** | **0** |

## Project Structure

```text
├── app/
│   ├── services/
│   │   ├── agent_service.py      # LangGraph Corrective RAG state machine (Retrieve → Grade → Rewrite → Synthesize)
│   │   ├── document_loader.py    # Page-aware PDF/TXT extraction (1-indexed page metadata)
│   │   ├── text_splitter.py      # Recursive chunking
│   │   ├── document_pipeline.py  # End-to-end ingestion with retries & JSONL audit logging
│   │   ├── vector_store.py       # FAISS index persistence & deletion
│   │   ├── rag_service.py        # Hybrid RRF + Cross-Encoder retrieval, citations & JSONL telemetry
│   │   └── validation_service.py # Secondary LLM groundedness verifier
│   ├── document_routes.py        # Document upload & indexing endpoints
│   ├── question_routes.py        # Grounded Q&A endpoint returning citations & latency breakdown
│   └── main.py                   # FastAPI entrypoint & /health readiness check
├── tests/
│   ├── eval_dataset.json         # 35-case ground-truth evaluation dataset
│   ├── test_rag_eval.py          # Pytest + LLM-as-a-Judge faithfulness, correctness & trace invariants
│   ├── test_rag_service.py       # Unit tests for refusal, caching & page-level citations
│   └── run_eval.py               # CI quality-gate runner (>= 85% pass threshold)
├── .github/workflows/
│   └── eval.yml                  # Automated GitHub Actions evaluation & Docker build pipeline
├── streamlit_app.py              # Interactive Agentic RAG UI, Conflict Detector & Compliance Briefs
├── app.py                        # Gradio UI
├── Dockerfile                    # Containerized deployment
└── requirements.txt



pip install -r requirements.txt
# Add GROQ_API_KEY=your_key to .env

# Run Streamlit Agentic RAG UI
streamlit run streamlit_app.py

# Run FastAPI backend
uvicorn app.main:app --reload

# Run 35-case CI evaluation gate
python tests/run_eval.py