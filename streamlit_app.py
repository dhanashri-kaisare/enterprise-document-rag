import time
from pathlib import Path
from uuid import uuid4
import streamlit as st
from langchain_core.prompts import ChatPromptTemplate

from app.services.agent_service import run_agentic_rag
from app.services.document_pipeline import process_document
from app.services.rag_service import (
    get_vector_store,
    hybrid_retrieve_and_rerank,
    llm,
    reset_caches,
)
from app.services.validation_service import validate_answer
from app.services.vector_store import delete_document_from_store, load_vector_store

DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="Enterprise Policy Intelligence & Agentic RAG Auditor",
    page_icon="🛡️",
    layout="wide",
)

if "messages" not in st.session_state:
    st.session_state.messages = []


def get_indexed_documents() -> list[str]:
    vector_store = load_vector_store()
    if vector_store is None:
        return []
    docs = {
        doc.metadata.get("filename")
        for doc in vector_store.docstore._dict.values()
        if doc.metadata.get("filename")
    }
    return sorted(docs)


def generate_cited_answer(
    question: str,
    filename_filter: str | None = None,
    use_agentic: bool = True,
) -> dict:
    """Runs either LangGraph Agentic RAG or Single-Pass Hybrid Search + Reranking with inline citations."""
    vector_store = get_vector_store()
    if vector_store is None:
        return {
            "answer": "No documents are indexed yet. Please upload a PDF or TXT file in the sidebar.",
            "sources": [],
            "context": "",
            "latency_ms": 0.0,
            "agent_trace": [],
            "rewrites": 0,
        }

    if use_agentic:
        agent_res = run_agentic_rag(question, filename_filter=filename_filter)
        if agent_res["refused"] or not agent_res["sources"]:
            return {
                "answer": agent_res["answer"],
                "sources": [],
                "context": "",
                "latency_ms": agent_res["latency"]["total_ms"],
                "agent_trace": agent_res.get("agent_trace", []),
                "rewrites": agent_res.get("rewrites", 0),
            }

        context_parts = []
        sources = []
        for idx, src in enumerate(agent_res["sources"], start=1):
            fname = src["filename"]
            page = src.get("page", 1)
            context_parts.append(f"[{idx}] Source: {fname} (Page {page})\nContent: {src['content']}")
            sources.append({
                "id": idx,
                "filename": fname,
                "page": page,
                "content": src["content"],
                "cosine_similarity": src["cosine_similarity"],
                "rerank_score": src["rerank_score"],
            })

        context = "\n\n".join(context_parts)
        cited_prompt = ChatPromptTemplate.from_template("""
You are an Enterprise Document Auditor. Answer the question strictly using the numbered sources below.
Rules:
1. Cite the supporting source numbers inline at the end of claims like [1] or [1][2].
2. Recognize common synonyms (e.g., "remote work" = "work-from-home", "vacation" = "paid leave").
3. Never invent facts not explicitly present in the context.
4. If the context does not contain the answer, reply exactly:
   "I could not find sufficient information in the uploaded documents."

Numbered Context:
{context}

Question:
{question}

Grounded Answer with Inline Citations:
""")
        response = (cited_prompt | llm).invoke({"context": context, "question": question})
        return {
            "answer": response.content,
            "sources": sources,
            "context": context,
            "latency_ms": agent_res["latency"]["total_ms"],
            "agent_trace": agent_res.get("agent_trace", []),
            "rewrites": agent_res.get("rewrites", 0),
        }

    # Standard Single-Pass Hybrid RAG
    t0 = time.perf_counter()
    relevant_results, _, _, _ = hybrid_retrieve_and_rerank(
        question, vector_store, top_k=4, filename_filter=filename_filter
    )
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    if not relevant_results:
        return {
            "answer": "I could not find sufficient information in the uploaded documents.",
            "sources": [],
            "context": "",
            "latency_ms": latency_ms,
            "agent_trace": [],
            "rewrites": 0,
        }

    context_parts = []
    sources = []
    for idx, (doc, cos_score, rerank_score) in enumerate(relevant_results, start=1):
        fname = doc.metadata.get("filename", "unknown")
        page = doc.metadata.get("page") or 1
        context_parts.append(f"[{idx}] Source: {fname} (Page {page})\nContent: {doc.page_content}")
        sources.append({
            "id": idx,
            "filename": fname,
            "page": page,
            "content": doc.page_content,
            "cosine_similarity": round(cos_score, 4),
            "rerank_score": round(rerank_score, 4),
        })

    context = "\n\n".join(context_parts)
    cited_prompt = ChatPromptTemplate.from_template("""
You are an Enterprise Document Auditor. Answer the question strictly using the numbered sources below.
Rules:
1. Cite the supporting source numbers inline at the end of claims like [1] or [1][2].
2. Recognize common synonyms (e.g., "remote work" = "work-from-home", "vacation" = "paid leave").
3. Never invent facts not explicitly present in the context.
4. If the context does not contain the answer, reply exactly:
   "I could not find sufficient information in the uploaded documents."

Numbered Context:
{context}

Question:
{question}

Grounded Answer with Inline Citations:
""")
    response = (cited_prompt | llm).invoke({"context": context, "question": question})
    return {
        "answer": response.content,
        "sources": sources,
        "context": context,
        "latency_ms": latency_ms,
        "agent_trace": [],
        "rewrites": 0,
    }


def compare_two_documents(doc_a: str, doc_b: str, focus_topic: str) -> str:
    """Retrieves top chunks independently from Doc A and Doc B and detects conflicts/differences."""
    vector_store = get_vector_store()
    if vector_store is None:
        return "No documents indexed."

    query = focus_topic.strip() or "key terms policies rules numbers obligations eligibility"
    res_a, _, _, _ = hybrid_retrieve_and_rerank(query, vector_store, top_k=4, filename_filter=doc_a)
    res_b, _, _, _ = hybrid_retrieve_and_rerank(query, vector_store, top_k=4, filename_filter=doc_b)

    ctx_a = "\n".join([f"- {d.page_content}" for d, _, _ in res_a]) or "No matching sections found."
    ctx_b = "\n".join([f"- {d.page_content}" for d, _, _ in res_b]) or "No matching sections found."

    compare_prompt = ChatPromptTemplate.from_template("""
You are an Enterprise Policy & Contract Conflict Auditor.
Compare Document A ({doc_a}) and Document B ({doc_b}) on the topic: "{topic}".

Document A ({doc_a}) Excerpts:
{ctx_a}

Document B ({doc_b}) Excerpts:
{ctx_b}

Produce a structured audit with:
1. **Comparison Matrix (Markdown Table):** Columns = `Clause / Topic` | `{doc_a}` | `{doc_b}` | `Status (Aligned / Modified / Conflict)`
2. **Critical Conflicts & Contradictions:** Bullet points highlighting any direct discrepancies in numbers, rules, or conditions.
3. **Summary Verdict:** 2 concise sentences on what changed or differs.

Only use facts explicitly present in the excerpts above.
""")
    return (compare_prompt | llm).invoke({
        "doc_a": doc_a,
        "doc_b": doc_b,
        "topic": query,
        "ctx_a": ctx_a,
        "ctx_b": ctx_b,
    }).content


def generate_audit_brief(filename: str) -> str:
    """Generates a structured compliance & risk audit brief for a selected document."""
    vector_store = get_vector_store()
    if vector_store is None:
        return "No documents indexed."

    chunks = [
        doc.page_content
        for doc in vector_store.docstore._dict.values()
        if doc.metadata.get("filename") == filename
    ][:12]

    if not chunks:
        return f"No content found for {filename}."

    full_text = "\n\n".join(chunks)
    audit_prompt = ChatPromptTemplate.from_template("""
You are an Enterprise Compliance Analyst. Analyze the document "{filename}" below and generate a structured Executive Audit Brief.

Document Content:
{text}

Format the output cleanly with these exact sections:
### 1. Executive Summary
(2-3 sentences summarizing the document's purpose and scope.)

### 2. Key Rules, Metrics & Deadlines
(Bulleted list of every concrete number, eligibility rule, limit, or obligation stated in the text.)

### 3. Potential Ambiguities & Compliance Gaps
(Identify any edge cases, missing definitions, or vague conditions not specified in the text.)

### 4. Recommended Verification Questions
(3 specific questions a reviewer should ask to validate compliance with this document.)
""")
    return (audit_prompt | llm).invoke({"filename": filename, "text": full_text}).content


def render_agent_trace(trace: list[dict]) -> None:
    """Render the LangGraph Retrieve -> Grade -> Rewrite -> Synthesize reasoning steps."""
    if not trace:
        return
    with st.expander("🧠 Agent Execution Trace (LangGraph CRAG Loop)", expanded=False):
        for step in trace:
            name = step.get("step", "").upper()
            if name == "RETRIEVE":
                st.markdown(
                    f"- **🔍 RETRIEVE (Attempt {step.get('attempt', 1)})**: `{step.get('query')}` "
                    f"→ Accepted **{step.get('chunks_accepted', 0)}** chunks (`{step.get('ms', 0)} ms`)"
                )
            elif name == "GRADE":
                verdict = step.get("verdict", "")
                icon = "✅" if verdict == "sufficient" else "⚠️"
                st.markdown(
                    f"- **{icon} GRADE**: `{verdict}` ({step.get('reason', step.get('ms', 0))} ms)"
                )
            elif name == "REWRITE":
                st.markdown(
                    f"- **✍️ REWRITE (Retry {step.get('attempt', 1)})**: `{step.get('rewritten_query')}` "
                    f"(`{step.get('ms', 0)} ms`)"
                )
            elif name == "SYNTHESIZE":
                st.markdown(
                    f"- **📝 SYNTHESIZE**: `{step.get('verdict', '')}`"
                )


# ---------------- HEADER ----------------
st.title("🛡️ Enterprise Policy Intelligence & Agentic RAG Auditor")
st.caption(
    "LangGraph Self-Correcting Agent • Hybrid Search (FAISS + BM25 RRF) • Cross-Encoder Reranking • Page Citations"
)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("⚙️ Retrieval Engine Mode")
    rag_mode = st.radio(
        "Select Pipeline",
        options=[
            "Agentic RAG (LangGraph Self-Correcting)",
            "Standard Hybrid RAG (Single-Pass)",
        ],
        index=0,
        help="Agentic mode runs Retrieve → Grade → Query Rewrite → Synthesize automatically.",
    )
    use_agentic_mode = rag_mode.startswith("Agentic")

    st.divider()
    st.header("📁 Knowledge Base Manager")

    uploaded_file = st.file_uploader("Upload PDF or TXT document", type=["pdf", "txt"])

    if st.button("Upload & Index Document", type="primary", use_container_width=True):
        if uploaded_file is None:
            st.warning("Please choose a PDF or TXT file first.")
        else:
            suffix = Path(uploaded_file.name).suffix.lower()
            try:
                with st.spinner("Chunking, embedding & updating Hybrid Index..."):
                    saved_path = DATA_DIR / f"{uuid4().hex}{suffix}"
                    saved_path.write_bytes(uploaded_file.getvalue())
                    result = process_document(str(saved_path), original_filename=uploaded_file.name)
                    reset_caches()

                st.success(f"Indexed **{uploaded_file.name}**!")
                st.caption(
                    f"Pages: `{result.get('pages', 1)}` | Chunks: `{len(result['chunks'])}` | "
                    f"Time: `{result.get('duration_ms', 0)} ms`"
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Upload failed: {exc}")

    st.divider()
    st.subheader("📚 Indexed Documents")
    documents = get_indexed_documents()

    if documents:
        for idx, filename in enumerate(documents):
            col1, col2 = st.columns([4, 1])
            col1.write(f"📄 {filename}")
            if col2.button("🗑️", key=f"del_{idx}_{filename}", help=f"Remove {filename}"):
                if delete_document_from_store(filename) > 0:
                    reset_caches()
                    st.rerun()
    else:
        st.info("No documents indexed yet. Upload a PDF/TXT above to begin.")

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------- MAIN WORKSPACE TABS ----------------
tab_qa, tab_compare, tab_audit = st.tabs([
    "💬 Grounded Q&A + Agent Trace",
    "⚖️ Cross-Document Conflict Detector",
    "📋 Executive Compliance Brief",
])

# ==================== TAB 1: GROUNDED Q&A ====================
with tab_qa:
    col_scope, col_hint = st.columns([1, 2])
    with col_scope:
        selected_scope = st.selectbox(
            "🔍 Search Scope",
            options=["All Documents"] + documents,
            index=0,
        )
    with col_hint:
        st.info(
            "💡 **Try asking:** *\"What is the vacation or remote work policy?\"* or test self-correcting refusal with *\"What is the company pet insurance policy?\"*"
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("metrics"):
                m = message["metrics"]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Validation Status", m["status"])
                c2.metric("Top Rerank Score", m["top_rerank"])
                c3.metric("Query Rewrites", m.get("rewrites", 0))
                c4.metric("Total Latency", f"{m['latency_ms']} ms")

                render_agent_trace(message.get("agent_trace", []))

                for src in message.get("sources", []):
                    with st.expander(
                        f"[{src['id']}] 📄 {src['filename']} (Page {src.get('page', 1)} | Rerank: {src['rerank_score']} | Cosine: {src['cosine_similarity']})"
                    ):
                        st.write(src["content"])

    question = st.chat_input("Ask a question across your indexed documents...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            filename_filter = None if selected_scope == "All Documents" else selected_scope
            spinner_text = (
                "Running LangGraph Agentic Loop (Retrieve → Grade → Rewrite → Synthesize)..."
                if use_agentic_mode
                else "Running Hybrid Search (FAISS + BM25) & Cross-Encoder Reranking..."
            )
            with st.spinner(spinner_text):
                result = generate_cited_answer(
                    question,
                    filename_filter=filename_filter,
                    use_agentic=use_agentic_mode,
                )
                if not result["context"]:
                    val = {"is_supported": False, "validation": "NOT_SUPPORTED"}
                else:
                    val = validate_answer(context=result["context"], answer=result["answer"])

            answer = result["answer"]
            sources = result["sources"]
            trace = result.get("agent_trace", [])
            rewrites = result.get("rewrites", 0)
            status_label = "✅ SUPPORTED" if val.get("is_supported") else "⚠️ NOT_SUPPORTED"
            top_rerank = f"{sources[0]['rerank_score']}" if sources else "N/A"

            st.markdown(answer)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Validation Status", status_label)
            c2.metric("Top Rerank Score", top_rerank)
            c3.metric("Query Rewrites", rewrites)
            c4.metric("Total Latency", f"{result['latency_ms']} ms")

            render_agent_trace(trace)

            if sources:
                for src in sources:
                    with st.expander(
                        f"[{src['id']}] 📄 {src['filename']} (Page {src.get('page', 1)} | Rerank: {src['rerank_score']} | Cosine: {src['cosine_similarity']})"
                    ):
                        st.write(src["content"])

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "agent_trace": trace,
                "metrics": {
                    "status": status_label,
                    "top_rerank": top_rerank,
                    "rewrites": rewrites,
                    "latency_ms": result["latency_ms"],
                },
            })

# ==================== TAB 2: CONFLICT DETECTOR ====================
with tab_compare:
    st.subheader("⚖️ Side-by-Side Document Comparator & Conflict Detector")
    st.write("Compare two uploaded documents (e.g., Policy v1 vs v2, or two contracts) to automatically surface differences and contradictions.")

    if len(documents) < 2:
        st.warning("Upload at least **2 documents** in the sidebar to run a side-by-side conflict comparison.")
    else:
        c_a, c_b = st.columns(2)
        with c_a:
            doc_a = st.selectbox("Select Document A (Baseline)", options=documents, index=0)
        with c_b:
            doc_b = st.selectbox("Select Document B (Comparison)", options=documents, index=1)

        focus_topic = st.text_input(
            "Focus Area (optional)",
            placeholder="e.g., leave policy, remote work rules, notice period, eligibility...",
        )

        if st.button("🔍 Detect Differences & Conflicts", type="primary"):
            if doc_a == doc_b:
                st.error("Please select two different documents to compare.")
            else:
                with st.spinner(f"Auditing {doc_a} vs {doc_b}..."):
                    comparison_report = compare_two_documents(doc_a, doc_b, focus_topic)
                st.markdown(comparison_report)

# ==================== TAB 3: EXECUTIVE COMPLIANCE BRIEF ====================
with tab_audit:
    st.subheader("📋 One-Click Executive Compliance & Risk Brief")
    st.write("Extract concrete rules, numeric limits, ambiguities, and compliance verification questions from any document.")

    if not documents:
        st.warning("Upload at least 1 document in the sidebar to generate an audit brief.")
    else:
        target_doc = st.selectbox("Select Document to Audit", options=documents, key="audit_doc_select")
        if st.button("⚡ Generate Executive Audit Brief", type="primary"):
            with st.spinner(f"Generating compliance brief for {target_doc}..."):
                brief = generate_audit_brief(target_doc)
            st.markdown(brief)
            st.download_button(
                label="⬇️ Download Audit Report (.md)",
                data=brief,
                file_name=f"{Path(target_doc).stem}_audit_brief.md",
                mime="text/markdown",
            )