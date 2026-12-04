import time
from datetime import datetime, timezone
from typing import TypedDict
from langgraph.graph import StateGraph, END

from app.services.rag_service import (
    llm,
    prompt,
    NO_ANSWER,
    MIN_COSINE_SIMILARITY,
    MIN_RERANK_SCORE,
    get_vector_store,
    hybrid_retrieve_and_rerank,
    _log_telemetry,
)

MAX_RETRIES = 1


class AgentRAGState(TypedDict):
    question: str
    current_query: str
    filename_filter: str | None
    attempts: int
    relevant_results: list
    dense_found: int
    retrieval_ms: float
    rerank_ms: float
    llm_ms: float
    grade_passed: bool
    answer: str
    refused: bool
    sources: list
    context: str
    trace: list[dict]


def retrieve_node(state: AgentRAGState) -> dict:
    """Retrieve and rerank chunks using existing Hybrid FAISS + BM25 + Cross-Encoder."""
    vector_store = get_vector_store()
    if vector_store is None:
        raise ValueError("No documents have been indexed yet.")

    query = state["current_query"]
    results, dense_found, ret_ms, rnk_ms = hybrid_retrieve_and_rerank(
        query,
        vector_store,
        top_k=4,
        filename_filter=state.get("filename_filter"),
    )

    trace = list(state.get("trace", []))
    trace.append({
        "step": "retrieve",
        "attempt": state["attempts"] + 1,
        "query": query,
        "chunks_accepted": len(results),
        "ms": round(ret_ms + rnk_ms, 2),
    })

    return {
        "relevant_results": results,
        "dense_found": dense_found,
        "retrieval_ms": state.get("retrieval_ms", 0.0) + ret_ms,
        "rerank_ms": state.get("rerank_ms", 0.0) + rnk_ms,
        "trace": trace,
    }


def grade_node(state: AgentRAGState) -> dict:
    """Grade whether retrieved chunks actually contain evidence to answer the question."""
    results = state.get("relevant_results", [])
    trace = list(state.get("trace", []))

    if not results:
        trace.append({
            "step": "grade",
            "verdict": "insufficient",
            "reason": "0 chunks passed retrieval/rerank threshold",
        })
        return {"grade_passed": False, "trace": trace}

    snippets = "\n\n".join(
        f"[{doc.metadata.get('filename', 'doc')} p.{doc.metadata.get('page', 1)}]: {doc.page_content[:500]}"
        for doc, _, _ in results
    )

    t0 = time.perf_counter()
    grade_prompt = (
        "You are a strict relevance grader. Determine if the retrieved document excerpts contain "
        "enough factual information (including synonyms like 'remote work' = 'work-from-home' or "
        "'vacation' = 'paid leave') to answer the user's question.\n"
        "Reply with ONLY 'YES' or 'NO'.\n\n"
        f"Question: {state['question']}\n\n"
        f"Excerpts:\n{snippets}\n\n"
        "Verdict:"
    )
    resp = llm.invoke(grade_prompt)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    passed = "yes" in resp.content.strip().lower()

    trace.append({
        "step": "grade",
        "verdict": "sufficient" if passed else "insufficient",
        "ms": round(elapsed_ms, 2),
    })

    return {
        "grade_passed": passed,
        "llm_ms": state.get("llm_ms", 0.0) + elapsed_ms,
        "trace": trace,
    }


def rewrite_node(state: AgentRAGState) -> dict:
    """Rewrite query with enterprise policy synonyms and broader phrasing when evidence is weak."""
    t0 = time.perf_counter()
    rewrite_prompt = (
        "Rewrite the user's enterprise document search query to improve hybrid vector + keyword retrieval. "
        "Expand corporate HR/IT synonyms (e.g. vacation -> paid leave/PTO, WFH -> remote work/hybrid policy, "
        "reimbursement -> expense claim) without changing the original intent.\n"
        "Return ONLY the rewritten search query text, nothing else.\n\n"
        f"Original Question: {state['question']}\n"
        f"Previous Query: {state['current_query']}\n"
        "Rewritten Query:"
    )
    resp = llm.invoke(rewrite_prompt)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    new_query = resp.content.strip().strip('"')
    new_attempt = state["attempts"] + 1

    trace = list(state.get("trace", []))
    trace.append({
        "step": "rewrite",
        "attempt": new_attempt,
        "rewritten_query": new_query,
        "ms": round(elapsed_ms, 2),
    })

    return {
        "current_query": new_query,
        "attempts": new_attempt,
        "llm_ms": state.get("llm_ms", 0.0) + elapsed_ms,
        "trace": trace,
    }


def synthesize_node(state: AgentRAGState) -> dict:
    """Generate final cited answer or structured refusal."""
    results = state.get("relevant_results", [])
    trace = list(state.get("trace", []))

    if not results or not state.get("grade_passed", False):
        trace.append({"step": "synthesize", "verdict": "refused"})
        return {
            "answer": NO_ANSWER,
            "refused": True,
            "sources": [],
            "context": "",
            "trace": trace,
        }

    context_parts = []
    sources = []
    for document, cos_score, rerank_score in results:
        filename = document.metadata.get("filename", "unknown")
        page = document.metadata.get("page") or 1
        snippet = " ".join(document.page_content.split())[:220]
        if len(document.page_content) > 220:
            snippet += "..."

        context_parts.append(
            f"Source: {filename} (Page {page})\n"
            f"Content: {document.page_content}"
        )
        sources.append({
            "file": filename,
            "filename": filename,
            "page": page,
            "snippet": snippet,
            "content": document.page_content,
            "cosine_similarity": round(cos_score, 4),
            "rerank_score": round(rerank_score, 4),
        })

    context = "\n\n".join(context_parts)

    t0 = time.perf_counter()
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": state["question"]})
    elapsed_ms = (time.perf_counter() - t0) * 1000

    answer_text = response.content.strip()
    refused = NO_ANSWER.lower() in answer_text.lower()
    if refused:
        sources = []

    trace.append({
        "step": "synthesize",
        "verdict": "refused" if refused else "answered",
        "ms": round(elapsed_ms, 2),
    })

    return {
        "answer": answer_text,
        "refused": refused,
        "sources": sources,
        "context": context,
        "llm_ms": state.get("llm_ms", 0.0) + elapsed_ms,
        "trace": trace,
    }


def route_after_grade(state: AgentRAGState) -> str:
    if state.get("grade_passed", False):
        return "synthesize"
    if state.get("attempts", 0) < MAX_RETRIES:
        return "rewrite"
    return "synthesize"


# Compile LangGraph StateGraph once at module import
_workflow = StateGraph(AgentRAGState)
_workflow.add_node("retrieve", retrieve_node)
_workflow.add_node("grade", grade_node)
_workflow.add_node("rewrite", rewrite_node)
_workflow.add_node("synthesize", synthesize_node)

_workflow.set_entry_point("retrieve")
_workflow.add_edge("retrieve", "grade")
_workflow.add_conditional_edges(
    "grade",
    route_after_grade,
    {"rewrite": "rewrite", "synthesize": "synthesize"},
)
_workflow.add_edge("rewrite", "retrieve")
_workflow.add_edge("synthesize", END)

agent_graph = _workflow.compile()


def run_agentic_rag(question: str, filename_filter: str | None = None) -> dict:
    """Drop-in agentic replacement matching answer_question() schema + agent trace."""
    total_start = time.perf_counter()

    initial_state: AgentRAGState = {
        "question": question,
        "current_query": question,
        "filename_filter": filename_filter,
        "attempts": 0,
        "relevant_results": [],
        "dense_found": 0,
        "retrieval_ms": 0.0,
        "rerank_ms": 0.0,
        "llm_ms": 0.0,
        "grade_passed": False,
        "answer": NO_ANSWER,
        "refused": True,
        "sources": [],
        "context": "",
        "trace": [],
    }

    final_state = agent_graph.invoke(initial_state)
    total_ms = (time.perf_counter() - total_start) * 1000

    latency = {
        "retrieval_ms": round(final_state["retrieval_ms"], 2),
        "rerank_ms": round(final_state["rerank_ms"], 2),
        "llm_ms": round(final_state["llm_ms"], 2),
        "total_ms": round(total_ms, 2),
    }

    chunk_ids = [
        f"{s['file']}:p{s['page']}:c{idx}"
        for idx, s in enumerate(final_state["sources"])
    ]

    _log_telemetry({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": "agentic",
        "query": question,
        "rewrites": final_state["attempts"],
        "refused": final_state["refused"],
        "chunk_ids": chunk_ids,
        **latency,
    })

    return {
        "answer": final_state["answer"],
        "refused": final_state["refused"],
        "sources": final_state["sources"],
        "context": final_state["context"],
        "latency": latency,
        "agent_trace": final_state["trace"],
        "rewrites": final_state["attempts"],
        "retrieval": {
            "chunks_found": final_state["dense_found"],
            "chunks_accepted": len(final_state["sources"]),
            "min_cosine_similarity": MIN_COSINE_SIMILARITY,
            "min_rerank_score": MIN_RERANK_SCORE,
        },
    }