import json
import os
import re
from pathlib import Path
import pytest
from dotenv import load_dotenv
from groq import RateLimitError
from langchain_groq import ChatGroq

from app.services.agent_service import MAX_RETRIES, run_agentic_rag
from app.services.document_pipeline import process_document
from app.services.rag_service import reset_caches
from app.services.vector_store import load_vector_store

load_dotenv()

DATASET_PATH = Path(__file__).parent / "eval_dataset.json"
with open(DATASET_PATH, "r", encoding="utf-8") as f:
    EVAL_CASES = json.load(f)

judge_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    timeout=15,
    max_retries=1,
    api_key=os.getenv("GROQ_API_KEY", "test-key"),
)

@pytest.fixture(scope="session", autouse=True)
def ensure_indexed_documents():
    if load_vector_store() is not None:
        return
    project_root = Path(__file__).resolve().parent.parent
    for name in ("company_policy.txt", "sample.txt"):
        p = project_root / "data" / name
        if p.exists():
            process_document(str(p), original_filename=name)
    reset_caches()


def judge_response(question: str, expected: str, actual: str, context: str, answerable: bool) -> dict:
    judge_prompt = f"""Score the AI's answer on two metrics (0 or 1):
1. faithfulness: 1 if every claim in Actual Answer is supported by Retrieved Context (no made-up facts). 0 otherwise.
2. correctness:
   - If Answerable is True: 1 if Actual Answer matches Expected Answer.
   - If Answerable is False: 1 if Actual Answer states the information is not found / not mentioned.

Question: {question}
Answerable: {answerable}
Expected: {expected}
Context: {context}
Actual: {actual}

Reply ONLY with valid JSON: {{"faithfulness": 1, "correctness": 1, "reason": "short"}}"""

    response = judge_llm.invoke(judge_prompt)
    match = re.search(r"\{.*\}", response.content.strip(), re.DOTALL)
    return json.loads(match.group(0))


@pytest.mark.parametrize("case", EVAL_CASES, ids=[c["id"] for c in EVAL_CASES])
def test_rag_evaluation(case):
    try:
        result = run_agentic_rag(case["question"])
        actual_answer = result.get("answer", "")
        context = str(result.get("context", ""))

        assert len(result.get("agent_trace", [])) >= 3
        assert result.get("rewrites", 0) <= MAX_RETRIES

        scores = judge_response(
            question=case["question"],
            expected=case["expected_answer"],
            actual=actual_answer,
            context=context,
            answerable=case["answerable"],
        )
    except RateLimitError:
        pytest.skip("Groq free-tier TPM rate limit reached")

    assert scores["faithfulness"] == 1, f"[{case['id']}] {scores['reason']}"
    assert scores["correctness"] == 1, f"[{case['id']}] {scores['reason']}"