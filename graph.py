import json
import statistics
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt

from schemas import (
    ScoutState,
    ClarificationCheck,
    SearchPlan,
    BatchAnalysis,
    MarketBrief,
)


def intake_node(state: ScoutState) -> Dict[str, Any]:
    llm = get_llm()
    structured_llm = llm.with_structured_output(ClarificationCheck)

    prompt = (
        "You are a recruiting intake specialist. Decide if the hiring request has enough detail "
        "to search job boards accurately."

        "A request is CLEAR if it specifies a concrete role (e.g., 'Data Analyst', 'Backend Python Engineer') "
        "AND a specific city or clear remote scope (e.g., 'Bangalore', 'Austin, TX', 'Remote US')."

        "A request is AMBIGUOUS if the role is overly broad (e.g., 'Engineer', 'Manager') OR the location is "
        "too broad (e.g., an entire large state/country like 'Texas' or 'India' without specifying city/remote)."

        "If ambiguous, ask 1 to 3 short, direct clarifying questions."
    )

    result: ClarificationCheck = structured_llm.invoke([
        SystemMessage(content=prompt),
        HumanMessage(content=f"Hiring request: {state['raw_request']}"),
    ])

    return {
        "is_clear": result.is_clear,
        "clarifying_questions": result.questions if not result.is_clear else [],
        "clarified_request": state["raw_request"],
        "retry_count": 0,
        "search_broadened": False,
        "postings": [],
        "errors": [],
    }


def clarify_node(state: ScoutState) -> Dict[str, Any]:
    # Pause execution and surface questions to the caller; resumes when Command(resume=...) is passed
    user_reply = interrupt({
        "message": "Please clarify a few details before I search the job market:",
        "questions": state["clarifying_questions"],
    })

    answers = user_reply if isinstance(user_reply, list) else [str(user_reply)]
    combined = (
        f"Original request: {state['raw_request']}"

        f"Clarifying questions: {state['clarifying_questions']}"

        f"User answers: {answers}"
    )
    return {
        "user_answers": answers,
        "clarified_request": combined,
        "is_clear": True,
    }
