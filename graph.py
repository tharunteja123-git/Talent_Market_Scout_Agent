import json
import os
import statistics
from typing import List, Dict, Any, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.store.base import BaseStore
from langgraph.types import interrupt, Send

from schemas import (
    ScoutState,
    ClarificationCheck,
    SearchPlan,
    BatchAnalysis,
    MarketBrief,
)
from tools import search_adzuna_jobs, deduplicate_postings

MIN_POSTINGS_THRESHOLD = 15
MAX_RETRIES = 2
BATCH_SIZE = 50


def get_llm(model_name: str = "gemini-3.5-flash-lite"):
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=os.getenv("GEMINI_API_KEY"),
    )


def invoke_structured_with_retry(
    schema_cls,
    messages: list,
    primary_model: str = "gemini-3.5-flash-lite",
    fallback_model: str = "gemini-3.5-flash-lite",
):
    """
    Calls structured output with a retry on malformed/failed output,
    then falls back to a secondary model if needed.
    """
    models_to_try = [primary_model, fallback_model]
    last_error = None

    for model_name in models_to_try:
        structured_llm = get_llm(model_name).with_structured_output(schema_cls)
        for attempt in range(2):
            try:
                extra_msg = []
                if attempt == 1:
                    extra_msg = [
                        SystemMessage(
                            content="Return strictly valid structured output matching every required field."
                        )
                    ]
                res = structured_llm.invoke(messages + extra_msg)
                if res is not None:
                    return res
            except Exception as exc:
                last_error = exc

    raise RuntimeError(f"Structured output failed across models: {last_error}")


def intake_node(state: ScoutState, store: Optional[BaseStore] = None) -> Dict[str, Any]:
    user_id = state.get("user_id") or "default_csm"
    saved_currency = state.get("preferred_currency")

    if store is not None:
        item = store.get(("preferences", user_id), "settings")
        if item and item.value:
            saved_currency = item.value.get("preferred_currency") or saved_currency

    prompt = (
        "You are a recruiting intake specialist. Decide if the hiring request has enough detail "
        "to search job boards accurately.\n"
        "A request is CLEAR if it specifies a concrete role (e.g., 'Data Analyst', 'Backend Python Engineer') "
        "AND a specific city or clear remote scope (e.g., 'Bangalore', 'Austin, TX', 'Remote US').\n"
        "A request is AMBIGUOUS if the role is overly broad (e.g., 'Engineer', 'Manager') OR the location is "
        "too broad (e.g., an entire large state/country like 'Texas' or 'India' without specifying city/remote).\n"
        "If ambiguous, ask 1 to 3 short, direct clarifying questions."
    )

    result: ClarificationCheck = invoke_structured_with_retry(
        ClarificationCheck,
        [
            SystemMessage(content=prompt),
            HumanMessage(content=f"Hiring request: {state['raw_request']}"),
        ],
    )

    return {
        "user_id": user_id,
        "preferred_currency": saved_currency,
        "is_clear": result.is_clear,
        "clarifying_questions": result.questions if not result.is_clear else [],
        "clarified_request": state["raw_request"],
        "plan_approved": False,
        "retry_count": 0,
        "search_broadened": False,
        "postings": [],
        "batch_results": [],
        "errors": [],
    }


def clarify_node(state: ScoutState) -> Dict[str, Any]:
    user_reply = interrupt({
        "type": "clarification",
        "message": "Please clarify a few details before I search the job market:",
        "questions": state["clarifying_questions"],
    })

    answers = user_reply if isinstance(user_reply, list) else [str(user_reply)]
    combined = (
        f"Original request: {state['raw_request']}\n"
        f"Clarifying questions: {state['clarifying_questions']}\n"
        f"User answers: {answers}"
    )
    return {
        "user_answers": answers,
        "clarified_request": combined,
        "is_clear": True,
    }


def plan_search_node(state: ScoutState) -> Dict[str, Any]:
    pref_note = (
        f"Preferred currency context: {state['preferred_currency']}."
        if state.get("preferred_currency")
        else ""
    )
    prompt = (
        "Create a concise job search plan from the hiring request. "
        "Provide 2-3 realistic job title variants, the target city/location, the 2-letter Adzuna country_code "
        "('in' for India, 'us' for USA, 'gb' for UK, 'ca' for Canada, 'au' for Australia), and days_old=30. "
        f"{pref_note}"
    )
    plan: SearchPlan = invoke_structured_with_retry(
        SearchPlan,
        [
            SystemMessage(content=prompt),
            HumanMessage(content=state["clarified_request"]),
        ],
    )

    return {"search_plan": plan.model_dump()}


def review_plan_node(state: ScoutState, store: Optional[BaseStore] = None) -> Dict[str, Any]:
    decision = interrupt({
        "type": "plan_review",
        "message": "Review or edit the search plan before fetching job postings:",
        "search_plan": state["search_plan"],
        "preferred_currency": state.get("preferred_currency"),
    })

    plan = dict(state["search_plan"])
    preferred_currency = state.get("preferred_currency")

    if isinstance(decision, dict):
        if "title_variants" in decision and decision["title_variants"]:
            plan["title_variants"] = decision["title_variants"]
        if "location" in decision and decision["location"]:
            plan["location"] = decision["location"]
        if "country_code" in decision and decision["country_code"]:
            plan["country_code"] = decision["country_code"]
        if "days_old" in decision and decision["days_old"]:
            plan["days_old"] = int(decision["days_old"])
        if decision.get("preferred_currency"):
            preferred_currency = str(decision["preferred_currency"]).upper()
            if store is not None:
                user_id = state.get("user_id") or "default_csm"
                existing = store.get(("preferences", user_id), "settings")
                merged_prefs = dict(existing.value) if (existing and existing.value) else {}
                merged_prefs["preferred_currency"] = preferred_currency
                store.put(("preferences", user_id), "settings", merged_prefs)

    return {
        "search_plan": plan,
        "plan_approved": True,
        "preferred_currency": preferred_currency,
    }


def fetch_postings_node(state: ScoutState) -> Dict[str, Any]:
    plan = state["search_plan"]
    llm_with_tools = get_llm().bind_tools([search_adzuna_jobs])

    instruction = (
        f"Call `search_adzuna_jobs` for these title variants: {plan['title_variants']} "
        f"in location='{plan['location']}', country_code='{plan['country_code']}', "
        f"max_days_old={plan['days_old']}. Call the tool once per title variant."
    )
    ai_msg = llm_with_tools.invoke([HumanMessage(content=instruction)])

    collected = list(state.get("postings", []))
    errors = list(state.get("errors", []))

    if ai_msg.tool_calls:
        for tc in ai_msg.tool_calls:
            tool_out = search_adzuna_jobs.invoke(tc["args"])
            if tool_out.get("error"):
                errors.append(tool_out["error"])
            collected.extend(tool_out.get("postings", []))
    else:
        for title in plan["title_variants"]:
            tool_out = search_adzuna_jobs.invoke({
                "query": title,
                "location": plan["location"],
                "country_code": plan["country_code"],
                "max_days_old": plan["days_old"],
            })
            if tool_out.get("error"):
                errors.append(tool_out["error"])
            collected.extend(tool_out.get("postings", []))

    unique_postings = deduplicate_postings(collected)
    return {"postings": unique_postings, "errors": errors}


def broaden_search_node(state: ScoutState) -> Dict[str, Any]:
    plan = dict(state["search_plan"])
    retry_num = state.get("retry_count", 0) + 1

    if retry_num == 1:
        plan["days_old"] = 60
        first_title = plan["title_variants"][0]
        simplified = first_title.split()[-1] if len(first_title.split()) > 1 else first_title
        if simplified not in plan["title_variants"]:
            plan["title_variants"].append(simplified)
    else:
        plan["days_old"] = 90
        country_map = {"in": "India", "us": "United States", "gb": "UK", "ca": "Canada", "au": "Australia"}
        plan["location"] = country_map.get(plan["country_code"], plan["location"])

    return {
        "search_plan": plan,
        "retry_count": retry_num,
        "search_broadened": True,
    }


def compute_numeric_stats(
    postings: List[Dict[str, Any]],
    country_code: str,
    override_currency: Optional[str] = None,
) -> Dict[str, Any]:
    currency_map = {"in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD"}
    currency = override_currency or currency_map.get(country_code, "USD")

    annual_salaries = []
    for p in postings:
        s_min = p.get("salary_min")
        s_max = p.get("salary_max")
        vals = [v for v in (s_min, s_max) if isinstance(v, (int, float)) and v > 0]
        if not vals:
            continue
        mid = sum(vals) / len(vals)
        if mid < 500:
            mid = mid * 2080
        annual_salaries.append(mid)

    annual_salaries.sort()
    n_sal = len(annual_salaries)
    total = len(postings)
    disclosure_pct = round((n_sal / total) * 100, 1) if total else 0.0

    if n_sal >= 4:
        q1 = statistics.quantiles(annual_salaries, n=4)[0]
        median = statistics.median(annual_salaries)
        q3 = statistics.quantiles(annual_salaries, n=4)[2]
    elif n_sal > 0:
        q1 = annual_salaries[0]
        median = statistics.median(annual_salaries)
        q3 = annual_salaries[-1]
    else:
        q1 = median = q3 = None

    return {
        "total_postings": total,
        "disclosed_count": n_sal,
        "disclosure_pct": disclosure_pct,
        "currency": currency,
        "period": "annual",
        "p25": round(q1, 2) if q1 else None,
        "median": round(median, 2) if median else None,
        "p75": round(q3, 2) if q3 else None,
    }


def prepare_analysis_node(state: ScoutState) -> Dict[str, Any]:
    postings = state["postings"]
    country_code = state["search_plan"]["country_code"]
    stats = compute_numeric_stats(
        postings,
        country_code,
        override_currency=state.get("preferred_currency"),
    )
    return {"computed_stats": stats, "batch_results": []}


def fan_out_batches(state: ScoutState):
    postings = state.get("postings", [])
    if not postings:
        return [Send("merge_analysis", {})]

    batches = [postings[i : i + BATCH_SIZE] for i in range(0, len(postings), BATCH_SIZE)]
    total_batches = len(batches)
    return [
        Send(
            "analyse_batch",
            {
                "batch_index": idx + 1,
                "total_batches": total_batches,
                "batch_postings": batch,
            },
        )
        for idx, batch in enumerate(batches)
    ]


def analyse_batch_node(payload: Dict[str, Any]) -> Dict[str, Any]:
    batch = payload["batch_postings"]
    idx = payload["batch_index"]
    total_batches = payload["total_batches"]

    compact_batch = [
        {
            "title": p["title"],
            "company": p["company"],
            "location": p["location"],
            "created": p["created"][:10],
            "snippet": p["description"][:600],
        }
        for p in batch
    ]

    prompt = (
        "Extract skills and employer counts from this batch of job postings.\n"
        "Rules:\n"
        "1. Merge spelling variants into one canonical skill name (e.g., 'Postgres' -> 'PostgreSQL', "
        "'JS' -> 'JavaScript', 'PowerBI' -> 'Power BI').\n"
        "2. Count each skill at most ONCE per job posting.\n"
        "3. Count postings per company accurately."
    )

    res: BatchAnalysis = invoke_structured_with_retry(
        BatchAnalysis,
        [
            SystemMessage(content=prompt),
            HumanMessage(content=f"Batch {idx}/{total_batches} postings:\n{json.dumps(compact_batch)}"),
        ],
    )
    return {"batch_results": [res.model_dump()]}


def merge_analysis_node(state: ScoutState) -> Dict[str, Any]:
    return {"computed_stats": state.get("computed_stats")}


def write_brief_node(state: ScoutState) -> Dict[str, Any]:
    merged_skills: Dict[str, int] = {}
    merged_employers: Dict[str, int] = {}
    for b in state.get("batch_results", []):
        for skill, cnt in b.get("skill_counts", {}).items():
            merged_skills[skill] = merged_skills.get(skill, 0) + cnt
        for emp, cnt in b.get("top_employers", {}).items():
            merged_employers[emp] = merged_employers.get(emp, 0) + cnt

    top_skills = sorted(merged_skills.items(), key=lambda x: x[1], reverse=True)[:12]
    top_employers = sorted(merged_employers.items(), key=lambda x: x[1], reverse=True)[:8]

    evidence_bundle = {
        "clarified_request": state["clarified_request"],
        "search_plan": state["search_plan"],
        "search_broadened": state["search_broadened"],
        "preferred_currency": state.get("preferred_currency"),
        "questions_asked": state.get("clarifying_questions", []),
        "user_answers": state.get("user_answers", []),
        "numeric_stats": state["computed_stats"],
        "top_skills_with_posting_counts": top_skills,
        "top_employers_with_posting_counts": top_employers,
        "api_errors": state.get("errors", []),
    }

    prompt = (
        "Write an evidence-backed Talent Market Brief for a Customer Success Manager to share with a client.\n"
        "Strict grounding rules:\n"
        "- Every number in your insights MUST come directly from the provided evidence bundle.\n"
        "- Confidence tag thresholds: High (>= 30 supporting postings), Medium (10-29 postings), Low (< 10 postings).\n"
        "- If salary data is missing (median is None), state that explicitly and recommend pay based on role norms with a Low confidence note.\n"
        "- If search_broadened is True or total_postings is low, note that in run_notes.assumptions_made.\n"
        "- Hiring outlook must be exactly one of: 'Favourable', 'Competitive', or 'Hard to fill' with a one-line reason."
    )

    brief: MarketBrief = invoke_structured_with_retry(
        MarketBrief,
        [
            SystemMessage(content=prompt),
            HumanMessage(content=json.dumps(evidence_bundle, indent=2)),
        ],
    )

    brief_dict = brief.model_dump()
    md = format_brief_markdown(brief)
    return {"brief_json": brief_dict, "brief_markdown": md}


def format_brief_markdown(brief: MarketBrief) -> str:
    def _fmt_postings(n: int) -> str:
        return "1 posting" if n == 1 else f"{n} postings"

    insights_md = "\n".join(
        f"- **[{item.confidence} Confidence | {_fmt_postings(item.supporting_postings)}]** {item.finding}"
        for item in brief.insights
    )
    skills_md = ", ".join(brief.recommendations.top_skills_to_lead_with)
    questions_md = "; ".join(brief.run_notes.questions_asked) if brief.run_notes.questions_asked else "None (request was clear)"
    answers_md = "; ".join(brief.run_notes.user_answers) if brief.run_notes.user_answers else "N/A"
    assumptions_md = "\n".join(f"  - {a}" for a in brief.run_notes.assumptions_made) or "  - None"

    return f"""# Talent Market Brief: {brief.role} ({brief.location})

## Summary
{brief.summary}

## Hiring Outlook
**{brief.hiring_outlook}** — {brief.outlook_reason}

## Key Market Insights
{insights_md}

## Recommendations
- **Suggested Job Title:** {brief.recommendations.suggested_job_title}
- **Recommended Salary Band:** {brief.recommendations.salary_band}
- **Top Skills to Lead With:** {skills_md}

## Run Notes & Methodology
- **Postings Analysed:** {_fmt_postings(brief.run_notes.postings_analysed)}
- **Clarifying Questions Asked:** {questions_md}
- **User Answers:** {answers_md}
- **Assumptions & Caveats:**
{assumptions_md}
"""


def route_after_intake(state: ScoutState) -> str:
    return "plan_search" if state["is_clear"] else "clarify"


def route_after_fetch(state: ScoutState) -> str:
    count = len(state.get("postings", []))
    retries = state.get("retry_count", 0)
    if count < MIN_POSTINGS_THRESHOLD and retries < MAX_RETRIES:
        return "broaden_search"
    return "prepare_analysis"


def build_graph(enable_plan_review: bool = False):
    builder = StateGraph(ScoutState)
    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("review_plan", review_plan_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("prepare_analysis", prepare_analysis_node)
    builder.add_node("analyse_batch", analyse_batch_node)
    builder.add_node("merge_analysis", merge_analysis_node)
    builder.add_node("write_brief", write_brief_node)
    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "plan_search")
    if enable_plan_review:
        builder.add_edge("plan_search", "review_plan")
        builder.add_edge("review_plan", "fetch_postings")
    else:
        builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {"broaden_search": "broaden_search", "prepare_analysis": "prepare_analysis"},
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_conditional_edges("prepare_analysis", fan_out_batches, ["analyse_batch", "merge_analysis"])
    builder.add_edge("analyse_batch", "merge_analysis")
    builder.add_edge("merge_analysis", "write_brief")
    builder.add_edge("write_brief", END)
    checkpointer = MemorySaver()
    store = InMemoryStore()
    return builder.compile(checkpointer=checkpointer, store=store)
