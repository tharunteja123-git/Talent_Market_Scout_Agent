import json
import os
import statistics
from typing import List, Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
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
from tools import search_adzuna_jobs, deduplicate_postings

# Configuration thresholds
MIN_POSTINGS_THRESHOLD = 15
MAX_RETRIES = 2
BATCH_SIZE = 50



def get_llm(temperature: float = 0.0):
    return ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=temperature,
        google_api_key=os.getenv("GEMINI_API_KEY")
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

def plan_search_node(state: ScoutState) -> Dict[str, Any]:
    llm = get_llm()
    structured_llm = llm.with_structured_output(SearchPlan)

    prompt = (
        "Create a concise job search plan from the hiring request. "
        "Provide 2-3 realistic job title variants, the target city/location, the 2-letter Adzuna country_code "
        "('in' for India, 'us' for USA, 'gb' for UK, 'ca' for Canada, 'au' for Australia), and days_old=30."
    )
    plan: SearchPlan = structured_llm.invoke([
        SystemMessage(content=prompt),
        HumanMessage(content=state["clarified_request"]),
    ])

    return {"search_plan": plan.model_dump()}

# --- NODE 4: Fetch Postings via Bound Tool ---
def fetch_postings_node(state: ScoutState) -> Dict[str, Any]:
    plan = state["search_plan"]
    llm_with_tools = get_llm().bind_tools([search_adzuna_jobs])

    # Let the model construct tool calls for the planned title variants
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
        # Fallback direct invocation if model skipped tool call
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


# --- NODE 5: Broaden Search (Retry Loop) ---
def broaden_search_node(state: ScoutState) -> Dict[str, Any]:
    plan = dict(state["search_plan"])
    retry_num = state.get("retry_count", 0) + 1

    if retry_num == 1:
        # Retry 1: Extend recency window from 30 to 60 days and broaden title slightly
        plan["days_old"] = 60
        first_title = plan["title_variants"][0]
        simplified = first_title.split()[-1] if len(first_title.split()) > 1 else first_title
        if simplified not in plan["title_variants"]:
            plan["title_variants"].append(simplified)
    else:
        # Retry 2: Expand to wider region/country and 90-day window
        plan["days_old"] = 90
        country_map = {"in": "India", "us": "United States", "gb": "UK", "ca": "Canada", "au": "Australia"}
        plan["location"] = country_map.get(plan["country_code"], plan["location"])

    return {
        "search_plan": plan,
        "retry_count": retry_num,
        "search_broadened": True,
    }


# --- Helper: Deterministic Compensation & Volume Stats ---
def compute_numeric_stats(postings: List[Dict[str, Any]], country_code: str) -> Dict[str, Any]:
    currency_map = {"in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD"}
    currency = currency_map.get(country_code, "USD")

    annual_salaries = []
    for p in postings:
        s_min = p.get("salary_min")
        s_max = p.get("salary_max")
        vals = [v for v in (s_min, s_max) if isinstance(v, (int, float)) and v > 0]
        if not vals:
            continue
        mid = sum(vals) / len(vals)
        # Normalize hourly rates (< 500) to annual (2,080 hrs/year)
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


# --- NODE 6: Analyse Market in Batches ---
def analyse_node(state: ScoutState) -> Dict[str, Any]:
    postings = state["postings"]
    country_code = state["search_plan"]["country_code"]
    stats = compute_numeric_stats(postings, country_code)

    if not postings:
        return {"batch_results": [], "computed_stats": stats}

    llm = get_llm()
    structured_llm = llm.with_structured_output(BatchAnalysis)

    # Split into batches of BATCH_SIZE (safely handles >200 postings within context window)
    batches = [postings[i : i + BATCH_SIZE] for i in range(0, len(postings), BATCH_SIZE)]
    batch_outputs = []

    for idx, batch in enumerate(batches):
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
            "Extract skills and employer counts from this batch of job postings."
            "Rules:"
            "1. Merge spelling variants into one canonical skill name (e.g., 'Postgres' -> 'PostgreSQL', "
            "'JS' -> 'JavaScript', 'PowerBI' -> 'Power BI')."
            "2. Count each skill at most ONCE per job posting."
            "3. Count postings per company accurately."
        )
        res: BatchAnalysis = structured_llm.invoke([SystemMessage(content=prompt),HumanMessage(content=f"Batch {idx + 1}/{len(batches)} postings:{json.dumps(compact_batch)}"),
        ])
        batch_outputs.append(res.model_dump())

    return {"batch_results": batch_outputs, "computed_stats": stats}


# --- NODE 7: Write Structured Brief (JSON + Markdown) ---
def write_brief_node(state: ScoutState) -> Dict[str, Any]:
    llm = get_llm(temperature=0.1)
    structured_llm = llm.with_structured_output(MarketBrief)

    # Merge skill & employer counts across batches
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
        "questions_asked": state.get("clarifying_questions", []),
        "user_answers": state.get("user_answers", []),
        "numeric_stats": state["computed_stats"],
        "top_skills_with_posting_counts": top_skills,
        "top_employers_with_posting_counts": top_employers,
        "api_errors": state.get("errors", []),
    }

    prompt = (
        "Write an evidence-backed Talent Market Brief for a Customer Success Manager to share with a client."
        "Strict grounding rules:"
        "- Every number in your insights MUST come directly from the provided evidence bundle."
        "- Confidence tag thresholds: High (>= 30 supporting postings), Medium (10-29 postings), Low (< 10 postings)."
        "- If salary data is missing (median is None), state that explicitly and recommend pay based on role norms with a Low confidence note."
        "- If search_broadened is True or total_postings is low, note that in run_notes.assumptions_made."
        "- Hiring outlook must be exactly one of: 'Favourable', 'Competitive', or 'Hard to fill' with a one-line reason."
    )

    brief: MarketBrief = structured_llm.invoke([
        SystemMessage(content=prompt),
        HumanMessage(content=json.dumps(evidence_bundle, indent=2)),
    ])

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


# --- Routing Functions (Conditional Edges) ---

def route_after_intake(state: ScoutState) -> str:
    return "plan_search" if state["is_clear"] else "clarify"


def route_after_fetch(state: ScoutState) -> str:
    count = len(state.get("postings", []))
    retries = state.get("retry_count", 0)
    if count < MIN_POSTINGS_THRESHOLD and retries < MAX_RETRIES:
        return "broaden_search"
    return "analyse"


# --- Build & Compile the StateGraph ---

def build_graph():
    builder = StateGraph(ScoutState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyse", analyse_node)
    builder.add_node("write_brief", write_brief_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {"broaden_search": "broaden_search", "analyse": "analyse"},
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyse", "write_brief")
    builder.add_edge("write_brief", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)
