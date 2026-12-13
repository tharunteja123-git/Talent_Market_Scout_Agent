from typing import List, Optional, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field



class ClarificationCheck(BaseModel):
    """Determines whether a hiring request is specific enough to search."""
    is_clear: bool = Field(
        description="True if role and specific location are clear; False if ambiguous (e.g., generic 'Engineer' or whole state 'Texas')."
    )
    questions: List[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 short, targeted clarifying questions if is_clear is False."
    )


class SearchPlan(BaseModel):
    """Search parameters derived from the user's request."""
    title_variants: List[str] = Field(
        description="2 to 3 realistic job title search queries (e.g., ['Data Analyst', 'Business Data Analyst'])."
    )
    location: str = Field(description="City, region, or country for the search.")
    country_code: Literal["in", "us", "gb", "ca", "au"] = Field(
        default="in",
        description="2-letter Adzuna country code ('in' for India, 'us' for United States, 'gb' for UK, etc.)."
    )
    days_old: int = Field(default=30, description="How recent postings should be in days.")


class BatchAnalysis(BaseModel):
    """Structured extraction from a batch of job postings."""
    normalized_skills: List[str] = Field(
        description="Canonical skill names found in this batch (merge variants like 'Postgres' -> 'PostgreSQL')."
    )
    skill_counts: dict[str, int] = Field(
        description="Count of postings in this batch mentioning each canonical skill (counted at most once per posting)."
    )
    top_employers: dict[str, int] = Field(
        description="Company name -> number of postings in this batch."
    )
    key_observations: List[str] = Field(
        description="2-3 concise factual patterns observed in this batch."
    )


class InsightItem(BaseModel):
    finding: str = Field(description="Specific, data-backed market finding.")
    confidence: Literal["High", "Medium", "Low"] = Field(
        description="High (>=30 postings & consistent), Medium (10-29 postings or mixed), Low (<10 postings)."
    )
    supporting_postings: int = Field(description="Exact count of postings backing this insight.")


class Recommendations(BaseModel):
    suggested_job_title: str
    salary_band: str = Field(description="Recommended compensation band with currency and period (e.g., annual).")
    top_skills_to_lead_with: List[str] = Field(description="Top 5 skills to highlight at the top of the JD.")


class RunNotes(BaseModel):
    questions_asked: List[str]
    user_answers: List[str]
    postings_analysed: int
    assumptions_made: List[str]


class MarketBrief(BaseModel):
    """Final structured market brief produced by the agent."""
    role: str
    location: str
    summary: str = Field(description="2-3 sentences summarizing the market for this role and location.")
    insights: List[InsightItem]
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One-line reason justifying the hiring outlook.")
    run_notes: RunNotes



class ScoutState(TypedDict):
    # Input & clarification
    raw_request: str
    clarified_request: str
    is_clear: bool
    clarifying_questions: List[str]
    user_answers: List[str]

    # Search planning & fetching
    search_plan: Optional[dict]
    postings: List[dict]
    retry_count: int
    search_broadened: bool

    batch_results: List[dict]
    computed_stats: Optional[dict]
    brief_json: Optional[dict]
    brief_markdown: str
    errors: List[str]
