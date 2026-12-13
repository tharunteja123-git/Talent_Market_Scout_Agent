from typing import List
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