import os
import time
import httpx
from typing import List, Dict, Any
from langchain_core.tools import tool


@tool
def search_adzuna_jobs(
    query: str,
    location: str,
    country_code: str = "in",
    max_days_old: int = 30,
    results_per_page: int = 50,
    page: int = 1,
) -> Dict[str, Any]:
    """
    Search live job postings from the Adzuna Jobs API.
    Returns a dictionary with 'count', 'postings' (normalized list), and optional 'error'.
    """
    app_id = os.getenv("ADZUNA_APP_ID")
    app_key = os.getenv("ADZUNA_APP_KEY")

    if not app_id or not app_key:
        return {
            "count": 0,
            "postings": [],
            "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment variables.",
        }

    url = f"https://api.adzuna.com/v1/api/jobs/{country_code.lower()}/search/{page}"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": query,
        "where": location,
        "max_days_old": max_days_old,
        "results_per_page": min(results_per_page, 50),
        "content-type": "application/json",
    }