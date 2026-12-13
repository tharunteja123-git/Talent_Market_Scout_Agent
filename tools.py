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

     # Simple retry with backoff for transient rate limits / timeouts
    for attempt in range(2):
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(url, params=params)
                if resp.status_code == 429:
                    time.sleep(2)
                    continue
                resp.raise_for_status()
                data = resp.json()

            normalized = []
            for item in data.get("results", []):
                normalized.append({
                    "id": str(item.get("id", "")),
                    "title": item.get("title", "").strip(),
                    "company": item.get("company", {}).get("display_name", "Unknown").strip(),
                    "location": item.get("location", {}).get("display_name", location).strip(),
                    "created": item.get("created", ""),
                    "salary_min": item.get("salary_min"),
                    "salary_max": item.get("salary_max"),
                    "salary_is_predicted": item.get("salary_is_predicted", "0"),
                    "description": item.get("description", "")[:1500],
                    "redirect_url": item.get("redirect_url", ""),
                })

            return {
                "count": data.get("count", len(normalized)),
                "postings": normalized,
                "error": None,
            }
        except httpx.TimeoutException:
            if attempt == 1:
                return {"count": 0, "postings": [], "error": "Adzuna API timed out."}
        except httpx.HTTPError as exc:
            return {"count": 0, "postings": [], "error": f"Adzuna HTTP error: {exc}"}

    return {"count": 0, "postings": [], "error": "Adzuna rate limit exceeded."}


def deduplicate_postings(postings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Remove duplicates by job ID or normalized (title + company + location) signature."""
    seen_ids = set()
    seen_sigs = set()
    unique = []

    for p in postings:
        pid = p.get("id")
        sig = (
            p.get("title", "").lower().strip(),
            p.get("company", "").lower().strip(),
            p.get("location", "").lower().strip(),
        )
        if (pid and pid in seen_ids) or sig in seen_sigs:
            continue
        if pid:
            seen_ids.add(pid)
        seen_sigs.add(sig)
        unique.append(p)

    return unique
