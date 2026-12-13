Talent Market Scout Agent (Full Feature Set)
Built with LangGraph and LangChain using Gemini + Adzuna Jobs API.
Included Features
Core Graph & State (`schemas.py`, `graph.py`): Typed `ScoutState`, `MemorySaver` checkpointer, conditional routing for clarification and retry broadening (max 2 retries), `@tool` Adzuna fetcher, deduplication, and Pydantic structured outputs.
Minimal Streamlit UI (`app_ui.py`): Handles `interrupt()` pauses and resumes via `Command(resume=...)` on the same `thread_id`.
Optional Second Pause (`review_plan`): Lets the user approve or edit `title_variants`, `location`, and `days_old` before fetching.
Parallel Batch Analysis (`Send` API): Fans out batches of 50 postings across `analyse_batch` workers and merges via `operator.add`.
Retry + Model Fallback: Retries structured calls and falls back to a secondary Gemini model if needed.
Long-Term Memory (`InMemoryStore`): Persists user preferences (such as `preferred_currency`) across runs by `user_id`.
Setup & Run
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Add GEMINI_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY
```
CLI mode: `python main.py`
Web UI mode: `streamlit run app_ui.py`
