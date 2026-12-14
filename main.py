import time
import uuid
import json
from dotenv import load_dotenv
from langgraph.types import Command
from graph import build_graph


def run_scout():
    load_dotenv()
    app = build_graph()

    print("=== Talent Market Scout Agent ===")
    user_query = input("Enter hiring request (e.g., 'Data Analyst, Bangalore' or 'Engineer, Texas'): ").strip()
    if not user_query:
        print("Empty request. Exiting.")
        return

    start_time = time.perf_counter()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    result = app.invoke({"raw_request": user_query}, config=config)

    # Check if graph paused at Step 2 
    snapshot = app.get_state(config)
    while snapshot.next:
        interrupt_payload = snapshot.tasks[0].interrupts[0].value
        print("[Agent Needs Clarification]")
        print(interrupt_payload["message"])
        for idx, q in enumerate(interrupt_payload["questions"], 1):
            print(f"  {idx}. {q}")

        answer = input("Your answer: ").strip()
        result = app.invoke(Command(resume=answer), config=config)
        snapshot = app.get_state(config)

    elapsed_sec = round(time.perf_counter() - start_time, 2)
    postings_count = len(result.get("postings", []))
    print("" + "=" * 60)
    print(result["brief_markdown"])
    print("=" * 60)
    print(f"Completed analysis of {postings_count} postings in {elapsed_sec}s")

    # Save outputs to disk
    with open("latest_brief.json", "w", encoding="utf-8") as f:
        json.dump(result["brief_json"], f, indent=2)
    with open("latest_brief.md", "w", encoding="utf-8") as f:
        f.write(result["brief_markdown"])
    print("Saved output to latest_brief.json and latest_brief.md")

if __name__ == "__main__":
    run_scout()