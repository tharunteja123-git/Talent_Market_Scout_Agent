import uuid
import json
from dotenv import load_dotenv


def run_scout():
    load_dotenv()
    app = build_graph()

    print("=== Talent Market Scout Agent ===")
    user_query = input("Enter hiring request (e.g., 'Data Analyst, Bangalore' or 'Engineer, Texas'): ").strip()
    if not user_query:
        print("Empty request. Exiting.")
        return

if __name__ == "__main__":
    run_scout()