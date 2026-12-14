import uuid
import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command
from graph import build_graph

load_dotenv()

st.set_page_config(page_title="Talent Market Scout Agent", layout="wide")
st.title("Talent Market Scout Agent")
st.caption("Human-in-the-loop market brief generator with LangGraph, Gemini & Adzuna")

with st.sidebar:
    st.header("Session & Preferences")
    user_id = st.text_input("CSM / User ID", value=st.session_state.get("user_id", "csm_1"))
    preferred_currency = st.selectbox(
        "Preferred Display Currency",
        options=["", "INR", "USD", "GBP", "CAD", "AUD"],
        index=0,
        help="Saved to LangGraph Store across runs for this CSM / User ID.",
    )
    enable_plan_review = st.checkbox("Enable Second Pause (Approve/Edit Search Plan)", value=False)

    if st.button("Reset Session"):
        for k in ["app", "thread_id", "result", "paused_payload"]:
            st.session_state.pop(k, None)
        st.rerun()

if "app" not in st.session_state or st.session_state.get("review_flag") != enable_plan_review:
    st.session_state.app = build_graph(enable_plan_review=enable_plan_review)
    st.session_state.review_flag = enable_plan_review

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

config = {"configurable": {"thread_id": st.session_state.thread_id}}

raw_request = st.text_input(
    "Hiring Request",
    placeholder="e.g., Data Analyst, Bangalore or Engineer, Texas",
)

if st.button("Run Scout Agent", type="primary") and raw_request.strip():
    st.session_state.user_id = user_id
    st.session_state.result = None
    payload = {"raw_request": raw_request.strip(), "user_id": user_id}
    if preferred_currency:
        payload["preferred_currency"] = preferred_currency

    res = st.session_state.app.invoke(payload, config=config)
    snap = st.session_state.app.get_state(config)
    if snap.next:
        st.session_state.paused_payload = snap.tasks[0].interrupts[0].value
    else:
        st.session_state.paused_payload = None
        st.session_state.result = res
    st.rerun()

paused = st.session_state.get("paused_payload")
if paused:
    ptype = paused.get("type", "clarification")
    st.warning(paused.get("message", "Action required to continue."))

    if ptype == "clarification":
        with st.form("clarify_form"):
            for idx, q in enumerate(paused.get("questions", []), 1):
                st.write(f"**Q{idx}:** {q}")
            ans = st.text_input("Your clarification answer")
            submitted = st.form_submit_button("Resume Agent")
            if submitted:
                res = st.session_state.app.invoke(Command(resume=ans), config=config)
                snap = st.session_state.app.get_state(config)
                st.session_state.paused_payload = snap.tasks[0].interrupts[0].value if snap.next else None
                if not snap.next:
                    st.session_state.result = res
                st.rerun()

    elif ptype == "plan_review":
        plan = paused.get("search_plan", {})
        with st.form("plan_form"):
            titles_str = st.text_input("Title Variants (comma-separated)", value=", ".join(plan.get("title_variants", [])))
            loc_str = st.text_input("Location", value=plan.get("location", ""))
            days_val = st.number_input("Max Days Old", min_value=1, max_value=180, value=int(plan.get("days_old", 30)))
            curr_val = st.selectbox("Save Preferred Currency", options=["", "INR", "USD", "GBP", "CAD", "AUD"], index=0)
            submitted = st.form_submit_button("Approve & Fetch Postings")
            if submitted:
                resume_data = {
                    "approved": True,
                    "title_variants": [t.strip() for t in titles_str.split(",") if t.strip()],
                    "location": loc_str.strip(),
                    "days_old": int(days_val),
                }
                if curr_val:
                    resume_data["preferred_currency"] = curr_val
                res = st.session_state.app.invoke(Command(resume=resume_data), config=config)
                snap = st.session_state.app.get_state(config)
                st.session_state.paused_payload = snap.tasks[0].interrupts[0].value if snap.next else None
                if not snap.next:
                    st.session_state.result = res
                st.rerun()

final_res = st.session_state.get("result")
if final_res and final_res.get("brief_markdown"):
    st.markdown("---")
    st.markdown(final_res["brief_markdown"])
    with st.expander("View Structured JSON Brief"):
        st.json(final_res.get("brief_json", {}))