# ui/app.py
"""Review dashboard: `python cli.py ui`."""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st

from agents.approval_queue import ReviewDecision, approval_queue
from agents.escalation import ApprovalLevel
from main import resume_run
from ui.trace_explorer import render_trace_explorer

st.set_page_config(page_title="Agent review", layout="wide")

if st.sidebar.radio("Page", ["Decisions", "Traces, cost and replay"]) == "Traces, cost and replay":
    render_trace_explorer()
    st.stop()

st.title("Decisions waiting for you")

if "outcome" in st.session_state:
    kind, message, text = st.session_state.pop("outcome")
    (st.success if kind == "completed" else st.info)(message)
    if text:
        st.markdown(text)

tickets = approval_queue.get_pending_tickets()
if not tickets:
    st.write("Nothing is waiting. Runs pause here when a plan is risky or a result needs a person.")
    st.stop()

ticket = st.selectbox("Ticket", tickets, format_func=lambda t: f"{t.reason.value.replace('_', ' ')} in {t.thread_id}")
st.warning(ticket.description)
st.markdown(f"**Task:** {ticket.context.get('task', '')}")

is_plan = "plan" in ticket.context and "proposed_action" not in ticket.context
edited = st.text_area(
    "Plan" if is_plan else "Result",
    value=json.dumps(ticket.context["plan"], indent=2) if is_plan else ticket.context.get("proposed_action", ""),
    height=320, key=f"edit_{ticket.ticket_id}",
)
if not is_plan:
    st.caption(f"Reviewer score {ticket.context['reviewer_score']:.1f} out of 10 after "
               f"{ticket.context['attempts']} attempt(s)")
feedback = st.text_input("Feedback (needed if you want the agent to try again)", key=f"feedback_{ticket.ticket_id}")
limit = st.number_input("Spending limit for the rest of this run, in USD", 0.01, 5.0, 0.10, 0.01)


def decide(decision: ReviewDecision, **changes) -> None:
    try:
        with st.spinner("Carrying the run on"):
            result = resume_run(ticket.ticket_id, decision, feedback=feedback or None, max_usd=limit, **changes)
    except (KeyError, ValueError) as exc:
        st.error(str(exc.args[0]))
        return
    st.session_state["outcome"] = (result["status"], f"Run {ticket.thread_id}: {result['status'].replace('_', ' ')}",
                                   result["final_state"].get("final_output"))
    st.rerun()


approve, change, reject = st.columns(3)
if approve.button("Approve as it is", width="stretch"):
    decide(ReviewDecision.APPROVED)
if change.button("Use my edited version", width="stretch"):
    if is_plan:
        try:
            decide(ReviewDecision.MODIFIED, modified_plan=json.loads(edited))
        except json.JSONDecodeError as exc:
            st.error(f"The plan is not valid JSON: {exc}")
    else:
        taken = ticket.level == ApprovalLevel.TAKE_OVER
        decide(ReviewDecision.TAKEN_OVER if taken else ReviewDecision.MODIFIED, modified_output=edited)
if reject.button("Try again with my feedback" if feedback else "Reject and stop the run", width="stretch"):
    decide(ReviewDecision.REJECTED)
