# agents/resumption.py
"""Record a person's decision and carry the paused run on from where it stopped."""
from typing import Any, Dict, List, Optional

from langgraph.types import Command

from agents.approval_queue import ReviewDecision, approval_queue
from agents.state import ExecutionPlan


def pending_ticket_ids(app: Any, config: Dict[str, Any]) -> List[str]:
    """Tickets the checkpointed run is waiting on right now."""
    return [i.value["ticket_id"] for task in app.get_state(config).tasks for i in task.interrupts]


def resume_with_human_decision(
    app: Any,
    config: Dict[str, Any],
    ticket_id: str,
    decision: ReviewDecision,
    feedback: Optional[str] = None,
    modified_plan: Optional[Dict[str, Any]] = None,
    modified_output: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolve one ticket and run the graph until it finishes or reaches the next decision.
    Returns the new state. The decision applies to this ticket only.
    """
    ticket = approval_queue.get_ticket(ticket_id)
    if ticket is None:
        raise KeyError(f"Ticket {ticket_id} not found in approval queue.")
    if ticket.thread_id != config["configurable"]["thread_id"]:
        raise ValueError(f"Ticket {ticket_id} belongs to run '{ticket.thread_id}'.")
    if ticket_id not in pending_ticket_ids(app, config):
        raise ValueError(f"Run '{ticket.thread_id}' is not waiting on ticket {ticket_id}.")
    if modified_plan:
        ExecutionPlan(**modified_plan)  # refuse a broken edit before the ticket is used up

    approval_queue.resolve_ticket(ticket_id, decision, feedback, modified_output, modified_plan)
    answer = {"decision": decision.value, "feedback": feedback,
              "modified_plan": modified_plan, "modified_output": modified_output}
    for _ in app.stream(Command(resume=answer), config=config):
        pass
    return dict(app.get_state(config).values)
