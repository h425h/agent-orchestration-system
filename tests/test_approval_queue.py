from agents.approval_queue import ReviewDecision, approval_queue
from agents.escalation import ApprovalLevel, EscalationReason


def test_ticket_keeps_its_context_and_records_the_decision():
    ticket = approval_queue.enqueue(
        thread_id="t", level=ApprovalLevel.APPROVE_PLAN, reason=EscalationReason.USER_REQUESTED,
        description="needs sign-off", context={"task": "x", "plan": {"subtasks": []}},
    )
    assert approval_queue.get_pending_tickets() == [ticket]
    approval_queue.resolve_ticket(ticket.ticket_id, ReviewDecision.APPROVED, feedback="ok")
    done = approval_queue.get_ticket(ticket.ticket_id)
    assert (done.status, done.decision, done.human_feedback) == ("resolved", ReviewDecision.APPROVED, "ok")
    assert done.context["task"] == "x"
    assert approval_queue.get_pending_tickets() == []
