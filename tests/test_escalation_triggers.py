"""When a plan needs a person before any work starts."""
import pytest

from agents.escalation import ApprovalLevel, EscalationPolicy, EscalationReason


def check(task="Summarise", confidence=0.9, description="Look things up", specialist="coder", ask=False):
    plan = {"confidence": confidence, "subtasks": [{"id": "t", "description": description, "specialist": specialist}]}
    return EscalationPolicy.check_plan_escalation({"task": task, "plan": plan, "require_human_approval": ask})


@pytest.mark.parametrize("options,level,reason", [
    ({"confidence": 0.55}, ApprovalLevel.APPROVE_PLAN, EscalationReason.LOW_PLAN_CONFIDENCE),
    ({"ask": True}, ApprovalLevel.APPROVE_PLAN, EscalationReason.USER_REQUESTED),
    ({"description": "Drop table users"}, ApprovalLevel.APPROVE_ACTION, EscalationReason.SENSITIVE_OPERATION),
])
def test_plans_that_pause(options, level, reason):
    found = check(**options)
    assert (found.level, found.reason) == (level, reason)


def test_an_ordinary_plan_does_not_pause():
    assert check() is None
