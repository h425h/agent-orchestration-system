# agents/escalation.py
import re
from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

from agents.state import AgentState


class ApprovalLevel(str, Enum):
    NOTIFY = "notify"                  # Informational alert; graph proceeds
    APPROVE_PLAN = "approve_plan"      # Pause before executing any subtask
    APPROVE_ACTION = "approve_action"  # Pause before executing a specific specialist/tool step
    TAKE_OVER = "take_over"            # Specialist stands down; human supplies result


class EscalationReason(str, Enum):
    LOW_PLAN_CONFIDENCE = "low_plan_confidence"
    REPEATED_SUBTASK_FAILURE = "repeated_subtask_failure"
    SENSITIVE_OPERATION = "sensitive_operation"
    LOW_QUALITY_SCORE = "low_quality_score"
    REVIEWER_UNSURE = "reviewer_unsure"
    BLOCKED_BY_POLICY = "blocked_by_policy"
    USER_REQUESTED = "user_requested"


class EscalationRequest(BaseModel):
    """Payload packaged when an execution pause is requested."""
    subtask_id: Optional[str] = Field(default=None, description="Subtask requesting escalation")
    level: ApprovalLevel = Field(description="Severity/depth of approval required")
    reason: EscalationReason = Field(description="Trigger reason")
    description: str = Field(description="Explanation for why human intervention is required")
    context: Dict[str, Any] = Field(default_factory=dict, description="Snapshot context for reviewer")


class EscalationPolicy:
    """Evaluates task context and agent state against HITL escalation criteria."""

    SENSITIVE_KEYWORDS = {
        "delete", "drop table", "rm -rf", "truncate", "transfer", "pay",
        "email", "post", "publish", "send", "credential", "api_key", "secret"
    }

    NON_ACTING_SPECIALISTS = {"researcher", "writer", "analyst"}

    CONFIDENCE_THRESHOLD = 0.70
    QUALITY_SCORE_THRESHOLD = 6.0

    @classmethod
    def check_plan_escalation(cls, state: AgentState) -> Optional[EscalationRequest]:
        """Evaluates whether the supervisor's plan requires human sign-off."""
        plan = state.get("plan") or {}
        confidence = plan.get("confidence", 1.0)
        task_text = state.get("task", "").lower()

        # #1. Check explicit user request
        if state.get("require_human_approval"):
            return EscalationRequest(
                level=ApprovalLevel.APPROVE_PLAN,
                reason=EscalationReason.USER_REQUESTED,
                description="User explicitly configured task to require plan approval prior to start.",
                context={"task": state.get("task"), "plan": plan}
            )

        # #2. Check plan confidence score
        if confidence < cls.CONFIDENCE_THRESHOLD:
            return EscalationRequest(
                level=ApprovalLevel.APPROVE_PLAN,
                reason=EscalationReason.LOW_PLAN_CONFIDENCE,
                description=f"Supervisor plan confidence ({confidence:.2f}) is below threshold ({cls.CONFIDENCE_THRESHOLD}).",
                context={"confidence": confidence, "plan": plan}
            )

        # #3. Sensitive-operation keywords. Only specialists that can act on the world are
        # screened: the researcher only reads and the writer only produces text, so words like
        # "publish-subscribe" or "published reports" in their descriptions are harmless.
        # Unknown or missing specialists are screened (fail safe).
        subtasks = plan.get("subtasks", [])
        screened = [st for st in subtasks if st.get("specialist") not in cls.NON_ACTING_SPECIALISTS]

        if screened or not subtasks:
            task_match = _SENSITIVE_RE.search(task_text)
            if task_match:
                return EscalationRequest(
                    level=ApprovalLevel.APPROVE_ACTION,
                    reason=EscalationReason.SENSITIVE_OPERATION,
                    description=f"Task text contains sensitive operation '{task_match.group(0)}' requiring confirmation.",
                    context={"matched": task_match.group(0), "task": state.get("task")}
                )

        for subtask in screened:
            match = _SENSITIVE_RE.search(subtask.get("description", "").lower())
            if match:
                return EscalationRequest(
                    subtask_id=subtask.get("id"),
                    level=ApprovalLevel.APPROVE_ACTION,
                    reason=EscalationReason.SENSITIVE_OPERATION,
                    description=f"Subtask '{subtask.get('id')}' contains sensitive operation '{match.group(0)}' requiring confirmation.",
                    context={"subtask": subtask, "matched": match.group(0)}
                )

        return None


# Whole-word match with simple inflections (delete/deleted/deleting, send/sends/sending).
# Deliberately conservative: a false positive costs a human click, a miss costs a destructive action.
_SENSITIVE_RE = re.compile(
    r"\b(?:"
    + "|".join(re.escape(k) for k in sorted(EscalationPolicy.SENSITIVE_KEYWORDS, key=len, reverse=True))
    + r")(?:s|es|ed|d|ing)?\b"
)
