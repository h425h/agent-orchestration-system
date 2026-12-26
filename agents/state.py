# agents/state.py
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from pydantic import BaseModel, Field, model_validator


class Subtask(BaseModel):
    """Represents an atomic subtask within the execution plan."""
    id: str = Field(description="Unique identifier for the subtask, e.g. 'task_1'")
    description: str = Field(description="Actionable goal of this subtask")
    specialist: Literal["researcher", "coder", "writer", "analyst"] = Field(
        description="Assigned specialist: 'researcher', 'coder', 'writer' or 'analyst'"
    )
    dependencies: List[str] = Field(
        default_factory=list,
        description="IDs of prerequisite subtasks that must complete first"
    )


class ExecutionPlan(BaseModel):
    """Structured plan produced by the Supervisor agent."""
    reasoning: str = Field(description="Decomposition logic and high-level strategy")
    estimated_complexity: str = Field(default="medium", description="low, medium, or high")
    confidence: float = Field(
        default=0.95, ge=0.0, le=1.0,
        description="Supervisor self-reported confidence in plan validity (0.0 - 1.0)"
    )
    subtasks: List[Subtask] = Field(description="Ordered list of subtasks", max_length=12)

    @model_validator(mode="after")
    def _validate_dependency_graph(self) -> "ExecutionPlan":
        """Reject plans the dispatcher could never finish: empty, duplicate ids,
        unknown or self dependencies, and dependency cycles."""
        if not self.subtasks:
            raise ValueError("plan must contain at least one subtask")

        ids = [t.id for t in self.subtasks]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate subtask ids: {duplicates}")

        known = set(ids)
        for t in self.subtasks:
            for dep in t.dependencies:
                if dep == t.id:
                    raise ValueError(f"subtask '{t.id}' depends on itself")
                if dep not in known:
                    raise ValueError(f"subtask '{t.id}' depends on unknown subtask '{dep}'")

        waves(self.subtasks)
        return self


def waves(subtasks: List[Any]) -> List[List[str]]:
    """Group subtasks into waves that can run at the same time. Raises ValueError on a cycle."""
    remaining = {t.id: set(t.dependencies) for t in subtasks}
    found = []
    while remaining:
        ready = [i for i, deps in remaining.items() if not deps]
        if not ready:
            raise ValueError(f"dependency cycle among subtasks: {sorted(remaining)}")
        found.append(ready)
        for i in ready:
            del remaining[i]
        for deps in remaining.values():
            deps.difference_update(ready)
    return found


def merge_results(old: Dict[str, dict], new: Dict[str, dict]) -> Dict[str, dict]:
    """Reducer: parallel workers write their own key, and a later attempt replaces an earlier one."""
    return {**(old or {}), **(new or {})}


class AgentState(TypedDict, total=False):
    """The shared state flowing through the graph. Everything in it is plain JSON."""
    task: str
    require_human_approval: bool
    workspace: Optional[str]         # folder of documents the analyst may search
    mode: str                        # auto | team | solo
    plan: Optional[Dict[str, Any]]
    plan_feedback: Optional[str]     # a person rejected the plan and said why
    replans: int
    # subtask id -> {id, specialist, description, result, status, attempts, score, feedback}
    # status: approved | needs_human | redo
    results: Annotated[Dict[str, dict], merge_results]
    final_output: Optional[str]
    status: Optional[str]            # completed | rejected


def subtask_by_id(state: AgentState, subtask_id: str) -> dict:
    return next((t for t in (state.get("plan") or {}).get("subtasks", []) if t["id"] == subtask_id), {})


def approved(state: AgentState) -> Dict[str, dict]:
    return {i: r for i, r in (state.get("results") or {}).items() if r["status"] == "approved"}


def initial_state(task: str, require_human_approval: bool = False, workspace: Optional[str] = None,
                  mode: str = "auto") -> AgentState:
    return {"task": task, "require_human_approval": require_human_approval, "workspace": workspace, "mode": mode,
            "plan": None, "plan_feedback": None, "replans": 0, "results": {}, "final_output": None, "status": None}


def solo_plan(task: str) -> ExecutionPlan:
    return ExecutionPlan(reasoning="One agent answers the whole question.", estimated_complexity="low",
                         confidence=1.0, subtasks=[Subtask(id="answer", description=task, specialist="analyst")])


def simplify(plan: ExecutionPlan, task: str) -> ExecutionPlan:
    """
    Use one agent unless the plan has document work that can really run side by side.

    A chain of analysts gains nothing over one analyst with the same tools, and pays for it: every
    handoff loses context and adds a review. At equal token budgets, published comparisons find one
    agent as good or better on such tasks (Tran and Kiela 2026; Kim et al. 2025).
    """
    kinds = {t.id: t.specialist for t in plan.subtasks}
    if not set(kinds.values()) <= {"analyst", "writer"} or "analyst" not in kinds.values():
        return plan
    widest = max(sum(kinds[i] == "analyst" for i in wave) for wave in waves(plan.subtasks))
    return plan if widest >= 2 else solo_plan(task).model_copy(update={"confidence": plan.confidence})
