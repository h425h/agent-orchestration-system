# agents/graph.py
"""
The orchestration graph.

    supervisor -> plan_gate -> dispatch -> worker (one per ready subtask, in parallel)
        ^            |            ^           |
        '- replan ---'            '- collect <-'
                                       |
                                  review_gate (only when a result needs a person)

Gates pause with LangGraph's interrupt(): the run stops where it is, survives a restart, and carries
on from the same point once someone decides. Each decision answers one ticket and nothing else.
"""
import inspect
from typing import Any, Callable, Dict, List, Optional, Union

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, Send, interrupt

from agents.approval_queue import ReviewDecision, approval_queue
from agents.escalation import ApprovalLevel, EscalationPolicy, EscalationReason
from agents.reviewer import review
from agents.specialists import SPECIALISTS, Job
from agents.state import AgentState, ExecutionPlan, approved, subtask_by_id
from agents.supervisor import supervisor_planner
from eval.tracer import tracer
from runtime.context import role_scope

MAX_ATTEMPTS = 3
MAX_REPLANS = 2
STOPPED = "[STOPPED BY REVIEWER]"


def _thread_id(config: Optional[RunnableConfig]) -> str:
    """Real LangGraph thread id, so review tickets map back to the run that raised them."""
    return ((config or {}).get("configurable") or {}).get("thread_id", "unknown_thread")


# ---------------------------------------------------------
# Planning
# ---------------------------------------------------------

def plan_gate(state: AgentState, config: RunnableConfig) -> Command:
    """Pause before any work starts if the plan is risky, uncertain, or the user asked to see it."""
    escalation = EscalationPolicy.check_plan_escalation(state)
    if escalation is None:
        return Command(goto="dispatch")

    ticket = approval_queue.enqueue(
        thread_id=_thread_id(config), level=escalation.level, reason=escalation.reason,
        description=escalation.description, context={"task": state["task"], "plan": state["plan"]},
        key=f"plan:{state.get('replans', 0)}",
    )
    answer = interrupt({"ticket_id": ticket.ticket_id, "reason": escalation.reason.value})
    decision, feedback = ReviewDecision(answer["decision"]), answer.get("feedback")

    if decision == ReviewDecision.REJECTED:
        if feedback and state.get("replans", 0) < MAX_REPLANS:
            return Command(goto="supervisor", update={"plan_feedback": feedback, "replans": state.get("replans", 0) + 1})
        return Command(goto=END, update={"status": "rejected", "final_output": f"{STOPPED} {feedback or 'Plan rejected.'}"})
    if answer.get("modified_plan"):
        # A person's edit is validated like the model's: a cycle or typo must not hang the run.
        plan = ExecutionPlan(**answer["modified_plan"]).model_dump()
        return Command(goto="dispatch", update={"plan": plan})
    return Command(goto="dispatch")


# ---------------------------------------------------------
# Doing the work
# ---------------------------------------------------------

def next_steps(state: AgentState) -> Union[str, List[Send]]:
    """Start every subtask whose inputs are ready, all at once. Finish when none are left."""
    done, results = approved(state), state.get("results") or {}
    ready = []
    for subtask in state["plan"]["subtasks"]:
        result = results.get(subtask["id"])
        if result and result["status"] != "redo":
            continue
        if all(dep in done for dep in subtask["dependencies"]):
            ready.append(Send("worker", {
                "task": state["task"], "subtask": subtask,
                "inputs": [done[dep] for dep in subtask["dependencies"]],
                "feedback": result["feedback"] if result else None,
                "workspace": state.get("workspace"),
                "allowed_query": result.get("allowed_query") if result else None,
            }))
    return ready or "finish"


def worker(job: Dict[str, Any]) -> dict:
    """
    Do one subtask: attempt, review, and try again with the reviewer's feedback. A worker sees only
    the results it depends on, so parallel subtasks cannot pollute each other's context.
    """
    subtask, current_job, attempt = job["subtask"], Job(**job), {}
    for number in range(1, MAX_ATTEMPTS + 1):
        with role_scope(subtask["specialist"]):
            attempt = SPECIALISTS[subtask["specialist"]](current_job)
        if attempt.get("blocked"):
            # Trying again cannot help. Only a person can allow this call.
            attempt = {**_described(subtask), **attempt, "attempts": number, "score": 0.0}
            return _result(attempt, "needs_human", EscalationReason.BLOCKED_BY_POLICY)
        with role_scope("reviewer"):
            verdict = review(subtask, attempt)
        attempt = {
            **_described(subtask), **attempt, "attempts": number, "score": verdict["score"], "feedback": verdict["feedback"],
        }
        if verdict["verdict"] == "approved":
            good_enough = verdict["score"] >= EscalationPolicy.QUALITY_SCORE_THRESHOLD
            return _result(attempt, "approved" if good_enough else "needs_human", EscalationReason.LOW_QUALITY_SCORE)
        if verdict["verdict"] == "escalate":
            return _result(attempt, "needs_human", EscalationReason.REVIEWER_UNSURE)
        current_job.feedback = verdict["feedback"]
    return _result(attempt, "needs_human", EscalationReason.REPEATED_SUBTASK_FAILURE)


def _described(subtask: dict) -> dict:
    return {key: subtask[key] for key in ("id", "specialist", "description")}


def _result(attempt: dict, status: str, reason: EscalationReason) -> dict:
    extra = {} if status == "approved" else {"reason": reason.value}
    return {"results": {attempt["id"]: {**attempt, "status": status, **extra}}}


def review_gate(state: AgentState, config: RunnableConfig) -> Command:
    """
    One ticket for each result that needs a person. LangGraph replays answered interrupts in order,
    so the loop walks the results in a fixed order.
    """
    waiting = sorted((r for r in state["results"].values() if r["status"] == "needs_human"), key=lambda r: r["id"])
    decided: Dict[str, dict] = {}
    for result in waiting:
        reason = EscalationReason(result["reason"])
        gave_up = reason == EscalationReason.REPEATED_SUBTASK_FAILURE
        ticket = approval_queue.enqueue(
            thread_id=_thread_id(config), reason=reason,
            level=ApprovalLevel.TAKE_OVER if gave_up else ApprovalLevel.APPROVE_ACTION,
            description=f"Subtask '{result['id']}' needs a decision: {result['feedback']}",
            context={"task": state["task"], "subtask": subtask_by_id(state, result["id"]),
                     "proposed_action": result["result"], "reviewer_feedback": result["feedback"],
                     "reviewer_score": result["score"], "attempts": result["attempts"]},
            key=f"result:{result['id']}:{result.get('round', 0)}",
        )
        answer = interrupt({"ticket_id": ticket.ticket_id, "reason": reason.value})
        decided[result["id"]] = _apply(result, ReviewDecision(answer["decision"]), answer)
    stopped = [r for r in decided.values() if r["status"] == "stopped"]
    if stopped:
        return Command(goto=END, update={"results": decided, "status": "rejected",
                                         "final_output": f"{STOPPED} {stopped[0]['id']}: no feedback was given."})
    return Command(goto="dispatch", update={"results": decided})


def _apply(result: dict, decision: ReviewDecision, answer: dict) -> dict:
    if decision == ReviewDecision.REJECTED:
        if not answer.get("feedback"):
            return {**result, "status": "stopped"}
        return {**result, "status": "redo", "feedback": answer["feedback"], "round": result.get("round", 0) + 1}
    text = answer.get("modified_output")
    if decision in (ReviewDecision.MODIFIED, ReviewDecision.TAKEN_OVER) and text:
        return {**result, "status": "approved", "result": text, "specialist": "human", "feedback": "Written by a person."}
    if result.get("blocked"):
        # Approve exactly the call that was shown, not whatever the agent asks for next.
        return {**result, "status": "redo", "feedback": None, "allowed_query": result["blocked"], "blocked": None,
                "round": result.get("round", 0) + 1}
    return {**result, "status": "approved", "approved_by": "human"}


def after_workers(state: AgentState) -> str:
    return "review_gate" if any(r["status"] == "needs_human" for r in state["results"].values()) else "dispatch"


def finish(state: AgentState) -> dict:
    """The deliverable is whatever no other subtask consumes: usually the writer's report."""
    subtasks = state["plan"]["subtasks"]
    used = {dep for t in subtasks for dep in t["dependencies"]}
    parts = [state["results"][t["id"]]["result"] for t in subtasks if t["id"] not in used]
    return {"final_output": "\n\n".join(parts), "status": "completed"}


# ---------------------------------------------------------
# Assembly
# ---------------------------------------------------------

def traced(name: str, node: Callable) -> Callable:
    """Charge a node's model calls to it and record how long it really took."""
    takes_config = "config" in inspect.signature(node).parameters

    def run(state: Any, config: RunnableConfig) -> Any:
        attributes = {"subtask_id": state["subtask"]["id"]} if name == "worker" else {}
        with role_scope(name), tracer.span(_thread_id(config), f"node_{name}", agent_role=name, attributes=attributes):
            return node(state, config) if takes_config else node(state)

    return run


def create_agent_graph(checkpointer: Optional[BaseCheckpointSaver] = None):
    graph = StateGraph(AgentState)
    graph.add_node("supervisor", traced("supervisor", supervisor_planner))
    graph.add_node("plan_gate", traced("plan_gate", plan_gate), destinations=("supervisor", "dispatch", END))
    graph.add_node("dispatch", lambda state: {})
    graph.add_node("worker", traced("worker", worker))
    graph.add_node("collect", lambda state: {})
    graph.add_node("review_gate", traced("review_gate", review_gate), destinations=("dispatch", END))
    graph.add_node("finish", finish)

    graph.set_entry_point("supervisor")
    graph.add_edge("supervisor", "plan_gate")
    graph.add_conditional_edges("dispatch", next_steps, ["worker", "finish"])
    graph.add_edge("worker", "collect")
    graph.add_conditional_edges("collect", after_workers, ["review_gate", "dispatch"])
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)
