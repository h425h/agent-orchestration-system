import time
import uuid

from dotenv import load_dotenv

from agents.bedrock_llm import ModelUnavailable
from agents.graph import create_agent_graph
from agents.state import AgentState
from eval.cost_tracker import cost_tracker
from eval.tracer import tracer
from memory.checkpointer import get_sqlite_checkpointer
from memory.semantic_store import semantic_memory
from runtime.context import Budget, BudgetExceeded, RunContext, role_scope, run_scope
from runtime.spend import LifetimeCapReached

load_dotenv()

HALT_PREFIX = "[HUMAN ESCALATION HALT]"


def classify_run(final_state: dict) -> str:
    """
    'escalated'  - halted for a human (plan gate, review gate, or retry ceiling)
    'completed'  - every planned subtask was reviewed, approved and committed
    'incomplete' - ended without finishing the plan and without an escalation
    """
    if (final_state.get("final_output") or "").startswith(HALT_PREFIX):
        return "escalated"
    planned = {t["id"] for t in (final_state.get("plan") or {}).get("subtasks", [])}
    done = {t["id"] for t in final_state.get("completed_subtasks", [])}
    return "completed" if planned and planned <= done else "incomplete"


def run_orchestration_pipeline(task_prompt: str, thread_id: str = None, db_path: str = "orchestrator_state.db",
                               max_usd: float = 0.10) -> dict:
    """
    Run a task end to end under a hard spending limit, with checkpoints, traces and measured cost.

    'budget_stopped' and 'model_unavailable' are statuses of their own: the run is checkpointed and
    can continue, and neither counts as a wrong answer.
    """
    thread_id = thread_id or f"run_{uuid.uuid4().hex[:8]}"
    checkpointer = get_sqlite_checkpointer(db_path)
    app = create_agent_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": thread_id}}
    context = RunContext(thread_id, Budget(max_usd=max_usd))

    print("=" * 70)
    print(f"Launching Pipeline Run: {thread_id} (limit ${max_usd:.2f})")
    print(f"Task: {task_prompt}")
    print("=" * 70)

    initial_state: AgentState = {
        "task": task_prompt,
        "plan": None,
        "completed_subtasks": [],
        "current_subtask_id": None,
        "current_specialist_output": None,
        "reviewer_verdict": None,
        "reviewer_feedback": None,
        "reviewer_score": None,
        "candidate_subtask": None,
        "final_output": None,
        "error_count": 0,
        "human_approved": False,
        "require_human_approval": False,
        "pending_escalation": None,
    }

    start_time, stopped, insights = time.time(), None, {}
    with run_scope(context), tracer.span(thread_id, "end_to_end_pipeline", attributes={"task": task_prompt}) as root:
        try:
            for event in app.stream(initial_state, config=config):
                for node_name in event:
                    print(f"  [Graph Node Completed]: {node_name}")
        except (BudgetExceeded, LifetimeCapReached) as exc:
            stopped = ("budget_stopped", str(exc))
        except ModelUnavailable as exc:
            stopped = ("model_unavailable", str(exc))

        # The checkpoint holds the reduced state (completed_subtasks accumulated across nodes);
        # merging stream updates by hand would keep only the last node's list.
        final_state = dict(app.get_state(config).values)
        status = stopped[0] if stopped else classify_run(final_state)
        root.attributes["run_status"] = status

        if stopped:
            print(f"\nStopped: {stopped[1]}")
        elif status == "escalated":
            esc = final_state.get("pending_escalation") or {}
            reason = getattr(esc.get("reason"), "value", esc.get("reason")) or "reviewer_escalation"
            print(f"\nHalted for human review: {reason}")
            print(f"  {esc.get('description') or final_state.get('reviewer_feedback')}")
        elif status == "completed":
            print("\nDistilling run learnings into long-term memory...")
            try:
                with role_scope("memory_distill"):
                    insights = semantic_memory.distill_and_store(task_prompt, final_state)
            except (BudgetExceeded, LifetimeCapReached, ModelUnavailable) as exc:
                print(f"Skipped memory distillation: {exc}")  # the answer is already complete

    elapsed = round(time.time() - start_time, 2)
    cost_tracker.record_run(thread_id, context.calls)
    summary = cost_tracker.get_run_summary(thread_id)

    print("=" * 70)
    print(f"Pipeline Run Finished in {elapsed}s — status: {status}")
    print(f"Total Run Cost: ${summary['total_cost_usd']:.5f} ({summary['total_tokens']} tokens, "
          f"{summary['llm_calls']} LLM calls)")
    if insights:
        print(f"Memory Distilled: {insights.get('summary')}")
    print("=" * 70)

    return {
        "thread_id": thread_id,
        "status": status,
        "elapsed_s": elapsed,
        "final_state": final_state,
        "cost_summary": summary,
        "distilled_insights": insights,
    }


if __name__ == "__main__":
    run_orchestration_pipeline(
        "Research 2026 AI agent orchestration frameworks and write a structured executive summary."
    )
