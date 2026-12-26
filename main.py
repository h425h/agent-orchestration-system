import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from dotenv import load_dotenv

from agents.approval_queue import ReviewDecision, approval_queue
from agents.bedrock_llm import ModelUnavailable
from agents.graph import create_agent_graph
from agents.resumption import pending_ticket_ids, resume_with_human_decision
from agents.state import initial_state
from eval.cost_tracker import cost_tracker
from eval.tracer import tracer
from memory.checkpointer import get_sqlite_checkpointer
from memory.semantic_store import semantic_memory
from rag.workspace import open_workspace
from runtime.context import Budget, BudgetExceeded, RunContext, role_scope, run_scope
from runtime.spend import LifetimeCapReached

load_dotenv()


def run_orchestration_pipeline(task_prompt: str, thread_id: Optional[str] = None,
                               db_path: str = "orchestrator_state.db", max_usd: float = 0.10,
                               require_human_approval: bool = False, workspace: Optional[str] = None,
                               mode: str = "auto") -> dict:
    """
    Run a task end to end under a hard spending limit, with checkpoints, traces and measured cost.

    `workspace` is a folder of documents to answer from. `mode` is "auto" (one agent unless the work
    splits into parallel parts), "team" (always follow the plan) or "solo" (one agent, no planner).

    Status is one of:
      completed          every planned subtask was reviewed and approved
      waiting_for_human  paused at a ticket; answer it with resume_run()
      rejected           a person stopped the run
      budget_stopped     the next model call could have passed the limit; continue_run() carries on
      model_unavailable  Bedrock could not be reached; continue_run() carries on
    """
    if mode == "solo" and not workspace:
        raise ValueError("solo mode answers from documents, so it needs a workspace folder")
    if workspace:
        workspace = str(Path(workspace).expanduser().resolve())
        open_workspace(workspace)  # fail now, before anything is spent, if the folder cannot be read
    thread_id = thread_id or f"run_{uuid.uuid4().hex[:8]}"
    print(f"{'=' * 70}\nRun {thread_id} (limit ${max_usd:.2f})\nTask: {task_prompt}\n{'=' * 70}")

    def start(app, config):
        for event in app.stream(initial_state(task_prompt, require_human_approval, workspace, mode), config=config):
            _show(event)

    return _drive(thread_id, db_path, max_usd, start)


def resume_run(ticket_id: str, decision: ReviewDecision, feedback: Optional[str] = None,
               modified_output: Optional[str] = None, modified_plan: Optional[Dict[str, Any]] = None,
               db_path: str = "orchestrator_state.db", max_usd: float = 0.10) -> dict:
    """Answer a ticket, from any process, and carry the run on. The limit covers this stretch."""
    ticket = approval_queue.get_ticket(ticket_id)
    if ticket is None:
        raise KeyError(f"Ticket {ticket_id} not found in approval queue.")
    return _drive(ticket.thread_id, db_path, max_usd, lambda app, config: resume_with_human_decision(
        app, config, ticket_id, decision, feedback, modified_plan, modified_output))


def continue_run(thread_id: str, db_path: str = "orchestrator_state.db", max_usd: float = 0.10) -> dict:
    """Carry on after a budget stop, an outage or a crash. Finished subtasks are not repeated."""
    def go(app, config):
        for event in app.stream(None, config=config):
            _show(event)

    return _drive(thread_id, db_path, max_usd, go)


def _show(event: dict) -> None:
    for name, update in event.items():
        if name == "worker":
            for result in update["results"].values():
                print(f"  [{result['specialist']}] {result['id']}: {result['status']} "
                      f"(score {result['score']:.1f}, attempt {result['attempts']})")
        elif name in ("supervisor", "review_gate", "finish"):
            print(f"  [{name}] done")


def _drive(thread_id: str, db_path: str, max_usd: float, advance: Callable) -> dict:
    app = create_agent_graph(checkpointer=get_sqlite_checkpointer(db_path))
    config = {"configurable": {"thread_id": thread_id}}
    context = RunContext(thread_id, Budget(max_usd=max_usd))
    started, stopped, insights = time.time(), None, {}

    with run_scope(context), tracer.span(thread_id, "end_to_end_pipeline") as root:
        try:
            advance(app, config)
        except (BudgetExceeded, LifetimeCapReached) as exc:
            stopped = ("budget_stopped", str(exc))
        except ModelUnavailable as exc:
            stopped = ("model_unavailable", str(exc))

        state = dict(app.get_state(config).values)
        tickets = [] if stopped else pending_ticket_ids(app, config)
        status = stopped[0] if stopped else "waiting_for_human" if tickets else state.get("status") or "incomplete"
        root.attributes["run_status"] = status

        if status == "completed":
            try:
                with role_scope("memory_distill"):
                    insights = semantic_memory.distill_and_store(state["task"], state)
            except (BudgetExceeded, LifetimeCapReached, ModelUnavailable) as exc:
                print(f"Skipped memory distillation: {exc}")  # the answer is already complete

    cost_tracker.record_run(thread_id, context.calls)
    summary = cost_tracker.get_run_summary(thread_id)
    print(f"{'=' * 70}\n{thread_id}: {status} in {time.time() - started:.1f}s, "
          f"${summary['total_cost_usd']:.5f}, {summary['llm_calls']} model calls")
    if stopped:
        print(f"{stopped[1]}\nCarry on with: python cli.py continue {thread_id}")
    for ticket_id in tickets:
        print(f"Needs a decision: {approval_queue.get_ticket(ticket_id).description}\n"
              f"  python cli.py decide {ticket_id} approved")

    return {
        "thread_id": thread_id, "status": status, "elapsed_s": round(time.time() - started, 2),
        "final_state": state, "tickets": tickets, "cost_summary": summary, "distilled_insights": insights,
    }


if __name__ == "__main__":
    run_orchestration_pipeline(
        "Research 2026 AI agent orchestration frameworks and write a structured executive summary."
    )
