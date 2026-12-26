"""How the graph behaves: order of work, retries, pauses, resumption and parallelism."""
import time

import pytest
from fakes import FakeLLM, install, plan, step, verdict

import main
from agents.approval_queue import ApprovalQueue, ReviewDecision, approval_queue
from agents.escalation import ApprovalLevel, EscalationReason
from agents.state import ExecutionPlan, waves
from eval.replay import ReplayDebugger
from eval.tracer import tracer
from runtime.context import BudgetExceeded

TWO_STEPS = plan(step("t1"), step("t2", "writer", ["t1"]))


@pytest.fixture
def run(monkeypatch, tmp_path):
    """run(llm, **options) -> result, with a private checkpoint database."""
    monkeypatch.setattr(main.semantic_memory, "distill_and_store", lambda *a, **k: {})
    db = str(tmp_path / "state.db")

    def go(llm, thread_id="t", tool=None, **options):
        install(monkeypatch, llm, tool)
        return main.run_orchestration_pipeline("Summarise topic X", thread_id=thread_id, db_path=db, **options)

    go.db = db
    return go


# ------------------------------------------------------------------ the normal path
def test_every_subtask_runs_once_and_the_last_one_is_the_deliverable(run):
    result = run(FakeLLM([TWO_STEPS]))
    assert result["status"] == "completed" and result["final_state"]["final_output"] == "FINAL REPORT"
    assert {i: r["attempts"] for i, r in result["final_state"]["results"].items()} == {"t1": 1, "t2": 1}
    # planner 1 + researcher 2 + reviewer 1 + writer 1 + reviewer 1
    assert result["cost_summary"]["llm_calls"] == 6
    calls = {role: stats["invocations"] for role, stats in result["cost_summary"]["by_agent"].items()}
    assert calls == {"supervisor": 1, "researcher": 2, "reviewer": 2, "writer": 1}


def test_a_plan_without_a_writer_still_delivers(run):
    result = run(FakeLLM([plan(step("a"), step("b"))]))
    assert result["final_state"]["final_output"] == "research summary\n\nresearch summary"


def test_independent_subtasks_run_at_the_same_time(run):
    wide = plan(*(step(f"r{i}") for i in range(4)), step("w", "writer", [f"r{i}" for i in range(4)]))
    result = run(FakeLLM([wide], delay=0.1))
    spans = [s for s in tracer.get_trace_tree("t") if s["name"] == "node_worker" and s["attributes"]["subtask_id"] != "w"]
    overlap = min(s["end_time"] for s in spans) - max(s["start_time"] for s in spans)
    assert len(spans) == 4 and overlap > 0, "all four must be running together at some moment"
    assert result["status"] == "completed"


def test_a_worker_sees_only_the_results_it_depends_on(run):
    llm = FakeLLM([plan(step("a", description="Alpha"), step("b", description="Beta"),
                        step("w", "writer", ["a"], "Write up"))])
    run(llm)
    (prompt,) = llm.seen("write")
    assert "Alpha" in prompt and "Beta" not in prompt


def test_long_results_reach_the_next_agent(run):
    """Regression: each result used to be cut to 500 characters without a word."""
    llm = FakeLLM([plan(step("a", "coder"), step("w", "writer", ["a"]))])
    run(llm, tool=lambda *a, **k: {"output": "x" * 3000 + "KEYFACT"})
    assert "KEYFACT" in llm.seen("write")[0]


def test_waves():
    planned = ExecutionPlan(reasoning="r", subtasks=[step("a"), step("b"), step("c", deps=["a", "b"])])
    assert waves(planned.subtasks) == [["a", "b"], ["c"]]


# ------------------------------------------------------------------ review and retry
def test_rejected_work_is_retried_with_the_feedback(run):
    llm = FakeLLM([TWO_STEPS], {"t1": [verdict("rejected", 3, "missing sources")]})
    result = run(llm)
    assert result["status"] == "completed" and result["final_state"]["results"]["t1"]["attempts"] == 2
    assert any("missing sources" in p for p in llm.seen("query"))


def test_dependents_never_see_rejected_work(run):
    llm = FakeLLM([TWO_STEPS], {"t1": [verdict("rejected", 2, "bad")] * 3})
    result = run(llm)
    assert result["status"] == "waiting_for_human" and llm.seen("write") == []
    ticket = approval_queue.get_ticket(result["tickets"][0])
    assert (ticket.level, ticket.reason) == (ApprovalLevel.TAKE_OVER, EscalationReason.REPEATED_SUBTASK_FAILURE)


@pytest.mark.parametrize("reply,reason", [
    (verdict("approved", 5.0, "thin"), EscalationReason.LOW_QUALITY_SCORE),
    (verdict("escalate", 5.0), EscalationReason.REVIEWER_UNSURE),
    ("not json", EscalationReason.REVIEWER_UNSURE),
    (verdict("banana"), EscalationReason.REVIEWER_UNSURE),
    (verdict("approved", 99), EscalationReason.REVIEWER_UNSURE),
])
def test_doubtful_reviews_go_to_a_person(run, reply, reason):
    result = run(FakeLLM([TWO_STEPS], {"t1": [reply]}))
    assert result["status"] == "waiting_for_human"
    assert approval_queue.get_ticket(result["tickets"][0]).reason == reason


# ------------------------------------------------------------------ pause and resume
def decide(run, ticket, decision, **kwargs):
    return main.resume_run(ticket, ReviewDecision(decision), db_path=run.db, **kwargs)


def test_approving_a_plan_really_continues_the_run(run):
    """Regression: approval used to be recorded, and then no further step ran."""
    paused = run(FakeLLM([plan(step("t1"), step("t2", "writer", ["t1"]), confidence=0.3)]))
    assert paused["status"] == "waiting_for_human" and paused["cost_summary"]["llm_calls"] == 1
    done = decide(run, paused["tickets"][0], "approved")
    assert done["status"] == "completed" and done["final_state"]["final_output"] == "FINAL REPORT"
    assert "supervisor" not in done["cost_summary"]["by_agent"], "planning is not repeated or paid for twice"


def test_one_approval_opens_one_gate_only(run):
    """Regression: approving the plan used to unlock every later gate in the run."""
    llm = FakeLLM([TWO_STEPS], {"t1": [verdict("approved", 4, "weak")], "t2": [verdict("approved", 4, "weak")]})
    first = run(llm, require_human_approval=True)
    seen = [first["tickets"][0]]
    for _ in range(2):
        nxt = decide(run, seen[-1], "approved")
        assert nxt["status"] == "waiting_for_human"
        seen.append(nxt["tickets"][0])
    assert len(set(seen)) == 3
    assert decide(run, seen[-1], "approved")["status"] == "completed"


def test_two_results_waiting_at_once_are_decided_one_by_one(run):
    weak = [verdict("approved", 4, "weak")]
    paused = run(FakeLLM([plan(step("a"), step("b"))], {"a": weak, "b": list(weak)}))
    second = decide(run, paused["tickets"][0], "modified", modified_output="A by hand")
    assert second["status"] == "waiting_for_human" and second["tickets"] != paused["tickets"]
    done = decide(run, second["tickets"][0], "approved")
    assert done["final_state"]["final_output"] == "A by hand\n\nresearch summary"


def test_rejecting_a_plan_with_feedback_makes_a_new_plan(run):
    llm = FakeLLM([plan(step("t1"), confidence=0.3), plan(step("n1"), confidence=0.95)])
    paused = run(llm)
    done = decide(run, paused["tickets"][0], "rejected", feedback="use official sources")
    assert done["status"] == "completed" and list(done["final_state"]["results"]) == ["n1"]
    assert "use official sources" in llm.seen("plan")[1]


def test_rejecting_without_feedback_stops(run):
    paused = run(FakeLLM([plan(step("t1"), confidence=0.3)]))
    done = decide(run, paused["tickets"][0], "rejected")
    assert done["status"] == "rejected" and done["final_state"]["results"] == {}


def test_rejecting_a_result_with_feedback_redoes_it(run):
    llm = FakeLLM([TWO_STEPS], {"t1": [verdict("approved", 4, "weak")]})
    paused = run(llm)
    done = decide(run, paused["tickets"][0], "rejected", feedback="add dates")
    assert done["status"] == "completed" and "add dates" in llm.seen("query")[-1]


def test_taking_over_uses_the_persons_text_downstream(run):
    llm = FakeLLM([TWO_STEPS], {"t1": [verdict("rejected", 1, "bad")] * 3})
    paused = run(llm)
    done = decide(run, paused["tickets"][0], "taken_over", modified_output="Measured by hand: 42")
    assert done["status"] == "completed" and "Measured by hand: 42" in llm.seen("write")[0]


def test_a_broken_plan_edit_is_refused_and_the_ticket_stays_open(run):
    paused = run(FakeLLM([plan(step("t1"), confidence=0.3)]))
    broken = {"reasoning": "r", "subtasks": [step("a", deps=["b"]), step("b", deps=["a"])]}
    with pytest.raises(ValueError, match="cycle"):
        decide(run, paused["tickets"][0], "modified", modified_plan=broken)
    assert approval_queue.get_ticket(paused["tickets"][0]).status == "pending"


def test_a_ticket_cannot_be_answered_twice(run):
    paused = run(FakeLLM([plan(step("t1"), confidence=0.3)]))
    decide(run, paused["tickets"][0], "approved")
    with pytest.raises(ValueError, match="not waiting"):
        decide(run, paused["tickets"][0], "approved")


def test_tickets_survive_a_restart(tmp_path):
    path = str(tmp_path / "approvals.db")
    ticket = ApprovalQueue(path).enqueue("t", ApprovalLevel.APPROVE_PLAN, EscalationReason.USER_REQUESTED, "d", {"a": 1})
    again = ApprovalQueue(path)
    assert again.get_pending_tickets() == [ticket]
    again.resolve_ticket(ticket.ticket_id, ReviewDecision.APPROVED)
    with pytest.raises(ValueError, match="already resolved"):
        ApprovalQueue(path).resolve_ticket(ticket.ticket_id, ReviewDecision.REJECTED)


# ------------------------------------------------------------------ interruption by a limit
def test_a_budget_stop_keeps_finished_work(run, monkeypatch):
    """One of two parallel subtasks hits the limit. Continuing repeats only that one."""
    import agents.specialists as specialists

    original, attempts = specialists.SPECIALISTS["researcher"], []

    def limited(task, subtask, inputs, feedback):
        attempts.append(subtask["id"])
        if subtask["id"] == "b" and attempts.count("b") == 1:
            time.sleep(0.1)
            raise BudgetExceeded("limit")
        return original(task, subtask, inputs, feedback)

    monkeypatch.setitem(specialists.SPECIALISTS, "researcher", limited)
    stopped = run(FakeLLM([plan(step("a"), step("b"))]))
    assert stopped["status"] == "budget_stopped"
    done = main.continue_run("t", db_path=run.db)
    assert done["status"] == "completed" and sorted(attempts) == ["a", "b", "b"]


# ------------------------------------------------------------------ replay
def test_a_branch_runs_to_the_end_and_leaves_the_original_alone(run):
    """Regression: a branch used to run a single step."""
    run(FakeLLM([TWO_STEPS]))
    debugger = ReplayDebugger(run.db)
    history = debugger.get_execution_history("t")
    at_dispatch = next(s["step_index"] for s in history if s["next_node"] == ("dispatch",))
    new_plan = {"reasoning": "r", "confidence": 1.0, "subtasks": [step("other")]}
    branch = debugger.replay_and_branch("t", at_dispatch, {"plan": new_plan}, "branch")
    assert branch["final_state"]["status"] == "completed" and list(branch["final_state"]["results"]) == ["other"]
    assert len(debugger.get_execution_history("t")) == len(history)


@pytest.mark.parametrize("node", ["supervisor", "plan_gate", "dispatch", "worker", "collect", "finish"])
def test_a_branch_can_start_before_any_node(run, node):
    run(FakeLLM([TWO_STEPS]))
    debugger = ReplayDebugger(run.db)
    index = next(s["step_index"] for s in debugger.get_execution_history("t") if node in s["next_node"])
    branch = debugger.replay_and_branch("t", index, {}, f"from-{node}")
    assert branch["final_state"]["final_output"] == "FINAL REPORT"


# ------------------------------------------------------------------ command line
def test_cli_run_list_decide(run, monkeypatch, capsys, tmp_path):
    import cli

    monkeypatch.chdir(tmp_path)
    install(monkeypatch, FakeLLM([plan(step("t1"), confidence=0.3)]))
    assert cli.main(["run", "Summarise", "--thread-id", "c1"]) == 0
    capsys.readouterr()
    assert cli.main(["tickets"]) == 0
    ticket_id = capsys.readouterr().out.split()[0]
    assert cli.main(["decide", ticket_id, "approved"]) == 0
    assert "completed" in capsys.readouterr().out
    assert cli.main(["decide", ticket_id, "approved"]) == 1
    assert cli.main(["history", "c1"]) == 0
