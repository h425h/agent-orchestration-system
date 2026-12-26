"""Phase 0: the system behaves as documented. All LLM and tool calls are faked."""
import json

import pytest

import agents.supervisor as supervisor_mod
from agents.bedrock_llm import BedrockLLM
from agents.escalation import ApprovalLevel, EscalationPolicy, EscalationReason
from agents.state import ExecutionPlan
from eval.cost_tracker import CostTracker, normalize_model_id
from runtime.context import LLMCall, RunContext, run_scope


# ----------------------------------------------------------------- helpers
def plan_json(subtasks, confidence=0.9):
    return json.dumps({
        "reasoning": "test plan",
        "estimated_complexity": "low",
        "confidence": confidence,
        "subtasks": subtasks,
    })


class ScriptedLLM:
    """Returns queued responses in order; records every prompt it receives."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def invoke(self, messages, system_prompt=None, max_tokens=2048):
        self.prompts.append(messages[0]["content"])
        return self.responses.pop(0)


# ----------------------------------------------------------------- plan validation
def _plan(subtasks):
    return ExecutionPlan(reasoning="r", estimated_complexity="low", subtasks=subtasks)


def _st(i, deps=()):
    return {"id": i, "description": "d", "specialist": "writer", "dependencies": list(deps)}


def test_valid_plan_accepted():
    assert len(_plan([_st("a"), _st("b", ["a"])]).subtasks) == 2


@pytest.mark.parametrize("subtasks,fragment", [
    ([], "at least one"),
    ([_st("a"), _st("a")], "duplicate"),
    ([_st("a", ["ghost"])], "unknown subtask"),
    ([_st("a", ["a"])], "depends on itself"),
    ([_st("a", ["b"]), _st("b", ["a"])], "cycle"),
])
def test_invalid_plans_rejected(subtasks, fragment):
    with pytest.raises(ValueError, match=fragment):
        _plan(subtasks)


def test_confidence_out_of_range_rejected():
    with pytest.raises(ValueError):
        ExecutionPlan(reasoning="r", estimated_complexity="low", confidence=1.4, subtasks=[_st("a")])


# ----------------------------------------------------------------- supervisor parsing
def test_parse_plan_requires_confidence():
    raw = json.dumps({"reasoning": "r", "estimated_complexity": "low", "subtasks": [_st("a")]})
    with pytest.raises(ValueError, match="confidence"):
        supervisor_mod.parse_plan(raw)


def test_parse_plan_tolerates_fences_and_prose():
    raw = "Here is the plan:\n```json\n" + plan_json([_st("a")]) + "\n```\nHope that helps."
    assert supervisor_mod.parse_plan(raw).subtasks[0].id == "a"


def test_supervisor_retries_then_succeeds(monkeypatch):
    llm = ScriptedLLM(["not json at all", plan_json([_st("a")], confidence=0.8)])
    monkeypatch.setattr(supervisor_mod, "llm", llm)
    monkeypatch.setattr(supervisor_mod.semantic_memory, "recall_similar_memories", lambda *a, **k: [])
    out = supervisor_mod.supervisor_planner({"task": "do a thing"})
    assert out["plan"]["confidence"] == 0.8
    assert "previous response was rejected" in llm.prompts[1]


def test_supervisor_raises_after_max_attempts(monkeypatch):
    llm = ScriptedLLM(["garbage"] * supervisor_mod.MAX_PLAN_ATTEMPTS)
    monkeypatch.setattr(supervisor_mod, "llm", llm)
    monkeypatch.setattr(supervisor_mod.semantic_memory, "recall_similar_memories", lambda *a, **k: [])
    with pytest.raises(supervisor_mod.PlanningError):
        supervisor_mod.supervisor_planner({"task": "do a thing"})


# ----------------------------------------------------------------- escalation keywords
def _plan_state(task, descriptions):
    return {
        "task": task,
        "plan": {"confidence": 0.95, "subtasks": [
            {"id": f"t{i}", "description": d} for i, d in enumerate(descriptions)]},
    }


@pytest.mark.parametrize("task,descs", [
    ("Benchmark postgres query payload sizes", ["Measure the sender throughput"]),
    ("Compare vector databases", ["Summarise pricing"]),
])
def test_keywords_do_not_match_inside_words(task, descs):
    assert EscalationPolicy.check_plan_escalation(_plan_state(task, descs)) is None


@pytest.mark.parametrize("task,descs", [
    ("Send an email to the team", ["Draft the text"]),
    ("Clean up staging", ["Delete old records"]),
    ("Clean up staging", ["Deleted records are logged", "x"]),
])
def test_sensitive_keywords_trigger(task, descs):
    esc = EscalationPolicy.check_plan_escalation(_plan_state(task, descs))
    assert esc is not None and esc.reason == EscalationReason.SENSITIVE_OPERATION


def test_task_level_keyword_triggers_even_with_empty_subtasks():
    esc = EscalationPolicy.check_plan_escalation(_plan_state("Delete the production table", []))
    assert esc is not None and esc.level == ApprovalLevel.APPROVE_ACTION


# ----------------------------------------------------------------- cost & usage
def test_cost_uses_current_model_rates():
    t = CostTracker()
    haiku = t.record_usage("r", "supervisor", "us.anthropic.claude-haiku-4-5-20251001-v1:0", 1000, 1000, 10.0)
    sonnet = t.record_usage("r", "coder", "us.anthropic.claude-sonnet-4-6", 1000, 1000, 10.0)
    assert haiku.cost_usd == pytest.approx(0.0066)   # $1/$5 per MTok, plus 10% for the us. profile
    assert sonnet.cost_usd == pytest.approx(0.0198)  # $3/$15 per MTok, plus 10%
    assert normalize_model_id("us.anthropic.claude-sonnet-4-6") == "anthropic.claude-sonnet-4-6"


def test_unknown_model_is_flagged_not_silently_priced():
    t = CostTracker()
    rec = t.record_usage("r", "x", "vendor.unknown-model", 1000, 1000, 5.0)
    assert rec.priced is False and rec.cost_usd == 0.0
    assert t.get_run_summary("r")["unpriced_calls"] == 1


def test_invoke_records_measured_usage():
    class FakeClient:
        def converse(self, **kwargs):
            return {
                "output": {"message": {"content": [{"text": "hello"}]}},
                "usage": {"inputTokens": 123, "outputTokens": 45},
                "stopReason": "end_turn",
            }

    llm = BedrockLLM("us.anthropic.claude-haiku-4-5-20251001-v1:0", client=FakeClient())
    with run_scope(RunContext("r")) as run:
        assert llm.invoke([{"role": "user", "content": "hi"}]) == "hello"
    (call,) = run.calls
    assert (call.input_tokens, call.output_tokens) == (123, 45)


def test_record_run_attributes_to_agent_and_is_repeatable():
    t = CostTracker()
    calls = [LLMCall("global.anthropic.claude-sonnet-4-6", 2000, 500, 800.0, role="coder")]
    t.record_run("r", calls)
    t.record_run("r", calls)
    summary = t.get_run_summary("r")
    assert summary["by_agent"]["coder"]["input_tokens"] == 2000
    assert summary["total_cost_usd"] == pytest.approx(0.006 + 0.0075)


# ----------------------------------------------------------------- keyword gate scope
def _typed_state(task, subtasks):
    return {"task": task, "plan": {"confidence": 0.95, "subtasks": subtasks}}


def _st2(i, specialist, desc):
    return {"id": i, "specialist": specialist, "description": desc}


def test_researcher_and_writer_wording_is_not_screened():
    state = _typed_state("Research agent frameworks", [
        _st2("t1", "researcher", "Cover publish-subscribe patterns and published analyst reports"),
        _st2("t2", "writer", "Write blog posts style summary"),
    ])
    assert EscalationPolicy.check_plan_escalation(state) is None


def test_coder_subtask_is_still_screened_in_mixed_plan():
    state = _typed_state("Research then clean up", [
        _st2("t1", "researcher", "Look up published docs"),
        _st2("t2", "coder", "Drop table staging_users"),
    ])
    esc = EscalationPolicy.check_plan_escalation(state)
    assert esc is not None and esc.subtask_id == "t2"


def test_unknown_specialist_is_screened():
    state = _typed_state("x", [{"id": "t1", "description": "delete old records"}])
    assert EscalationPolicy.check_plan_escalation(state) is not None


