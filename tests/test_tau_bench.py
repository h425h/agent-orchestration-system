"""
The bridge to tau-bench, offline. Skipped where tau-bench is not installed (it needs Python 3.12+);
CI installs it in a separate job.
"""
import json

import pytest

from agents.bedrock_llm import BedrockLLM
from evals import tau_bench
from support.guards import CaseFile, check

HAIKU = "global.anthropic.claude-haiku-4-5-20251001-v1:0"


def test_messages_convert_to_bedrock_format():
    call = {"id": "c1", "function": {"name": "look", "arguments": '{"id": 1}'}}
    system, turns, specs = tau_bench.to_converse(
        [{"role": "system", "content": "Rules"}, {"role": "assistant", "content": "Hi"}, {"role": "user", "content": "Help"},
         {"role": "assistant", "content": None, "tool_calls": [call]}, {"role": "tool", "tool_call_id": "c1", "content": "found"}],
        [{"function": {"name": "look", "description": "", "parameters": {"type": "object"}}}])
    assert system == "Rules" and [t["role"] for t in turns] == ["user", "assistant", "user", "assistant", "user"]
    assert turns[3]["content"][0]["toolUse"]["input"] == {"id": 1}
    assert turns[4]["content"][0]["toolResult"]["toolUseId"] == "c1"
    assert specs[0]["toolSpec"]["description"] == "look"  # Bedrock rejects an empty description


def test_the_report_counts_infrastructure_errors_separately():
    row = {"agent": "ours", "task": "a", "trial": 0, "usd": {"agent": 0.02, "customer": 9}, "reward": 1.0}
    text = tau_bench.summary([row, {**row, "trial": 1, "reward": 0.0}, {**row, "trial": 2, "not_scored": "network"}])
    assert "| ours | 1/2 |" in text and "| 0/1 | $0.020 | $0.040 |" in text and "1 conversations were not scored" in text


class Bank:
    """A Bedrock client that plays a perfect agent and a perfect customer for task_001."""

    def __init__(self, customer):
        self.customer = customer

    def converse(self, **request):
        tools = {t["toolSpec"]["name"] for t in request["toolConfig"]["tools"] if "toolSpec" in t} if "toolConfig" in request else set()
        history = json.dumps(request["messages"])
        if "KB_search" in tools:
            content = [{"text": "I recommend the Gold Rewards Card."}] if "toolResult" in history else [
                {"toolUse": {"toolUseId": "s1", "name": "KB_search", "input": {"query": "highest cash back credit card"}}}]
        elif "toolResult" in history:
            content = [{"text": "Thanks! ###STOP###"}]
        elif "Gold Rewards" in history:
            content = [{"toolUse": {"toolUseId": "u1", "name": "apply_for_credit_card", "input": self.customer}}]
        else:
            content = [{"text": "Which card has the highest cash back?"}]
        return {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": "end_turn",
                "usage": {"inputTokens": 10, "outputTokens": 5}}


@pytest.fixture(scope="module")
def bench():
    pytest.importorskip("tau2")
    from tau2.runner import get_tasks
    return {t.id: t for t in get_tasks(tau_bench.DOMAIN)}


@pytest.mark.parametrize("agent", ["stock", "ours"])
@pytest.mark.parametrize("income,reward", [(100000, 1.0), (1, 0.0)])
def test_the_final_database_decides_the_score(bench, agent, income, reward):
    task = bench["task_001"]
    wanted = {**task.evaluation_criteria.actions[0].arguments, "annual_income": income}
    model = BedrockLLM(HAIKU, Bank(wanted))
    tau_bench.install_provider(model)
    tau_bench.register_agents(model)
    row = tau_bench.run_one(agent, task, 0, model)
    assert "not_scored" not in row, row
    assert row["reward"] == reward and set(row["usd"]) == {"agent", "customer"}


def test_running_out_of_budget_is_a_failed_task_not_a_skipped_one(bench):
    model = BedrockLLM(HAIKU, Bank({}))
    tau_bench.install_provider(model)
    tau_bench.register_agents(model)
    row = tau_bench.run_one("ours", bench["task_001"], 0, model, max_usd=0.0001)
    assert row["reward"] == 0 and row["ended"] == "conversation budget used up" and "not_scored" not in row


def test_the_guards_allow_every_reference_solution(bench):
    """A guard that blocks a correct action would cap the score. Run all the correct ones through the real tools."""
    from tau2.domains.banking_knowledge.environment import get_environment
    read = "\n".join(d.text for d in tau_bench.bank_documents())
    checked, blocked = 0, []
    for task in bench.values():
        bank, state = get_environment(retrieval_variant="no_knowledge"), task.initial_state
        if state:
            bank.set_state(state.initialization_data, state.initialization_actions, [])
        everything = "\n".join(str(v) for v in _values(bank.tools.db.model_dump()))
        # Handing over is questioned once by design; that costs a step, not the action.
        case = CaseFile(questioned_hand_over=True, said=str(task.user_scenario), read=read,
                        records=everything + "\nThe current time is 2025-11-14 03:40:00 EST.")
        for action in task.evaluation_criteria.actions or []:
            if action.requestor == "assistant":
                checked += 1
                reason = check({"name": action.name, "input": action.arguments}, case)
                if reason:
                    blocked.append((task.id, action.name, reason[:160]))
                case.verified = case.verified or action.name == "log_verification"
            case.records += f"\n{bank.make_tool_call(action.name, requestor=action.requestor, **action.arguments)}"
    assert checked > 700
    assert not blocked, blocked


def _values(data):
    if isinstance(data, dict):
        for key, value in data.items():
            yield key
            yield from _values(value)
    elif isinstance(data, list):
        for value in data:
            yield from _values(value)
    else:
        yield data
