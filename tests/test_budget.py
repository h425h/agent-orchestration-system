"""Money limits hold before a call is sent, including when agents run in parallel."""
import threading

import pytest
from botocore.exceptions import ClientError, ReadTimeoutError

import agents.bedrock_llm as bedrock
from agents.bedrock_llm import BedrockLLM, ModelResponseError, ModelUnavailable
from runtime.context import Budget, BudgetExceeded, Paused, RunContext, role_scope, run_scope
from runtime.pricing import cost_usd
from runtime.spend import LifetimeCapReached, SpendLedger

HAIKU = "global.anthropic.claude-haiku-5-5"
ASK = [{"role": "user", "content": "hi"}]


class Client:
    def __init__(self, blocks=None, usage=(1000, 100), stop="end_turn", error=None):
        self.requests, self.error = [], error
        self.response = {
            "output": {"message": {"role": "assistant", "content": blocks or [{"text": "hello"}]}},
            "usage": {"inputTokens": usage[0], "outputTokens": usage[1]}, "stopReason": stop,
        }

    def converse(self, **request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return self.response


def test_prices():
    assert cost_usd(HAIKU, 100_000, 1000) == pytest.approx(0.0105)
    assert cost_usd(HAIKU, 100_001, 0) == pytest.approx(0.0500005), "long prompts cost five times more"
    assert cost_usd("us.anthropic.claude-haiku-5-5", 1_000, 0) == pytest.approx(0.00011)
    assert cost_usd("vendor.unknown", 1, 1) is None


def test_haiku_5_request_shape():
    """Haiku 5.5 rejects temperature, and its first content block may be reasoning."""
    client = Client(blocks=[{"reasoningContent": {"reasoningText": {"text": "hmm"}}}, {"text": "answer"}])
    with run_scope(RunContext("r")):
        assert BedrockLLM(HAIKU, client).invoke(ASK) == "answer"
    assert "temperature" not in client.requests[0]["inferenceConfig"]
    assert client.requests[0]["additionalModelRequestFields"] == {"thinking": {"type": "disabled"}}


def test_older_models_keep_temperature():
    client = Client()
    with run_scope(RunContext("r")):
        BedrockLLM("global.anthropic.claude-sonnet-4-6", client).invoke(ASK)
    assert client.requests[0]["inferenceConfig"]["temperature"] == 0.2


def test_empty_reply_is_an_error_not_an_empty_string():
    client = Client(blocks=[{"reasoningContent": {}}], stop="max_tokens")
    with run_scope(RunContext("r")), pytest.raises(ModelResponseError, match="max_tokens"):
        BedrockLLM(HAIKU, client).invoke(ASK)


def test_call_that_could_overspend_is_never_sent():
    client = Client()
    with run_scope(RunContext("r", Budget(max_usd=0.0001))), pytest.raises(BudgetExceeded):
        BedrockLLM(HAIKU, client).invoke(ASK, max_tokens=4000)
    assert client.requests == []


def test_call_count_limit():
    client = Client()
    with run_scope(RunContext("r", Budget(max_calls=2))):
        llm = BedrockLLM(HAIKU, client)
        llm.invoke(ASK), llm.invoke(ASK)
        with pytest.raises(BudgetExceeded, match="call limit"):
            llm.invoke(ASK)
    assert len(client.requests) == 2


def test_parallel_reservations_never_pass_the_limit():
    budget, accepted = Budget(max_usd=1.0, max_calls=10_000), []

    def worker():
        for _ in range(200):
            try:
                budget.reserve(0.01)
                accepted.append(1)
            except BudgetExceeded:
                return

    threads = [threading.Thread(target=worker) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert 99 <= len(accepted) <= 100 and budget.reserved_usd <= 1.0


def test_unpriced_model_is_refused():
    client = Client()
    with run_scope(RunContext("r")), pytest.raises(ValueError, match="no price"):
        BedrockLLM("vendor.mystery", client).invoke(ASK)
    assert client.requests == []


def test_failure_is_labelled_infrastructure_and_releases_the_reservation():
    error = ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "Converse")
    with run_scope(RunContext("r")) as run, pytest.raises(ModelUnavailable, match="too many requests"):
        BedrockLLM(HAIKU, Client(error=error)).invoke(ASK)
    assert run.budget.reserved_usd == 0 and run.budget.spent_usd == 0


@pytest.mark.parametrize("message,expected", [
    ("anthropic.claude-haiku-5-5 is not available for this account. Contact sales.", "this AWS account cannot use"),
    ("User: arn:aws:iam::123456789012:user/x is not authorized to perform: bedrock:InvokeModel", "IAM user has no permission"),
])
def test_the_two_kinds_of_access_denied_are_told_apart(message, expected):
    """Regression: both used to blame the IAM user."""
    error = ClientError({"Error": {"Code": "AccessDeniedException", "Message": message}}, "Converse")
    with run_scope(RunContext("r")), pytest.raises(ModelUnavailable, match=expected) as raised:
        BedrockLLM(HAIKU, Client(error=error)).invoke(ASK)
    assert "123456789012" not in str(raised.value)


def test_cached_prompt_text_is_billed_at_its_own_rates():
    model = "global.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert cost_usd(model, 1000, 0, cache_read=10_000, cache_write=2000) == pytest.approx(0.0045)
    client = Client()
    client.response["usage"].update(inputTokens=100, outputTokens=0, cacheReadInputTokens=9_900)
    with run_scope(RunContext("r")) as run:
        BedrockLLM(model, client).converse([{"role": "user", "content": [{"text": "hi"}]}], "rules",
                                           [{"toolSpec": {"name": "t"}}], cache_prompt=True)
    request = client.requests[0]
    assert all("cachePoint" in part[-1] for part in (
        request["system"], request["toolConfig"]["tools"], request["messages"][-1]["content"]))
    assert run.calls[0].input_tokens == 10_000 and run.calls[0].cost_usd == pytest.approx(0.00109)


def test_thinking_drops_the_temperature_and_gets_extra_room():
    client = Client()
    with run_scope(RunContext("r", Budget(max_usd=1))):
        BedrockLLM("global.anthropic.claude-sonnet-4-6", client, thinking=True).invoke(ASK, max_tokens=100)
    (request,) = client.requests
    assert request["additionalModelRequestFields"] == {"thinking": {"type": "adaptive"}}
    assert "temperature" not in request["inferenceConfig"] and request["inferenceConfig"]["maxTokens"] > 5_000


def test_a_paused_run_continues_from_its_cache_and_keeps_its_cost(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_CACHE", str(tmp_path / "replies.db"))
    first, budget = Client(), Budget(max_usd=1)
    with run_scope(RunContext("a", resume_key="task/0")) as run:
        BedrockLLM(HAIKU, first).invoke(ASK)
        cost = run.calls[0].cost_usd
    later = Client()
    model = BedrockLLM(HAIKU, later, pause_at=0)
    with run_scope(RunContext("b", budget, resume_key="task/0")) as run:
        assert model.invoke(ASK)                                    # answered from the cache, even though time is up
        assert run.calls[0].cost_usd == 0 and run.calls[0].replayed_usd == pytest.approx(cost)
        assert budget.spent_usd == pytest.approx(cost) and not later.requests
        with pytest.raises(Paused):
            model.invoke([{"role": "user", "content": "something new"}])
    with run_scope(RunContext("c", resume_key="task/1")), pytest.raises(Paused):
        model.invoke(ASK)                                           # a second attempt is not the first one replayed


def test_timeout_is_charged_at_the_worst_case():
    with run_scope(RunContext("r")) as run, pytest.raises(ModelUnavailable):
        BedrockLLM(HAIKU, Client(error=ReadTimeoutError(endpoint_url="x"))).invoke(ASK)
    assert run.budget.spent_usd > 0


def test_calls_are_attributed_to_the_role():
    with run_scope(RunContext("r")) as run, role_scope("reviewer"):
        BedrockLLM(HAIKU, Client()).invoke(ASK)
    assert run.calls[0].role == "reviewer" and run.calls[0].cost_usd == pytest.approx(0.00015)


def test_lifetime_cap_survives_a_restart(tmp_path):
    path = tmp_path / "spend.db"
    first = SpendLedger(path, cap_usd=0.05)
    first.settle(first.reserve("run-1", HAIKU, 0.04), 0.03)
    second = SpendLedger(path, cap_usd=0.05)
    assert second.total() == pytest.approx(0.03)
    with pytest.raises(LifetimeCapReached, match="BEDROCK_TOTAL_USD_CAP"):
        second.reserve("run-2", HAIKU, 0.03)


def test_real_clients_always_go_through_the_ledger(monkeypatch, tmp_path):
    """Regression guard: a live call must not bypass the project cap."""
    ledger = SpendLedger(tmp_path / "spend.db", cap_usd=0.0)
    monkeypatch.setattr(bedrock, "project_ledger", lambda: ledger)
    client = Client()
    monkeypatch.setattr(bedrock.boto3, "client", lambda *a, **k: client)
    with run_scope(RunContext("r")) as run, pytest.raises(LifetimeCapReached):
        BedrockLLM(HAIKU).invoke(ASK)
    assert client.requests == [] and run.budget.reserved_usd == 0


def test_cache_replays_without_spending(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_CACHE", str(tmp_path / "cache.db"))
    client = Client()
    llm = BedrockLLM(HAIKU, client)
    with run_scope(RunContext("r")) as run:
        assert llm.invoke(ASK) == llm.invoke(ASK) == "hello"
    assert len(client.requests) == 1
    assert [c.cached for c in run.calls] == [False, True] and run.calls[1].cost_usd == 0


def test_pipeline_reports_a_budget_stop(monkeypatch, tmp_path):
    import agents.supervisor as supervisor
    import main

    monkeypatch.setattr(supervisor, "llm", BedrockLLM(HAIKU, Client()))
    monkeypatch.setattr(supervisor.semantic_memory, "try_recall", lambda *a, **k: [])
    result = main.run_orchestration_pipeline("task", db_path=str(tmp_path / "s.db"), max_usd=0.00001)
    assert result["status"] == "budget_stopped" and result["cost_summary"]["llm_calls"] == 0
