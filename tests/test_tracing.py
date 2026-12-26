import pytest
from fakes import FakeLLM, install, plan, step
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import main
from agents.bedrock_llm import BedrockLLM
from eval.tracer import tracer
from runtime.context import RunContext, run_scope

EXPORTER = InMemorySpanExporter()


@pytest.fixture
def exported():
    if not isinstance(trace.get_tracer_provider(), TracerProvider):
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(EXPORTER))
        trace.set_tracer_provider(provider)
    EXPORTER.clear()
    return EXPORTER


def test_parallel_workers_hang_under_the_run_in_both_traces(monkeypatch, tmp_path, exported):
    install(monkeypatch, FakeLLM([plan(step("a"), step("b"))]))
    main.run_orchestration_pipeline("x", thread_id="tr", db_path=str(tmp_path / "s.db"))

    own = {s["span_id"]: s for s in tracer.get_trace_tree("tr")}
    workers = [s for s in own.values() if s["name"] == "node_worker"]
    assert len(workers) == 2 and {own[w["parent_span_id"]]["name"] for w in workers} == {"end_to_end_pipeline"}

    spans = exported.get_finished_spans()
    root = next(s for s in spans if s.name == "end_to_end_pipeline")
    sent = [s for s in spans if s.name == "node_worker"]
    assert len(sent) == 2 and all(s.parent.span_id == root.context.span_id for s in sent)
    assert sent[0].attributes["gen_ai.agent.name"] == "worker"


def test_model_calls_are_spans_without_their_text(exported):
    class Client:
        def converse(self, **request):
            return {"output": {"message": {"content": [{"text": "private reply"}]}},
                    "usage": {"inputTokens": 7, "outputTokens": 3}, "stopReason": "end_turn"}

    with run_scope(RunContext("m")), tracer.span("m", "outer"):
        BedrockLLM("global.anthropic.claude-haiku-5-5", Client()).invoke([{"role": "user", "content": "private prompt"}])
    chat = next(s for s in exported.get_finished_spans() if s.name.startswith("chat "))
    assert chat.attributes["gen_ai.usage.input_tokens"] == 7 and chat.parent is not None
    assert "private" not in str(dict(chat.attributes))


def test_errors_and_pauses_are_told_apart(monkeypatch, tmp_path):
    with pytest.raises(ValueError), tracer.span("e", "broken"):
        raise ValueError("no")
    assert tracer.get_trace_tree("e")[0]["status"] == "error"
    install(monkeypatch, FakeLLM([plan(step("a"), confidence=0.1)]))
    main.run_orchestration_pipeline("x", thread_id="p", db_path=str(tmp_path / "s.db"))
    gate = next(s for s in tracer.get_trace_tree("p") if s["name"] == "node_plan_gate")
    assert gate["status"] == "paused"
