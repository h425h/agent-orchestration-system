"""A tool failure must never be written up as a finding."""
from fakes import FakeLLM

import agents.reviewer as reviewer
import agents.specialists as specialists
import tools.registry as tools

SUBTASK = {"id": "t1", "description": "look it up", "specialist": "researcher"}


def test_failed_search_is_reported_and_rejected_without_a_summary(monkeypatch):
    class Broken:
        def text(self, *args, **kwargs):
            raise RuntimeError("rate limited")

    llm = FakeLLM(["unused"])
    monkeypatch.setattr(tools, "DDGS", Broken)
    monkeypatch.setattr(specialists, "llm", llm)
    monkeypatch.setattr(reviewer, "llm", llm)

    attempt = specialists.researcher(specialists.Job("t", SUBTASK))
    assert attempt["tool_error"] == "Search Error: rate limited"
    verdict = reviewer.review(SUBTASK, attempt)
    assert verdict["verdict"] == "rejected" and "rate limited" in verdict["feedback"]
    assert [kind for kind, _ in llm.prompts] == ["query"], "no summary was written and no reviewer was asked"


def test_empty_search_is_a_failure(monkeypatch):
    monkeypatch.setattr(tools, "DDGS", lambda: type("S", (), {"text": lambda *a, **k: []})())
    assert "no web results" in tools.registry.execute("web_search", "researcher", query="x")["error"]


def test_code_that_crashes_is_rejected(monkeypatch):
    monkeypatch.setattr(specialists, "llm_sonnet", type("L", (), {"invoke": lambda *a, **k: "```python\n1/0\n```"})())
    attempt = specialists.coder(specialists.Job("t", SUBTASK))
    assert "ZeroDivisionError" in attempt["tool_error"]
    assert reviewer.review(SUBTASK, attempt)["verdict"] == "rejected"
