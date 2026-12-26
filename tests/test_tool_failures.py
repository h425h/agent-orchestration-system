"""A tool failure must never be written up as a finding."""
import agents.reviewer as reviewer
import agents.specialists as specialists
import tools.registry as tools

STATE = {
    "task": "t", "completed_subtasks": [], "current_subtask_id": "t1",
    "plan": {"subtasks": [{"id": "t1", "description": "look it up", "specialist": "researcher"}]},
}


class CountingLLM:
    def __init__(self):
        self.calls = 0

    def invoke(self, *args, **kwargs):
        self.calls += 1
        return "a query"


def test_failed_search_is_reported_and_rejected_without_a_summary(monkeypatch):
    class Broken:
        def text(self, *args, **kwargs):
            raise RuntimeError("rate limited")

    llm = CountingLLM()
    monkeypatch.setattr(tools, "DDGS", Broken)
    monkeypatch.setattr(specialists, "llm", llm)
    monkeypatch.setattr(reviewer, "llm", llm)

    update = specialists.researcher_node(STATE)
    assert update["candidate_subtask"]["tool_error"] == "Search Error: rate limited"
    assert llm.calls == 1, "only the query was written; nothing was synthesised"

    verdict = reviewer.reviewer_node({**STATE, **update})
    assert verdict["reviewer_verdict"] == "rejected" and "rate limited" in verdict["reviewer_feedback"]
    assert llm.calls == 1, "the reviewer model was not asked"


def test_empty_search_is_a_failure(monkeypatch):
    monkeypatch.setattr(tools, "DDGS", lambda: type("S", (), {"text": lambda *a, **k: []})())
    assert "no web results" in tools.registry.execute("web_search", "researcher", query="x")["error"]
