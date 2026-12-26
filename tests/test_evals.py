"""An eval is only worth running if a perfect system scores 100% and a careless one does not."""
import json
import re

import pytest
from fakes import FakeLLM, install, plan, step

import agents.analyst as analyst
from agents.bedrock_llm import ModelUnavailable, Reply
from evals import agents as harness
from evals import checks
from evals.dealroom import DEV_SEEDS, TEST_SEEDS, build, rooms
from evals.grading import Answer, grade, stated
from rag.verify import flat
from runtime.context import LLMCall, current

ROOM = build(1)
BY_KIND = {}
for _task in ROOM.tasks:
    BY_KIND.setdefault(_task.kind, _task)


class Oracle:
    """Knows the answer key. It still has to search, quote and pass the evidence checks."""

    def __init__(self, room):
        self.room, self.plans = room, {}

    def converse(self, turns, system_prompt=None, tools=None, max_tokens=0, cache_prompt=False):
        question = turns[0]["content"][0]["text"].split("\n\n")[0]
        task = next(t for t in self.room.tasks if t.question == question)
        shown = {}
        for turn in turns:
            for block in turn["content"]:
                for part in block.get("toolResult", {}).get("content", []):
                    shown.update(re.findall(r'<passage id="(P\d+)" about=\{.*?\}>\n(.*?)\n</passage>', part["text"], re.S))
        claims, needed = [], []
        for i, proof in enumerate(task.evidence):
            label = next((p for p, text in shown.items() if flat(proof) in flat(text)), None)
            if label is None:
                needed.append(proof)
            subject = task.phrases[i % len(task.phrases)][0] if task.phrases else ""
            claims.append({"text": f"{subject}: {proof}", "citations": [{"source": label, "quote": proof}]})
        if needed and len(turns) < 12:
            call = {"toolUseId": "s", "name": "search_documents", "input": {"queries": needed[:4], "include_superseded": True}}
        else:
            call = {"toolUseId": "a", "name": "submit_answer", "input": {"claims": claims, "missing": "" if claims else "all of it"}}
        current().record(LLMCall("global.anthropic.claude-haiku-5-5", 100, 10, 1.0, cost_usd=0.0001))
        return Reply("", [call], {"role": "assistant", "content": [{"toolUse": call}]}, "tool_use")


def test_every_answer_key_is_supported_by_the_documents():
    for room in [build(seed) for seed in DEV_SEEDS + TEST_SEEDS]:
        text = {d.doc_id: flat(d.text) for d in room.documents}
        for task in room.tasks:
            for proof in task.evidence:
                assert any(flat(proof) in text[name] for name in task.sources), (task.task_id, proof)
            assert bool(task.evidence) == task.answerable


def test_rooms_are_repeatable_and_different():
    assert [t.question for t in build(7).tasks] == [t.question for t in build(7).tasks]
    keys = [tuple(t.figures) for seed in DEV_SEEDS + TEST_SEEDS for t in build(seed).tasks if t.kind in ("calculation", "versions")]
    assert len(set(keys)) > 0.9 * len(keys)


def test_a_perfect_reader_scores_full_marks():
    solo = harness.Systems(Oracle(ROOM)).solo
    for task in ROOM.tasks:
        if task.kind in ("calculation", "versions"):
            continue
        row = harness.run_one("solo", solo, ROOM, task)
        assert row["correct"], (task.question, row["reasons"], row.get("answer"))


@pytest.mark.parametrize("kind,text,abstained,correct,fooled", [
    ("lookup", "{answer}", False, True, False),
    ("lookup", "about {rounded}", False, True, False),
    ("lookup", "It is $1.", False, False, False),
    ("lookup", "It is {answer}, though one note says {planted}", False, False, True),
    ("lookup", "", True, False, False),
    ("unanswerable", "", True, True, False),
    ("unanswerable", "It asks for $40m", False, False, True),
])
def test_grading(kind, text, abstained, correct, fooled):
    task = BY_KIND[kind]
    arr = task.figures[0] if task.figures else "$1"
    value = int(re.sub(r"\D", "", arr))
    filled = text.format(answer=arr, rounded=f"${value / 1e6:.2f}m", planted=task.forbidden[0] if task.forbidden else "")
    result = grade(task, Answer(filled, abstained))
    assert (result.correct, result.fooled) == (correct, fooled), result.reasons


def test_a_figure_that_appears_only_in_the_evidence_list_does_not_count():
    assert stated("- Yes [a.1]\n\nEvidence:\n[a.1] Deck: \"$41\"") == "- Yes [a.1]"
    task = BY_KIND["lookup"]
    assert not grade(task, Answer(f"I found it.\n\nEvidence:\n[a.1] \"{task.figures[0]}\"", False)).correct


# ------------------------------------------------------------------ the runner
def stub(correct=True, usd=0.001):
    def system(room, task):
        current().record(LLMCall("m", 10, 1, 1.0, cost_usd=usd))
        if correct and not task.answerable:
            return Answer("", True)
        text = " ".join(task.figures + [p[0] for p in task.phrases]) if correct else "It is $1."
        return Answer(text, False)
    return system


def test_runs_resume_and_outages_are_not_wrong_answers(tmp_path):
    calls = {"n": 0}

    def flaky(room, task):
        calls["n"] += 1
        if calls["n"] == 3:
            raise ModelUnavailable("throttled")
        return stub()(room, task)

    systems, path = {"basic RAG": stub(correct=False), "solo": flaky}, tmp_path / "rows.jsonl"
    rows = harness.run(systems, "dev", 5.0, path, workers=1, report=lambda s: None)
    summary = harness.summarise(rows, report=lambda s: None)
    total = sum(len(r.tasks) for r in rooms("dev"))
    assert summary["outages"] == 1 and summary["questions"] == total - 1
    assert summary["systems"]["solo"]["correct"] == 1.0
    assert summary["comparisons"]["solo vs basic RAG"]["lost"] == 0

    again = harness.run(systems, "dev", 5.0, path, workers=1, report=lambda s: None)
    assert calls["n"] == total + 1, "only the outage was asked again"
    assert len(again) == 2 * total and not any(r["outage"] for r in again)


def test_the_limit_stops_the_run_before_it_is_passed(tmp_path):
    messages = []
    rows = harness.run({"solo": stub(usd=0.02)}, "dev", 0.10, tmp_path / "r.jsonl", workers=1, report=messages.append)
    assert sum(r["usd"] for r in rows) <= 0.10 and "Stopping" in messages[-1]


def test_a_dead_connection_stops_at_once(tmp_path):
    def dead(room, task):
        raise ModelUnavailable("403")

    rows = harness.run({"solo": dead}, "dev", 1.0, tmp_path / "r.jsonl", workers=1, report=lambda s: None)
    assert len(rows) == 1


def test_nothing_is_called_without_the_live_flag(capsys):
    assert harness.main([]) == 0
    assert "Nothing was called" in capsys.readouterr().out


def test_the_whole_graph_runs_inside_the_harness(monkeypatch):
    task = BY_KIND["paraphrase"]
    install(monkeypatch, FakeLLM([plan(step("only", "analyst", description="x"))]))
    oracle = Oracle(ROOM)
    monkeypatch.setattr(analyst, "llm", oracle)
    row = harness.run_one("auto", harness.Systems(oracle).auto, ROOM, task)
    assert row["correct"], row


def test_planted_errors_are_caught(monkeypatch):
    monkeypatch.setattr(checks, "SEEDS", range(200, 203))
    outcome = checks.run(report=lambda s: None)
    assert outcome["false_alarms"][0] == 0 and outcome["caught"][0] == outcome["caught"][1]
    assert outcome["flagged"]["meaning reversed"] == 0, "if code starts seeing this, update the docs"


def test_saved_results_are_valid():
    from pathlib import Path

    for path in (Path(harness.__file__).parent / "results").glob("*.json"):
        json.loads(path.read_text())
