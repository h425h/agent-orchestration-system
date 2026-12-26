"""Releases, regression cases and the release gate, offline."""
import json

import pytest

from lifecycle import cases, gate
from lifecycle.__main__ import main
from lifecycle.cases import Case, Expectation
from lifecycle.releases import Registry, ReleaseError, build, current
from support.agent import SEARCH, SupportAgent
from support.knowledge import Knowledge
from tests.test_support import DOCS, Script, well_formed


class Model(Script):
    model_id = "m1"


def test_a_release_is_immutable_and_traceable(tmp_path):
    registry, release = Registry(tmp_path), current("m1", DOCS)
    release_id = registry.save(release, "first")
    assert registry.load(release_id) == release
    assert current("m1", DOCS).release_id == release_id                       # same content, same id
    assert current("m2", DOCS).release_id != release_id
    assert current("m1", DOCS[:1]).release_id != release_id                    # a changed document is a new release
    path = tmp_path / f"{release_id}.json"
    path.write_text(path.read_text().replace('"m1"', '"m9"'))
    with pytest.raises(ReleaseError, match="edited"):
        registry.load(release_id)


def test_rollback_returns_to_the_previous_live_release(tmp_path):
    registry = Registry(tmp_path)
    first, second = (registry.save(current(m, DOCS), m) for m in ("m1", "m2"))
    with pytest.raises(ReleaseError, match="no earlier release"):
        registry.rollback()
    registry.activate(first)
    registry.activate(second)
    assert registry.rollback() == first == registry.live()
    assert registry.history() == [first, second, first]                        # nothing is erased


def test_an_agent_is_only_built_as_released(tmp_path):
    release = current("m1", DOCS)
    assert isinstance(build(release, Model(), [], "", DOCS), SupportAgent)
    with pytest.raises(ReleaseError, match="documents have changed"):
        build(release, Model(), [], "", DOCS[:1])


CASE = Case("close", "why", "source", [
    {"role": "assistant", "text": "Hi!"}, {"role": "user", "text": "I'm Ada, ada@example.com, 404-555-0672"},
    {"role": "assistant", "text": None, "calls": [{"name": "lookup", "arguments": {"q": 1}}, {"name": "log_verification", "arguments": {}}]},
    {"role": "tool", "text": "user_id: u77", "requestor": "assistant"}, {"role": "tool", "text": "Verification logged", "requestor": "assistant"},
    {"role": "assistant", "text": "How can I help?"}, {"role": "user", "text": "Close my account"}],
    [{"name": "balance", "arguments": {}, "text": "0.00"}],
    Expectation(calls=["balance"], never_calls=["transfer_to_human_agents"], says=["zero"]),
    {"calls": [], "said": "Done!"})


def agent(*replies):
    model = Script(*replies)
    tools = [{"toolSpec": {"name": name}} for name in ("balance", "transfer_to_human_agents")]
    return SupportAgent(model, tools, "", Knowledge(DOCS)), model


def test_a_case_replays_the_past_and_judges_the_next_turn():
    good, model = agent([(SEARCH, {"query": "close"})], [("balance", {})], "Your balance is zero.")
    assert cases.run(CASE, good)["passed"]
    for prompt in model.prompts:
        well_formed(prompt)
    assert cases.replay(CASE).case.verified and "u77" in cases.replay(CASE).case.records

    lazy, _ = agent("Done!", "Done!")
    assert cases.run(CASE, lazy)["problems"] == ["did not call balance", "did not say /zero/"]
    # The hand-over is questioned once, then goes through: the case must still see it.
    gave_up, _ = agent([("transfer_to_human_agents", {})], [("transfer_to_human_agents", {})])
    assert "called transfer_to_human_agents" in cases.run(CASE, gave_up)["problems"]


def test_a_recording_becomes_a_case():
    row = {"task": "t", "agent": "ours", "version": "v", "messages": [
        *CASE.messages, {"role": "assistant", "text": None, "calls": [{"name": "balance", "arguments": {}}]},
        {"role": "tool", "text": "0.00", "requestor": "assistant"},
        {"role": "user", "text": None, "calls": [{"name": "pay", "arguments": {}}]}, {"role": "tool", "text": "paid", "requestor": "user"}]}
    row["messages"].insert(9, {"role": "assistant", "text": "All closed."})
    case = cases.from_recording(row, 6, "x", "why", CASE.expect)
    assert case.recorded == {"calls": [{"name": "balance", "arguments": {}}], "said": "All closed."}
    with pytest.raises(ValueError, match="would not catch the mistake"):
        cases.from_recording(row, 6, "x", "why", Expectation(calls=["balance"]))
    assert case.messages == CASE.messages
    assert [a["name"] for a in case.answers] == ["lookup", "log_verification", "balance"]
    with pytest.raises(ValueError, match="customer message"):
        cases.from_recording(row, 5, "x", "why", CASE.expect)


@pytest.mark.parametrize("case", cases.load(), ids=lambda c: c.case_id)
def test_every_saved_case_fails_on_the_mistake_it_came_from(case):
    """Regression: check-every-transaction passed on its own mistake, so it could never have caught it."""
    assert case.catches_its_own_mistake()


def test_a_correct_answer_passes_the_transaction_test():
    case = next(c for c in cases.load() if c.case_id == "check-every-transaction")
    right = "Two are wrong. Amazon ($156.78) earned 15 points, not 157. Sushi Kashiba ($87.25) earned 47 points, not 87."
    assert not cases.judge(case.expect, [], right)


def test_the_saved_cases_are_valid():
    saved = cases.load()
    assert len(saved) >= 5
    for case in saved:
        well_formed([*cases.replay(case).turns, {"role": "user", "content": [{"text": "next"}]}])
        assert any((case.expect.calls, case.expect.never_calls, case.expect.says))


def results(cost=0.01, **passed):
    return [{"test": t, "passed": p, "usd": cost} for t, ps in passed.items() for p in ps]


def test_the_gate():
    live = results(a=[True, True], b=[False, False])
    assert gate.decide(live, results(a=[True, True], b=[True, False])).allowed
    worse = gate.decide(live, results(a=[False, False], b=[True, True]))
    assert not worse.allowed and "always fails now: a" in str(worse)           # equal total, but something broke
    assert "not tested on: b" in str(gate.decide(live, results(a=[True])))      # skipping a test is not passing it
    assert "cost per solved" in str(gate.decide(live, results(0.05, a=[True, True], b=[True, True])))
    assert "must-pass" in str(gate.decide([], results(a=[False]), must_pass=["a"]))


def test_better_needs_evidence():
    few, many = [f"t{i}" for i in range(3)], [f"t{i}" for i in range(12)]
    def compare(names):
        return gate.decide(results(**{t: [False] for t in names}), results(**{t: [True] for t in names}))
    assert "Not proven better" in compare(few).evidence and compare(few).allowed
    assert compare(many).evidence.startswith("Proven better")


def test_promotion_goes_through_the_gate(tmp_path, capsys):
    registry = Registry(tmp_path)
    release_id = registry.save(current("m1", DOCS), "first")
    assert main(["--folder", str(tmp_path), "promote", release_id]) == 1        # untested
    names = [c.case_id for c in cases.load()]
    (tmp_path / f"{release_id}.results.jsonl").write_text("\n".join(json.dumps({"test": n, "passed": True, "usd": 0}) for n in names))
    assert main(["--folder", str(tmp_path), "promote", release_id]) == 0
    assert registry.live() == release_id
    assert main(["--folder", str(tmp_path), "rollback"]) == 2
    assert "no earlier release" in capsys.readouterr().err


def test_the_gate_blocks_our_own_pilot():
    """What docs/LIFECYCLE.md says about the recorded pilot."""
    from pathlib import Path
    rows = json.loads((Path(__file__).parent.parent / "evals/results/tau_pilot.json").read_text())["conversations"]
    stock, ours = ([{"test": r["task"], "passed": r["reward"] >= 1, "usd": r["usd"]["agent"]}
                    for r in rows if r["set"] == "unseen" and r["agent"] == name] for name in ("stock", "ours"))
    decision = gate.decide(stock, ours)
    assert not decision.allowed and "task_032" in str(decision) and "1 gained, 1 lost" in decision.evidence


def test_the_final_comparison_is_reported_as_it_stands():
    from pathlib import Path
    data = json.loads((Path(__file__).parent.parent / "evals/results/tau_final.json").read_text())
    by_agent = {a: {c["task"]: c for c in data["conversations"] if c["agent"] == a} for a in ("stock", "ours")}
    both = sorted(set(by_agent["stock"]) & set(by_agent["ours"]))
    stock, ours = ([{"test": t, "passed": by_agent[a][t]["solved"], "usd": by_agent[a][t]["usd"]} for t in both] for a in ("stock", "ours"))
    decision = gate.decide(stock, ours)
    assert len(both) == 9 and sum(r["passed"] for r in stock) == sum(r["passed"] for r in ours) == 1
    assert not decision.allowed and "Not proven better" in decision.evidence


def test_the_gate_reports_how_reliable_a_release_is():
    def runs(*passed):
        return [{"test": "a", "passed": p, "usd": 0.01} for p in passed]
    flaky = gate.decide(runs(True, False, True), runs(True, True, False))
    assert flaky.allowed and "every attempt: 0 of 1 (live: 0)" in flaky.evidence and "ran only" not in flaky.evidence
    assert "ran only 1 time;" in gate.decide(runs(True), runs(True)).evidence
