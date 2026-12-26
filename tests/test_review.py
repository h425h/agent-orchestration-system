"""The review screen's data and the server that saves its tests."""
import json
import threading
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path

import pytest

from evals import signals
from lifecycle import cases
from lifecycle.export import export
from lifecycle.review_server import save_test, server

ROOT = Path(__file__).parent.parent
SITE = ROOT / "review" / "public"
SHARED = json.loads((ROOT / "review/fixtures/shared.json").read_text(encoding="utf-8"))
BUILD = SHARED["build"]
REQUEST = {"conversation": BUILD["conversation"], "at": BUILD["at"], "case_id": "from-the-screen", "why": "why", "expect": BUILD["expect"]}


def test_the_screen_and_the_test_runner_follow_the_same_rules():
    """review/src/logic.test.ts checks the same file."""
    for j in SHARED["judge"]:
        calls = [{"name": c["name"], "input": c["arguments"]} for c in j["turn"]["calls"]]
        assert cases.judge(cases.Expectation(**j["expect"]), calls, j["turn"]["said"]) == j["problems"]
    row = json.loads((SITE / f"data/conversations/{BUILD['conversation']}.json").read_text(encoding="utf-8"))
    made = cases.from_recording(row, BUILD["at"], "shared", "why", cases.Expectation(**BUILD["expect"]))
    assert asdict(made) == BUILD["case"]


def test_no_unseen_task_is_published():
    unseen = set(json.loads((ROOT / "evals/tau_split.json").read_text())["unseen"])
    index = json.loads((SITE / "data/index.json").read_text(encoding="utf-8"))
    assert len(index) == 85 and not unseen & {s["task"].removeprefix("task_") for s in index}
    assert "solved" not in index[0]  # the reviewer decides before the outcome is shown


def test_export_refuses_an_unseen_task_and_compares_actions(tmp_path):
    message = {"role": "assistant", "text": None, "calls": [{"name": "call_discoverable_agent_tool", "arguments": {
        "agent_tool_name": "close_1111", "arguments": '{"id": 1.0}'}}]}
    row = {"task": "task_001", "agent": "ours", "version": "v", "model": "sonnet", "reward": 0.0,
           "messages": [{"role": "user", "text": "Hello", "calls": None}, message]}
    expected = {"task_001": [{"requestor": "assistant", "name": "get_cards", "arguments": {"id": 1}}]}
    with pytest.raises(ValueError, match="unseen"):
        export([row], expected, ["001"], tmp_path)
    assert export([row, {**row, "not_scored": "network"}], expected, [], tmp_path) == 1
    saved = json.loads((tmp_path / "conversations/001.json").read_text())
    assert [a["tool"] for a in saved["missing"]] == ["get_cards"]
    assert saved["extra"] == [{"who": "agent", "tool": "close_1111", "arguments": {"id": 1.0}}]


def test_a_test_from_the_screen_is_rebuilt_from_the_recording(tmp_path):
    status, answer = save_test({**REQUEST, "messages": ["ignored"]}, SITE, tmp_path)
    assert status == 201, answer
    (case,) = cases.load(tmp_path)
    assert case.catches_its_own_mistake() and case.messages == BUILD["case"]["messages"]
    assert save_test(REQUEST, SITE, tmp_path)[0] == 409  # nothing is overwritten


@pytest.mark.parametrize("change,status", [
    ({"case_id": "../../etc/x"}, 400), ({"conversation": "../1"}, 400), ({"conversation": "999"}, 404), ({"at": 9999}, 400), ({"at": 0}, 422),
    ({"expect": {"calls": "x"}}, 400), ({"expect": {"calls": [], "never_calls": [], "says": [], "never_says": []}}, 422),
    ({"expect": {"calls": [], "never_calls": [], "says": ["("], "never_says": []}}, 422),
])
def test_bad_requests_save_nothing(change, status, tmp_path):
    assert save_test({**REQUEST, **change}, SITE, tmp_path)[0] == status
    assert not list(tmp_path.iterdir())


@pytest.fixture
def running(tmp_path):
    site = tmp_path / "site"
    (site / "data/conversations").mkdir(parents=True)
    (site / "index.html").write_text("screen")
    name = f"data/conversations/{BUILD['conversation']}.json"
    (site / name).write_bytes((SITE / name).read_bytes())
    folder = tmp_path / "tests"
    folder.mkdir()
    with server(0, site, folder) as live:
        threading.Thread(target=live.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{live.server_port}", folder
        live.shutdown()


def post(url, headers):
    request = urllib.request.Request(f"{url}/api/tests", json.dumps(REQUEST).encode(), {"Content-Type": "application/json", **headers})
    try:
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request).status
    except urllib.error.HTTPError as error:
        return error.code


def test_the_server_saves_for_its_own_page_only(running):
    url, folder = running
    assert post(url, {"Origin": "https://elsewhere.example"}) == 403
    assert post(url, {"Content-Type": "text/plain"}) == 403
    assert post(url, {"Host": "elsewhere.example"}) == 403
    assert not list(folder.iterdir())
    assert post(url, {"Origin": url}) == 201
    assert [p.name for p in folder.iterdir()] == ["from-the-screen.json"]


def test_warning_signs_hardly_beat_chance():
    """The numbers in docs/LIFECYCLE.md. If a new sign changes them, the decision not to use signs should change too."""
    result = signals.measure(signals.recordings())
    assert (result["conversations"], result["failed"]) == (85, 58)
    assert (result["any"]["of_those_failed"], result["any"]["flagged"]) == (26, 36)


@pytest.mark.parametrize("sign,messages", [
    ("asked_for_a_person_twice", [{"role": "user", "text": "Give me a human"}, {"role": "user", "text": "A real person, please"}]),
    ("said_done_but_nothing_ran", [{"role": "assistant", "text": "Your account has been closed."}]),
    ("tool_kept_failing", [{"role": "assistant", "calls": [{"name": "pay", "arguments": {}}]}, {"role": "tool", "text": "Error: no", "requestor": "assistant"}]),
    ("changed_records_unverified", [{"role": "assistant", "calls": [{"name": "close_1", "arguments": {}}]}, {"role": "tool", "text": "ok", "requestor": "assistant"}]),
])
def test_each_sign_sees_what_it_is_for(sign, messages):
    assert sign in signals.flags(messages)
    assert not signals.flags([{"role": "user", "text": "Hello"}, {"role": "assistant", "text": "Hi, how can I help?"}])
