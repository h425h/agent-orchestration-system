"""
Turn a conversation that went wrong into a regression test.

A reviewer marks the customer message where the agent should have done something else, and says what. The
conversation up to there is frozen. The test replays it, lets the agent take its next turn against recorded
tool answers, and checks what it did. That costs a few model calls instead of a whole conversation.

A test is only worth having if it catches the mistake it was written for, so each one keeps what the agent really did
and must fail on it. `Case.catches_its_own_mistake` needs no model.
"""
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from support.agent import Conversation, SupportAgent, Turn, greet
from support.guards import VERIFY, admit

FOLDER = Path(__file__).resolve().parent / "regressions"
MAX_TOOL_ROUNDS = 8


@dataclass(frozen=True)
class Expectation:
    """Every condition must hold for the turn. Tool names may be the wrapped tool's own name."""
    calls: List[str] = field(default_factory=list)
    never_calls: List[str] = field(default_factory=list)
    says: List[str] = field(default_factory=list)         # regular expressions
    never_says: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class Case:
    case_id: str
    why: str                              # the reviewer's note
    source: str                           # the conversation it came from
    messages: List[Dict[str, Any]]        # up to and including the marked customer message
    answers: List[Dict[str, Any]]         # what the tools returned: {"name", "arguments", "text"}
    expect: Expectation
    recorded: Dict[str, Any]              # what the agent did in that turn: {"calls": [...], "said": "..."}

    def catches_its_own_mistake(self) -> bool:
        calls = [{"name": c["name"], "input": c.get("arguments") or {}} for c in self.recorded["calls"]]
        return bool(judge(self.expect, calls, self.recorded["said"]))

    def save(self, folder: Path = FOLDER) -> Path:
        path = Path(folder) / f"{self.case_id}.json"
        path.write_text(json.dumps(asdict(self), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        return path


def load(folder: Path = FOLDER) -> List[Case]:
    found = []
    for path in sorted(Path(folder).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        found.append(Case(**{**data, "expect": Expectation(**data["expect"])}))
    return found


def _tool_answers(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Pair the agent's calls with their results, in order."""
    waiting, answers = [], []
    for message in messages:
        if message["role"] == "assistant":
            waiting.extend(message.get("calls") or [])
        elif message["role"] == "tool" and message.get("requestor") == "assistant" and waiting:
            answers.append({**waiting.pop(0), "text": message["text"] or ""})
    return answers


def recorded_turn(messages: List[Dict[str, Any]], at: int) -> Dict[str, Any]:
    """Everything the agent did between the customer message at `at` and its next reply, and that reply."""
    calls: List[Dict[str, Any]] = []
    for message in messages[at + 1:]:
        if message["role"] == "assistant":
            calls += message.get("calls") or []
            if not message.get("calls"):
                return {"calls": calls, "said": message.get("text") or ""}
        elif message["role"] == "user":
            break
    return {"calls": calls, "said": ""}


def from_recording(row: Dict[str, Any], at: int, case_id: str, why: str, expect: Expectation) -> Case:
    """`at` is the position of the customer message after which the agent went wrong."""
    messages = row["messages"]
    if messages[at]["role"] != "user" or messages[at].get("calls"):
        raise ValueError("mark a customer message; the test starts with the agent's reply to it")
    # The customer's own tool calls are not part of what the agent sees.
    seen = [m for m in messages[:at + 1] if not (m["role"] == "user" and m.get("calls")) and m.get("requestor") != "user"]
    case = Case(case_id, why, f"{row['task']} {row['agent']} {row['version']}", seen, _tool_answers(messages), expect,
                recorded_turn(messages, at))
    if not case.catches_its_own_mistake():
        raise ValueError("this test passes on the conversation it came from, so it would not catch the mistake")
    return case


def replay(case: Case) -> Conversation:
    """Rebuild the agent's state just before the marked customer message, without calling a model."""
    talk, number = Conversation(), 0
    waiting: List[Dict[str, Any]] = []
    for message in case.messages[:-1]:
        if message.get("calls"):
            waiting = [{"toolUseId": f"past-{(number := number + 1)}", "name": c["name"], "input": c["arguments"]} for c in message["calls"]]
            talk.turns.append({"role": "assistant", "content": [{"toolUse": c} for c in waiting]})
        elif message["role"] == "tool":
            call = waiting.pop(0)
            _append(talk, "user", {"toolResult": {"toolUseId": call["toolUseId"], "content": [{"text": message["text"] or "(empty)"}]}})
            talk.case.records += f"\n{message['text']}"
            if call["name"] == VERIFY and not (message["text"] or "").startswith(("Error", "Failed")):
                talk.case.verified.add(str(call["input"].get("user_id")))
            admit(call, talk.case)
        elif message["role"] == "assistant":
            greet(talk, message["text"])
        else:
            talk.case.said += f"\n{message['text']}"
            _append(talk, "user", {"text": message["text"]})
    return talk


def _append(talk: Conversation, role: str, block: Dict[str, Any]) -> None:
    if talk.turns and talk.turns[-1]["role"] == role:
        talk.turns[-1]["content"].append(block)
    else:
        talk.turns.append({"role": role, "content": [block]})


def run(case: Case, agent: SupportAgent) -> Dict[str, Any]:
    """The agent's whole next turn, until it speaks or needs a tool answer nobody recorded."""
    talk = replay(case)
    turn, called = agent.hear(talk, case.messages[-1]["text"]), []
    for _ in range(MAX_TOOL_ROUNDS):
        if not turn.calls:
            break
        called += turn.calls
        answers = [(c["toolUseId"], _recorded(case, c)) for c in turn.calls]
        if any(text is None for _, text in answers):
            turn = Turn()  # it went somewhere the recording did not; judge what it did up to here
            break
        turn = agent.receive(talk, [(call_id, text, False) for call_id, text in answers])
    problems = judge(case.expect, called, turn.text)
    return {"case": case.case_id, "passed": not problems, "problems": problems,
            "called": [tool_name(c) for c in called], "said": turn.text}


def _recorded(case: Case, call: Dict[str, Any]) -> str | None:
    return next((a["text"] for a in case.answers if a["name"] == call["name"] and a["arguments"] == (call.get("input") or {})), None)


def tool_name(call: Dict[str, Any]) -> str:
    given = call.get("input") or {}
    return str(given.get("agent_tool_name") or given.get("discoverable_tool_name") or call["name"])


def judge(expect: Expectation, called: List[Dict[str, Any]], said: str) -> List[str]:
    names = {tool_name(c) for c in called} | {c["name"] for c in called}
    return [*(f"did not call {n}" for n in expect.calls if n not in names),
            *(f"called {n}" for n in expect.never_calls if n in names),
            *(f"did not say /{p}/" for p in expect.says if not re.search(p, said, re.I | re.S)),
            *(f"said /{p}/" for p in expect.never_says if re.search(p, said, re.I | re.S))]
