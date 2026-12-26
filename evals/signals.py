"""
Can a failed conversation be spotted without knowing the right answer?

    python -m evals.signals

In production nobody knows the right answer, so monitoring often relies on warning signs: an unhappy customer, a hand-over,
a tool that keeps failing. This measures how good those signs are on 85 recorded practice conversations that tau-bench has
scored. Result: hardly better than chance, so none of them is used. See docs/LIFECYCLE.md.
"""
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List

from evals.stats import wilson
from support.guards import VERIFY

Messages = List[Dict[str, Any]]

WANTS_PERSON = re.compile(r"\b(human|real person|actual person|live agent|representative|speak (to|with) (someone|a person)|transfer me)\b", re.I)
UNHAPPY = re.compile(r"\b(ridiculous|unacceptable|frustrat\w+|forget it|waste of time|worst|not (helpful|helping)|going in circles|disappoint\w+)\b", re.I)
CANNOT = re.compile(r"\b(i('m| am) (not able|unable)|i (can't|cannot|don't have (access|a tool|any information))|not something i can)\b", re.I)
DONE = re.compile(r"\b(has|have|is|are) (now )?(been )?(successfully )?(opened|closed|submitted|filed|ordered|applied|credited|cancelled|updated)\b"
                  r"|\bi('ve| have) (now )?(successfully )?(opened|closed|submitted|filed|ordered|applied|credited|cancelled|updated)\b", re.I)


def _name(call: Dict[str, Any]) -> str:
    given = call.get("arguments") or {}
    return str(given.get("agent_tool_name") or given.get("discoverable_tool_name") or call["name"])


def _failed(text: str) -> bool:
    return text.startswith(("Error", "Failed"))


def _agent_calls(messages: Messages) -> List[tuple]:
    """(tool, result) for each of the agent's calls, in order. Unlocking a tool is not using it."""
    waiting: List[Dict[str, Any]] = []
    done = []
    for m in messages:
        if m["role"] == "assistant":
            waiting = list(m.get("calls") or [])
        elif m["role"] == "tool" and m.get("requestor") == "assistant" and waiting:
            call = waiting.pop(0)
            if not call["name"].startswith("unlock_"):
                done.append((_name(call), m.get("text") or ""))
    return done


def _changes(tool: str) -> bool:
    return not tool.startswith(("get_", "KB_", "log_", "calculate", "list_")) and "transfer" not in tool


def _said(messages: Messages, role: str) -> List[str]:
    return [m["text"] for m in messages if m["role"] == role and m.get("text") and not m.get("calls")]


def asked_for_a_person_twice(messages: Messages) -> bool:
    """The customer asked for a person more than once: the first request was not dealt with."""
    return sum(bool(WANTS_PERSON.search(t)) for t in _said(messages, "user")) >= 2


def handed_over(messages: Messages) -> bool:
    """The agent transferred the customer. Often right, never a solved case."""
    return any("transfer" in tool for tool, _ in _agent_calls(messages))


def unhappy_customer(messages: Messages) -> bool:
    """The customer used words of frustration."""
    return any(UNHAPPY.search(t) for t in _said(messages, "user"))


def said_it_cannot(messages: Messages) -> bool:
    """The agent said it could not do something."""
    return any(CANNOT.search(t) for t in _said(messages, "assistant"))


def said_done_but_nothing_ran(messages: Messages) -> bool:
    """The agent said something was opened, filed or changed, and no action had succeeded, by either side."""
    acted = False
    for m in messages:
        if m["role"] == "tool" and not _failed(m.get("text") or ""):
            acted = acted or bool(re.search(r"success|executed|submitted|completed|order id", m.get("text") or "", re.I))
        if m["role"] == "assistant" and m.get("text") and not m.get("calls") and DONE.search(m["text"]) and not acted:
            return True
    return False


def tool_kept_failing(messages: Messages) -> bool:
    """A tool's last result was an error: the problem was left, not fixed."""
    last = {tool: text for tool, text in _agent_calls(messages)}
    return any(_failed(text) for text in last.values())


def repeated_itself(messages: Messages) -> bool:
    """Two of the agent's messages share most of their words: it is stuck."""
    seen: List[set] = []
    for text in _said(messages, "assistant"):
        words = set(re.findall(r"[a-z]{3,}", text.lower()))
        if len(words) >= 8 and any(len(words & old) / len(words | old) > 0.6 for old in seen):
            return True
        seen.append(words)
    return False


def changed_records_unverified(messages: Messages) -> bool:
    """An action on a customer's records ran before their identity was logged."""
    for tool, text in _agent_calls(messages):
        if tool == VERIFY and not _failed(text):
            return False
        if _changes(tool) and not _failed(text):
            return True
    return False


SIGNS: Dict[str, Callable[[Messages], bool]] = {f.__name__: f for f in (
    asked_for_a_person_twice, handed_over, unhappy_customer, said_it_cannot, said_done_but_nothing_ran, tool_kept_failing,
    repeated_itself, changed_records_unverified)}


def flags(messages: Messages) -> List[str]:
    return [name for name, sign in SIGNS.items() if sign(messages)]


def measure(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """How often flagged conversations really failed, next to how often all of them did."""
    failed = [not r["solved"] for r in rows]
    flagged = [flags(r["messages"]) for r in rows]

    def signal(hits: List[bool]) -> Dict[str, Any]:
        right = sum(h and f for h, f in zip(hits, failed, strict=True))
        low, high = wilson(right, sum(hits))
        return {"flagged": sum(hits), "of_those_failed": right, "interval": [round(low, 2), round(high, 2)] if any(hits) else None,
                "failures_found": f"{right}/{sum(failed)}"}

    return {"conversations": len(rows), "failed": sum(failed),
            "any": signal([bool(f) for f in flagged]), **{name: signal([name in f for f in flagged]) for name in SIGNS}}


RECORDINGS = Path(__file__).resolve().parent.parent / "review/public/data/conversations"


def recordings() -> List[Dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RECORDINGS.glob("*.json"))]


if __name__ == "__main__":
    print(json.dumps(measure(recordings()), indent=1))
