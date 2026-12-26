"""Turn benchmark recordings into the files the review screen reads."""
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from lifecycle.cases import tool_name

DISPLAY_LIMIT = 1500  # tau-bench's own search returns ten whole documents; a reviewer needs the gist


def _arguments(action: Dict[str, Any]) -> Dict[str, Any]:
    given = action.get("arguments") or {}
    inner = given.get("arguments")
    if isinstance(inner, str):
        try:
            inner = json.loads(inner)
        except json.JSONDecodeError:
            inner = {"unreadable": inner}
    return inner if isinstance(inner, dict) else {k: v for k, v in given.items() if k not in ("agent_tool_name", "discoverable_tool_name")}


def _action(who: str, call: Dict[str, Any]) -> Dict[str, Any]:
    return {"who": who, "tool": tool_name({"name": call["name"], "input": call.get("arguments")}), "arguments": _arguments(call)}


def _changes_something(action: Dict[str, Any]) -> bool:
    return not action["tool"].startswith(("get_", "KB_", "list_", "request_", "calculate"))


def compare(messages: List[Dict[str, Any]], expected: List[Dict[str, Any]]) -> Dict[str, Any]:
    """What a correct run does that this one did not, and what this one did that a correct run does not."""
    did = [_action("customer" if m["role"] == "user" else "agent", c) for m in messages for c in m.get("calls") or []
           if not c["name"].startswith(("unlock_", "give_"))]
    should = [_action("customer" if a["requestor"] == "user" else "agent", a) for a in expected
              if not a["name"].startswith(("unlock_", "give_"))]
    return {"missing": [a for a in should if a not in did],
            "extra": [a for i, a in enumerate(did) if a not in should and _changes_something(a) and a not in did[:i]]}


def export(rows: Iterable[Dict[str, Any]], tasks: Dict[str, Any], off_limits: Iterable[str], folder: Path) -> int:
    """`tasks` maps a task id to its correct actions. Tasks in `off_limits` are never written."""
    off_limits = set(off_limits)
    (folder / "conversations").mkdir(parents=True, exist_ok=True)
    index: List[Dict[str, Any]] = []
    for row in rows:
        if "not_scored" in row or not row.get("messages") or row["task"] not in tasks:
            continue
        if row["task"].removeprefix("task_") in off_limits:
            raise ValueError(f"{row['task']} is an unseen test task; nobody may read it before the final comparison")
        messages = []
        for m in row["messages"]:
            m = {k: v for k, v in m.items() if v is not None}
            if m["role"] == "tool" and row["agent"] == "stock":
                m["text"] = (m.get("text") or "")[:DISPLAY_LIMIT]
            messages.append(m)
        number = f"{len(index) + 1:03d}"
        opening = next((m["text"] for m in messages if m["role"] == "user" and m.get("text")), "")
        about = {"id": number, "task": row["task"], "agent": row["agent"], "version": row["version"],
                 "model": "Sonnet 4.6" if "sonnet" in row["model"] else "Haiku 4.5", "opening": opening[:220], "messages": len(messages)}
        index.append(about)
        # The outcome is not in the index: the reviewer decides before seeing it.
        whole = {**about, "messages": messages, "solved": row["reward"] >= 1, **compare(messages, tasks[row["task"]])}
        (folder / "conversations" / f"{number}.json").write_text(json.dumps(whole, ensure_ascii=False), encoding="utf-8")
    (folder / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(index)
