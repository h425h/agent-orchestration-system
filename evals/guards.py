"""
Do the support agent's guards stop wrong actions and allow right ones? Free: no model is called.

    python -m evals.guards

Every correct action in tau-bench's banking tasks is run through the real bank tools. Before each one the
guards judge the correct call, then copies of it with one planted mistake.
"""
import copy
import json
from collections import Counter
from typing import Any, Dict, Iterator, Tuple

from evals.tau_bench import DOMAIN, bank_documents
from support.guards import CALL, GIVE, IDENTITY, NEEDS_VERIFICATION, UNLOCK, VERIFY, CaseFile, check

CLOCK = "The current time is 2025-11-14 03:40:00 EST."


def mistakes(call: Dict[str, Any], case: CaseFile) -> Iterator[Tuple[str, Dict[str, Any], CaseFile]]:
    """(kind of mistake, the wrong call, the case it happens in)"""
    name, given = call["name"], call["input"]
    key = "agent_tool_name" if name in (UNLOCK, CALL) else "discoverable_tool_name"
    if name in (UNLOCK, CALL, GIVE):
        yield "misremembered tool name", _with(call, key, _nudge(given[key])), case
    if name in NEEDS_VERIFICATION and "transfer" not in str(given.get(key, "")):
        yield "customer not verified", call, _with_case(case, verified=False)
    if name == VERIFY:
        yield "customer gave one detail only", call, _with_case(case, said=str(given["email"]))
        for field in (*IDENTITY, "user_id"):
            yield "wrong detail in the verification record", _with(call, field, _nudge(given[field])), case
    if name == CALL:
        inner = json.loads(given.get("arguments") or "{}")
        for field, value in inner.items():
            if field.endswith("_id") and isinstance(value, str) and value:
                changed = json.dumps({**inner, field: _nudge(value)})
                yield "invented id", _with(call, "arguments", changed), case
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                yield "wrong amount (not covered)", _with(call, "arguments", json.dumps({**inner, field: value + 1})), case


def _nudge(text: str) -> str:
    """Change the last letter or digit, the way a model misremembers a long identifier."""
    for i in range(len(text) - 1, -1, -1):
        if text[i].isalnum():
            return text[:i] + ("7" if text[i] != "7" else "3") + text[i + 1:]
    return text + "7"


def _with(call: Dict[str, Any], field: str, value: Any) -> Dict[str, Any]:
    changed = copy.deepcopy(call)
    changed["input"][field] = value
    return changed


def _with_case(case: CaseFile, **changes: Any) -> CaseFile:
    other = copy.deepcopy(case)
    for field, value in changes.items():
        setattr(other, field, value)
    return other


def measure() -> Dict[str, Any]:
    from tau2.domains.banking_knowledge.environment import get_environment
    from tau2.runner import get_tasks
    read = "\n".join(d.text for d in bank_documents())
    allowed, wrongly_blocked, planted, caught = 0, [], Counter(), Counter()
    for task in get_tasks(DOMAIN):
        bank, state = get_environment(retrieval_variant="no_knowledge"), task.initial_state
        if state:
            bank.set_state(state.initialization_data, state.initialization_actions, [])
        everything = "\n".join(str(v) for v in _values(bank.tools.db.model_dump()))
        # Handing over is questioned once by design; that costs a step, not the action.
        case = CaseFile(questioned_hand_over=True, said=str(task.user_scenario), read=read, records=f"{everything}\n{CLOCK}")
        for action in task.evaluation_criteria.actions or []:
            if action.requestor == "assistant":
                call = {"name": action.name, "input": action.arguments}
                reason = check(call, case)
                allowed += reason is None
                if reason:
                    wrongly_blocked.append(f"{task.id} {action.name}: {reason[:120]}")
                for kind, wrong, its_case in mistakes(call, case):
                    planted[kind] += 1
                    caught[kind] += check(wrong, its_case) is not None
                case.verified = case.verified or action.name == VERIFY
            case.records += f"\n{bank.make_tool_call(action.name, requestor=action.requestor, **action.arguments)}"
    return {"correct_actions": allowed + len(wrongly_blocked), "wrongly_blocked": wrongly_blocked,
            "mistakes": {kind: {"planted": n, "caught": caught[kind]} for kind, n in planted.items()}}


def _values(data: Any) -> Iterator[Any]:
    if isinstance(data, dict):
        for key, value in data.items():
            yield key
            yield from _values(value)
    elif isinstance(data, list):
        for value in data:
            yield from _values(value)
    else:
        yield data


if __name__ == "__main__":
    from loguru import logger
    logger.remove()
    print(json.dumps(measure(), indent=2))
