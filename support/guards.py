"""
Rules the model cannot talk its way around.

The prompt states the same rules, but a prompt is a request. These run in code before a tool call
leaves the agent. A blocked call goes back to the model with the reason, so it can correct itself.
"""
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

VERIFY = "log_verification"
UNLOCK, CALL, GIVE = "unlock_discoverable_agent_tool", "call_discoverable_agent_tool", "give_discoverable_user_tool"
HAND_OVER = "transfer_to_human_agents"
IDENTITY = ("date_of_birth", "email", "phone_number", "address")
# Reading or changing one customer's records. Looking a customer up is how they get verified.
NEEDS_VERIFICATION = {"change_user_email", "get_referrals_by_user", "get_credit_card_transactions_by_user",
                      "get_credit_card_accounts_by_user", CALL}


def _squash(text: Any) -> str:
    return re.sub(r"[^a-z0-9@.]+", " ", str(text).lower()).strip()


def _digits(text: Any) -> str:
    return re.sub(r"\D", "", str(text))


def _said_date(value: str, said: str) -> bool:
    try:
        day = datetime.strptime(value.strip(), "%m/%d/%Y")
    except ValueError:
        return False
    month = day.strftime("%B").lower()
    numbers = rf"0?{day.month}[/.\- ]0?{day.day}[/.\- ]({day.year}|{day.year % 100:02d})"
    iso = rf"{day.year}[/.\- ]0?{day.month}[/.\- ]0?{day.day}"
    words = rf"({month}|{month[:3]})\.? 0?{day.day}(st|nd|rd|th)?,? {day.year}"
    reversed_words = rf"0?{day.day}(st|nd|rd|th)? (of )?({month}|{month[:3]})\.?,? {day.year}"
    return any(re.search(rf"\b{p}\b", said.lower()) for p in (numbers, iso, words, reversed_words))


def customer_gave(kind: str, value: str, said: str) -> bool:
    """Did the customer state this identity detail, in any common format?"""
    if not str(value).strip():
        return False
    if kind == "date_of_birth":
        return _said_date(str(value), said)
    if kind == "phone_number":
        return len(_digits(value)) >= 7 and _digits(value)[-10:] in _digits(said)
    if kind == "address":
        # "2201 Peachtree Road NE, Atlanta" may arrive as "2201 Peachtree Rd": the house number and
        # the street name are what identify it.
        words = _squash(value).split()
        return len(words) >= 2 and f" {words[0]} {words[1]}" in f" {_squash(said)}"
    return _squash(value) in _squash(said)


HAND_OVER_QUESTION = (
    "Handing over is the last resort. List everything the customer asked for. For each item, have you searched for a procedure "
    "you can carry out yourself? If not, search now and do it. Repeat the transfer if a document tells you to, or if no "
    "document covers the request and the customer wants a person. Do not guess an answer instead.")
FINAL_CHECK = """Final check before {tool}. Go through these points, then either fix what is missing or repeat the same call.
1. Reread the procedure for this action. For every requirement and every step before it, which tool result proves it? What the
   customer says about their own account is not proof: look it up. Do the missing lookups now.
2. Check each argument against the documents and tool results: exact names and option values, ids, dates. Work out amounts again.
3. Does a rule, a deadline or a promotion that is active today change the right choice?
4. Would this action block something else the customer asked for? Then do that first.
5. Did the customer agree to exactly this?"""


@dataclass
class CaseFile:
    """What has actually been said, read and done in one conversation."""
    said: str = ""                    # everything the customer wrote
    read: str = ""                    # policy documents shown to the agent
    records: str = ""                 # results returned by the bank's tools
    verified: bool = False
    questioned: Set[str] = field(default_factory=set)  # tools the agent was already asked to think twice about
    unlocked: Set[str] = field(default_factory=set)
    blocked: List[Dict[str, str]] = field(default_factory=list)

    def on_file(self, value: Any) -> bool:
        """Did a tool return exactly this value? "12 Rose St" is not "12 Rose Street"."""
        return bool(str(value)) and bool(re.search(rf"(?<!\w){re.escape(str(value))}(?=[\"\n]|\.?$|\.\n)", self.records))

    def seen(self, value: Any) -> bool:
        needle = str(value)
        return any(needle in source for source in (self.records, self.said, self.read))


def _arguments(call: Dict[str, Any]) -> Dict[str, Any]:
    """The arguments that matter: for a wrapped tool, the ones inside its JSON string."""
    given = call.get("input") or {}
    if call["name"] != CALL:
        return given
    inner = given.get("arguments") or "{}"
    try:
        inner = json.loads(inner) if isinstance(inner, str) else inner
    except json.JSONDecodeError:
        return {}
    return inner if isinstance(inner, dict) else {}


def check(call: Dict[str, Any], case: CaseFile) -> Optional[str]:
    """The reason this call must not run yet, or None."""
    name, given = call["name"], call.get("input") or {}
    tool = str(given.get("agent_tool_name") or given.get("discoverable_tool_name") or "")

    if name in (UNLOCK, CALL, GIVE) and tool not in case.read:
        return (f"'{tool}' is not named in any policy document you have read. Search for the procedure "
                "first and use the exact tool name it gives.")

    # Handing over to a person is allowed for someone who cannot be verified.
    if name in NEEDS_VERIFICATION and not case.verified and "transfer" not in tool:
        return ("The customer is not verified. Look them up, confirm two of date of birth, email, phone "
                "number and address, then call log_verification.")

    if name == VERIFY:
        given_by_customer = [f for f in IDENTITY if customer_gave(f, given.get(f, ""), case.said)]
        if len(given_by_customer) < 2:
            return ("The customer has stated only "
                    f"{len(given_by_customer)} of the identity details on file ({', '.join(given_by_customer) or 'none'}). "
                    "Two are needed. Ask for another, without revealing what is on file.")
        # A policy document may define a stand-in value to log, so those are accepted too.
        wrong = [f for f in ("user_id", "name", *IDENTITY, "time_verified")
                 if not case.on_file(given.get(f, "")) and not (given.get(f) and str(given[f]) in case.read)]
        if wrong:
            return (f"These values do not match the customer's record or the clock exactly: {', '.join(wrong)}. "
                    "Copy them as the tools returned them; call get_current_time for time_verified.")

    invented = [f"{key}={value}" for key, value in _arguments(call).items()
                if key.endswith("_id") and isinstance(value, str) and value and not case.seen(value)]
    if invented:
        return f"No tool result or message contains {', '.join(invented)}. Look the id up instead of guessing it."
    return None


def question(call: Dict[str, Any], case: CaseFile) -> Optional[str]:
    """
    Something to think about once before this call. Unlike `check`, it does not judge the call: the same
    call goes through the second time.
    """
    name, given = call["name"], call.get("input") or {}
    tool = str(given.get("agent_tool_name") or given.get("discoverable_tool_name") or name)
    if name == HAND_OVER:
        text = HAND_OVER_QUESTION
    elif name in (GIVE, "change_user_email") or (name == CALL and not tool.startswith("get_") and "transfer" not in tool):
        text = FINAL_CHECK.format(tool=tool)
    else:
        return None
    if tool in case.questioned:
        return None
    case.questioned.add(tool)
    return text
