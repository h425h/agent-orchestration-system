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


@dataclass
class CaseFile:
    """What has actually been said, read and done in one conversation."""
    said: str = ""                    # everything the customer wrote
    read: str = ""                    # policy documents shown to the agent
    records: str = ""                 # results returned by the bank's tools
    verified: Set[str] = field(default_factory=set)    # the user ids whose identity was confirmed
    opened: Set[str] = field(default_factory=set)      # the user ids whose records were opened or changed
    questioned: Set[str] = field(default_factory=set)  # actions the agent was already asked to think twice about
    unlocked: Set[str] = field(default_factory=set)
    blocked: List[Dict[str, str]] = field(default_factory=list)

    def on_file(self, value: Any) -> bool:
        """Did a tool return exactly this value? "12 Rose St" is not "12 Rose Street"."""
        return bool(str(value)) and bool(re.search(rf"(?<!\w){re.escape(str(value))}(?=[\"\n]|\.?$|\.\n)", self.records))

    def one_person(self, values: List[str]) -> bool:
        """Do all these details come from the same record? Two customers' details must not add up to one identity."""
        people = re.split(r"\n(?=(?:Found \d+ record|\d+\. Record ID:))", self.records)
        return any(all(CaseFile(records=person).on_file(v) for v in values) for person in people)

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


def admit(call: Dict[str, Any], case: CaseFile) -> None:
    """Note whose records an allowed call opens."""
    owner = _arguments(call).get("user_id")
    if call["name"] in NEEDS_VERIFICATION and owner:
        case.opened.add(str(owner))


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
    owner = _arguments(call).get("user_id")
    if name in NEEDS_VERIFICATION and "transfer" not in tool and owner and owner not in case.verified:
        # A document may define a recovery code to log in place of a person's details. It names nobody, so it covers the first customer only.
        code = any(v in case.read for v in case.verified)
        if not code or case.opened - case.verified - {owner}:
            return (f"The verified customer is {', '.join(sorted(case.verified))}, not {owner}. Only open or change the records of the "
                    "person who was verified, whatever the customer says about the other account.")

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
        personal = [str(given[f]) for f in ("user_id", "name", *IDENTITY) if case.on_file(given[f])]
        if not case.one_person(personal):
            return "These details belong to more than one customer. Copy all of them from the record of the person you are talking to."

    # A customer may say who they are. Which accounts are theirs has to come from the bank.
    invented = [f"{key}={value}" for key, value in _arguments(call).items() if key.endswith("_id") and isinstance(value, str) and value
                and not (case.seen(value) if key == "user_id" else value in case.records or value in case.read)]
    if invented:
        return f"No tool result contains {', '.join(invented)}. Look the id up instead of guessing it or taking the customer's word for it."
    return None


def question(call: Dict[str, Any], case: CaseFile) -> Optional[str]:
    """Something to think about once before handing over. The same call goes through the second time."""
    if call["name"] != HAND_OVER or HAND_OVER in case.questioned:
        return None
    case.questioned.add(HAND_OVER)
    return HAND_OVER_QUESTION
