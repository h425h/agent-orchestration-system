"""
The support agent's turn: read, search, check, act.

It knows nothing about who is on the other side. A caller passes in what the customer said or what
the tools returned, and gets back either a message for the customer or tool calls to run.
"""
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from runtime.context import role_scope
from support.guards import CALL, UNLOCK, VERIFY, CaseFile, changes_records, check, question, tool_of
from support.knowledge import MAX_TOPIC_DOCUMENTS, Knowledge
from support.specialists import Comparer, Reviewer

SEARCH, READ, COMPARE = "KB_search", "KB_read_topic", "KB_compare"
MAX_INNER_STEPS = 12
MAX_REVIEWS = 5  # per conversation; each one costs a model call

KNOWLEDGE_TOOLS = [
    {"toolSpec": {"name": SEARCH, "description": "Search the knowledge base. Returns the best matching documents in full.",
                  "inputSchema": {"json": {"type": "object", "required": ["query"], "properties": {
                      "query": {"type": "string"},
                      "topic": {"type": "string", "description": "Optional. Search one topic from the table of contents only."}}}}}},
    {"toolSpec": {"name": READ, "description": "Read every document on one topic from the table of contents. Use it when a "
                                               "product's exact rates, fees, limits or eligibility matter.",
                  "inputSchema": {"json": {"type": "object", "required": ["topic"], "properties": {"topic": {"type": "string"}}}}}},
]

INSTRUCTIONS = """You are a customer service agent. Follow the policy below exactly.

How to work:
- The customer sees only messages you write without a tool call. Text next to a tool call is a private note.
- Before you act or advise, search the knowledge base for the procedure, and search again for each new product,
  rule or tool it mentions. Read eligibility rules, limits and exceptions before you recommend anything.
- To recommend or compare products, first ask what matters most to the customer if it is not clear, such as the lowest fee, and get
  their numbers. Then call KB_compare and follow its result. If it names a missing fact that could change the answer, ask for it.
  Never say an option does not exist because one search missed it.
- Before you recommend a product, ask the customer about each eligibility requirement its documents list, such as a
  subscription, and tell them what an application must state.
- When a restriction has already ended or a requirement is met, say so plainly and say what the customer can do now.
- Before you explain a time limit, call get_current_time and work out whether the date has already passed.
- Only state a rule, risk or restriction that a document states. If no document forbids something, say so.
- When a request has several parts, finish every part. When a procedure has several steps, do every step, in order.
- Use exact names, ids, amounts and dates from tool results and documents. Work out any sum step by step.
- Collect every fact the procedure needs from the customer before a call that changes something.
- A document about the customer's exact situation comes before general guidance. That includes how to handle repeated
  requests for a person: count the requests and follow the document from the first one.
- When you check records for errors, check every record, one by one, and report every error.
- Do only what the customer asked for and the policy allows. Do not offer extra actions.
- If a call is blocked or fails, read the reason and fix the cause. Do not repeat it unchanged.
- Keep messages short: one question or one clear answer at a time."""


COMPARE_TOOL = {"toolSpec": {
    "name": COMPARE,
    "description": "Ask a specialist which product or combination is best for this customer. It reads every document about the product "
                   "families you name, including promotions and rules that apply across products, and does the sums. Use it for every "
                   "recommendation or comparison, once you know the customer's requirements and numbers. Families: {families}.",
    "inputSchema": {"json": {"type": "object", "required": ["families", "question"], "properties": {
        "families": {"type": "array", "items": {"type": "string"}},
        "question": {"type": "string", "description": "Everything known about the customer: requirements, amounts, age, products they "
                                                      "already have and since when, today's date, and what they want to maximise."}}}}}}

SEARCH_FIRST = ("<system>The customer has not seen a reply yet. First search the knowledge base for internal procedures about "
                "this kind of request, then reply. If the customer has only said hello, just reply.</system>")


@dataclass
class Turn:
    """What the agent wants to happen next: say something, or run some tools."""
    text: str = ""
    calls: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class Conversation:
    turns: List[Dict[str, Any]] = field(default_factory=list)
    case: CaseFile = field(default_factory=CaseFile)
    searches: List[Dict[str, Any]] = field(default_factory=list)
    shown: set = field(default_factory=set)
    reminded: bool = False
    reviewed: set = field(default_factory=set)
    objections: List[Dict[str, str]] = field(default_factory=list)
    # Results already known for the tool calls of the last reply, waiting for the rest.
    held: Dict[str, str] = field(default_factory=dict)
    asked: List[Dict[str, Any]] = field(default_factory=list)


class SupportAgent:
    def __init__(self, model, tools: List[Dict[str, Any]], policy: str, knowledge: Optional[Knowledge] = None,
                 guards: bool = True, instructions: str = INSTRUCTIONS, comparer: Optional[Comparer] = None,
                 reviewer: Optional[Reviewer] = None):
        """`tools` are Converse toolSpecs. Without `knowledge`, KB_search is passed on like any other tool."""
        self.comparer, self.reviewer = comparer, reviewer
        if knowledge:
            if comparer:
                spec = COMPARE_TOOL["toolSpec"]
                families = ", ".join(comparer.families())
                tools = [{"toolSpec": {**spec, "description": spec["description"].format(families=families)}}, *tools]
            tools = [*KNOWLEDGE_TOOLS, *(t for t in tools if t["toolSpec"]["name"] != SEARCH)]
        self.model, self.tools, self.knowledge, self.guards = model, tools, knowledge, guards
        self.offered = {t["toolSpec"]["name"] for t in tools}
        contents = knowledge.contents() if knowledge else ""
        self.system = f"{instructions}\n\n<policy>\n{policy}\n</policy>" + (
            f"\n\n<table_of_contents>\n{contents}\n</table_of_contents>" if contents else "")

    def hear(self, talk: Conversation, text: str) -> Turn:
        """The customer said something."""
        talk.case.said += f"\n{text}"
        _add(talk.turns, "user", [{"text": text}])
        return self._next(talk)

    def receive(self, talk: Conversation, results: List[Tuple[str, str, bool]]) -> Turn:
        """The tools answered: (call id, content, failed)."""
        names = {call["toolUseId"]: call for call in talk.asked}
        for call_id, content, failed in results:
            talk.held[call_id] = content
            call = names.get(call_id, {"name": "", "input": {}})
            failed = failed or content.startswith(("Error", "Failed"))
            if call["name"] == SEARCH:
                talk.case.read += f"\n{content}"
            else:
                talk.case.records += f"\n{content}"
            if call["name"] == VERIFY and not failed:
                talk.case.verified = True
            if call["name"] == UNLOCK and not failed:
                talk.case.unlocked.add(str(call["input"].get("agent_tool_name")))
        self._answer_calls(talk)
        return self._next(talk)

    def _next(self, talk: Conversation) -> Turn:
        for _ in range(MAX_INNER_STEPS):
            reply = self.model.converse(talk.turns, system_prompt=self.system, tools=self.tools, max_tokens=2000,
                                        cache_prompt=True)
            if not reply.tool_calls and self.guards and self.knowledge and not talk.searches and not talk.reminded:
                # An answer written before any document was read can only be a guess.
                talk.reminded = True
                _add(talk.turns, "user", [{"text": SEARCH_FIRST}])
                continue
            if not reply.tool_calls:
                text = reply.text or "Is there anything else I can help you with?"
                _add(talk.turns, "assistant", [{"text": text}])
                return Turn(text=text)
            talk.turns.append(reply.message)
            talk.asked, talk.held = reply.tool_calls, {}
            outgoing = []
            verifying = False
            for call in reply.tool_calls:
                if call["name"] == COMPARE and self.comparer:
                    talk.held[call["toolUseId"]] = self._compare(talk, call.get("input") or {})
                    continue
                if call["name"] in (SEARCH, READ) and self.knowledge:
                    talk.held[call["toolUseId"]] = self._look_up(talk, call["name"], call.get("input") or {})
                    continue
                # A verification that passed its own check counts for the calls that follow it in this reply.
                before, talk.case.verified = talk.case.verified, talk.case.verified or verifying
                reason = (self._unknown_tool(call) or check(call, talk.case) or question(call, talk.case)) if self.guards else None
                reason = reason or self._object(talk, call)
                talk.case.verified = before
                if reason:
                    talk.case.blocked.append({"tool": call["name"], "reason": reason})
                    talk.held[call["toolUseId"]] = f"Not run. {reason}"
                    continue
                verifying = verifying or call["name"] == VERIFY
                outgoing.append(call)
            if outgoing:
                return Turn(calls=outgoing)
            self._answer_calls(talk)
        text = "I'm sorry, I'm having trouble completing this. Would you like me to transfer you to a human agent?"
        _add(talk.turns, "assistant", [{"text": text}])
        return Turn(text=text)

    def _unknown_tool(self, call: Dict[str, Any]) -> str:
        """Models sometimes call a tool by a name they read in a document. That would skip every other check."""
        if not self.offered or call["name"] in self.offered:
            return ""
        return (f"You have no tool called '{call['name']}'. If a policy document names it, unlock it with "
                f"{UNLOCK} and run it with {CALL}.")

    def _compare(self, talk: Conversation, given: Dict[str, Any]) -> str:
        families = given.get("families") or []
        families = [families] if isinstance(families, str) else [str(f) for f in families]
        with role_scope("comparer"):
            answer = self.comparer.compare(families, str(given.get("question") or ""))
        talk.searches.append({"query": f"compare {families}", "found": [d.doc_id for d in self.comparer.documents(families)]})
        talk.case.read += f"\n{answer}"
        return answer

    def _object(self, talk: Conversation, call: Dict[str, Any]) -> str:
        """The reviewer's objection. It is advice: the agent may fix the problem or, with reason, repeat the call."""
        key = json.dumps([call["name"], call.get("input")], sort_keys=True)
        if not self.reviewer or not changes_records(call) or key in talk.reviewed or len(talk.reviewed) >= MAX_REVIEWS:
            return ""
        talk.reviewed.add(key)
        with role_scope("reviewer"):
            problem = self.reviewer.review(call, tool_of(call), readable(talk, limit=4000, results_only=True))
        talk.objections += [{"tool": tool_of(call), "problem": problem}] if problem else []
        return (f"A reviewer objects: {problem} Fix this first. If the reviewer is wrong, repeat exactly the same call.") if problem else ""

    def _answer_calls(self, talk: Conversation) -> None:
        """Converse wants every call of a reply answered together, in one user turn."""
        _add(talk.turns, "user", [
            {"toolResult": {"toolUseId": c["toolUseId"], "content": [{"text": talk.held.get(c["toolUseId"], "No result.") or "(empty)"}]}}
            for c in talk.asked])
        talk.asked, talk.held = [], {}

    def _look_up(self, talk: Conversation, tool: str, given: Dict[str, Any]) -> str:
        topic, query = str(given.get("topic") or ""), str(given.get("query") or "")
        topics = self.knowledge.topics()
        if topic and topic not in topics:
            return f"There is no topic called '{topic}'. Copy one exactly from the table of contents."
        if tool == READ:
            found = topics.get(topic, [])
            if len(found) > MAX_TOPIC_DOCUMENTS:
                return "Too many documents to read at once. Search this topic with KB_search. Titles:\n" + "\n".join(d.title for d in found)
        else:
            found = self.knowledge.search(query, topic=topic)
        talk.searches.append({"query": query or topic, "found": [d.doc_id for d in found]})
        parts = []
        for document in found:
            if document.doc_id in talk.shown:  # it is still in the conversation, so do not pay for it twice
                parts.append(f"[{document.title}] was returned earlier; see above.")
                continue
            talk.shown.add(document.doc_id)
            talk.case.read += f"\n{document.title}\n{document.text}"
            parts.append(f"[{document.title}]\n{document.text}")
        return "\n\n---\n\n".join(parts) or "Nothing found. Try other words."


def _add(turns: List[Dict[str, Any]], role: str, content: List[Dict[str, Any]]) -> None:
    """Converse needs the roles to alternate, starting with the user."""
    if not turns and role == "assistant":
        turns.append({"role": "user", "content": [{"text": "(The customer has connected.)"}]})
    if turns and turns[-1]["role"] == role:
        turns[-1] = {"role": role, "content": [*turns[-1]["content"], *content]}
    else:
        turns.append({"role": role, "content": content})


def greet(talk: Conversation, text: str) -> None:
    """Record an opening line that was already sent to the customer."""
    _add(talk.turns, "assistant", [{"text": text}])


def readable(talk: Conversation, limit: int = 600, results_only: bool = False) -> str:
    """The conversation as text. `results_only` leaves out the agent's private notes and the documents it read."""
    lines, private = [], set()
    for turn in talk.turns:
        acting = any("toolUse" in block for block in turn["content"])
        for block in turn["content"]:
            if "text" in block:
                if not (results_only and ((acting and turn["role"] == "assistant") or block["text"] == SEARCH_FIRST)):
                    lines.append(f"{turn['role']}: {block['text']}")
            elif "toolUse" in block:
                call = block["toolUse"]
                if results_only and call["name"] in (SEARCH, READ):
                    private.add(call["toolUseId"])
                    continue
                lines.append(f"  -> {call['name']} {json.dumps(call.get('input'), ensure_ascii=False)}")
            elif "toolResult" in block and block["toolResult"]["toolUseId"] not in private:
                lines.append(f"  <- {block['toolResult']['content'][0]['text'][:limit]}")
    return "\n".join(lines)
