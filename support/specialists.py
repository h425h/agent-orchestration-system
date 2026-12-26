"""
Two helpers with their own context. Splitting work between agents only pays when the split keeps something
out of the way, so there are exactly two, and each has a reason:

  Comparer  "Which product is best?" needs every product and every rule that cuts across them. That is far too
            much for the conversation, so the comparer reads the whole product family and returns the result.
  Reviewer  A model that checks its own work tends to agree with itself. The reviewer starts fresh: it sees the
            procedure, the evidence and the proposed action, but not the agent's reasoning.
"""
import json
import re
from typing import Any, Dict, List

from rag.chunking import Document
from support.knowledge import Knowledge

COMPARER = """You compare a bank's products for a colleague who is talking to a customer. Below is every document about one product
family, and the bank's general rules.

Work through this in order:
1. List the customer's hard requirements and what they want to maximise or minimise. Note today's date.
2. For every product in the family, check each requirement and each eligibility rule (age, tenure, balance, deposit, subscription).
   Rule out a product only for a reason a document states.
3. Look for rules that change the result: promotions and priority lists active today (ignore expired ones), bonuses for combining
   products, tiers, caps, minimums, fees that apply together, exceptions.
4. Calculate the result for every remaining product, or combination of products, with the customer's numbers. Show the sums.
5. Answer.

Reply with: the best choice and its exact official name; the calculation behind it; the runner-up and why it loses; every condition
the customer must meet; and any fact about the customer that is missing and could change the answer. Name the document titles you used."""

REVIEWER = """You review an action that a bank's support agent is about to take. It changes a customer's records and may be impossible to undo.
You did not take part in the conversation. Judge only from the policy documents and the evidence below.

Check:
1. Procedure: does a document require a step, a lookup or a condition before this action? Is there a tool result that proves each one?
   What the customer says about their own account is not proof when a tool could show it.
2. Order: do the documents say to check something else first, or would this action block another thing the customer asked for?
3. Arguments: are the names, option values, ids, dates and amounts exactly what the documents and tool results give? Recalculate amounts.
4. Choice: does a rule, exception or promotion that is active today call for something else?
5. Consent: did the customer ask for or agree to this?

Object only to a specific problem that you can point to in a document or a tool result. Missing nice-to-haves are not problems.
End with one line of JSON: {"approve": true} or {"approve": false, "problem": "what is wrong and what to do instead"}"""


def _as_text(documents: List[Document]) -> str:
    return "\n\n---\n\n".join(f"[{d.title}]\n{d.text}" for d in documents)


class Comparer:
    def __init__(self, model, knowledge: Knowledge):
        self.model, self.knowledge = model, knowledge

    def families(self) -> List[str]:
        return sorted({f for d in self.knowledge.documents.values() if (f := d.metadata.get("family"))})

    def documents(self, families: List[str]) -> List[Document]:
        """Everything about these families, plus the general rules, which often decide the answer."""
        return [d for d in self.knowledge.documents.values()
                if d.metadata.get("family") in families or "general" in d.metadata.get("topic", "")]

    def compare(self, families: List[str], question: str) -> str:
        known = [f for f in families if f in self.families()]
        if not known:
            return f"Unknown product family. Choose from: {', '.join(self.families())}."
        # The documents come first and never change, so repeated comparisons of a family are read from the prompt cache.
        system = f"{COMPARER}\n\n<documents>\n{_as_text(self.documents(known))}\n</documents>"
        reply = self.model.converse([{"role": "user", "content": [{"text": question}]}], system_prompt=system,
                                    max_tokens=4000, cache_prompt=True)
        return reply.text or "The comparison gave no answer. Compare the products yourself."


class Reviewer:
    def __init__(self, model, knowledge: Knowledge):
        self.model, self.knowledge = model, knowledge

    def review(self, action: Dict[str, Any], tool: str, transcript: str) -> str:
        """The problem with this action, or an empty string."""
        naming_it = [d for d in self.knowledge.documents.values() if tool in d.text]
        related = self.knowledge.search(tool.replace("_", " ") + " " + _plain(action), k=5)
        documents = list({d.doc_id: d for d in [*naming_it[:6], *related]}.values())
        reply = self.model.converse([{"role": "user", "content": [{"text": (
            f"<documents>\n{_as_text(documents)}\n</documents>\n\n<conversation_and_tool_results>\n{transcript}\n"
            f"</conversation_and_tool_results>\n\n<proposed_action>\n{json.dumps(action, ensure_ascii=False)}\n</proposed_action>")}]}],
            system_prompt=REVIEWER, max_tokens=2000)
        return _verdict(reply.text)


def _plain(action: Dict[str, Any]) -> str:
    return re.sub(r"[^A-Za-z ]+", " ", str((action.get("input") or {}).get("arguments", "")))


def _verdict(text: str) -> str:
    """An unreadable review must not stop the agent: the hard rules in guards.py have already passed."""
    for found in reversed(re.findall(r"\{[^{}]*\}", text)):
        try:
            verdict = json.loads(found)
        except json.JSONDecodeError:
            continue
        if isinstance(verdict, dict) and "approve" in verdict:
            return "" if verdict["approve"] else str(verdict.get("problem") or "The reviewer objected without a reason.")
    return ""
