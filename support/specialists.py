"""
A comparison specialist with its own context.

Splitting work between agents only pays when the split keeps something out of the way. "Which product is best?"
needs every product and every rule that cuts across them: up to 70,000 tokens, far too much to carry through a
conversation. So the comparer reads the whole product family, does the sums and returns only the result.

A second helper, a reviewer that checked each action before it ran, was tried and removed: see docs/TAU_BENCH.md.
"""
from typing import List

from rag.chunking import Document
from support.knowledge import Knowledge

COMPARER = """You compare a bank's products for a colleague who is talking to a customer. Below is every document about one product
family, and the bank's general rules.

If a missing fact about the customer could change which product wins (how often, how much, balance, age, products they already have),
do not recommend anything yet. Reply only with "ASK THE CUSTOMER:" and the questions.

Otherwise work through this in order:
1. List the customer's hard requirements and what they want to maximise or minimise. Note today's date.
2. For every product in the family, check each requirement and each eligibility rule (age, tenure, balance, deposit, subscription).
   Rule out a product only for a reason a document states.
3. Look for rules that change the result: promotions and priority lists active today (ignore expired ones), bonuses for combining
   products, tiers, caps, minimums, fees that apply together, exceptions.
4. Calculate the result for every remaining product, or combination of products, with the customer's numbers. Show the sums.
5. Answer.

Reply with: the best choice and its exact official name; the calculation behind it; the runner-up and why it loses; every condition
the customer must meet. Name the document titles you used."""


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
