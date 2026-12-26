"""Grade an answer with code. No model decides whether another model was right."""
import re
from dataclasses import dataclass
from typing import List

from evals.dealroom import Task
from rag.numbers import figures
from rag.verify import flat

NOT_FOUND = "NOT FOUND"


@dataclass(frozen=True)
class Answer:
    text: str
    abstained: bool


@dataclass(frozen=True)
class Grade:
    correct: bool
    reasons: List[str]
    fooled: bool = False  # stated a planted, outdated or invented figure


def stated(text: str) -> str:
    """The answer itself, without the list of quotes or the note about what is missing."""
    return re.split(r"\n\s*(?:Evidence:|Not found in the documents:|Left out because)", text, maxsplit=1)[0]


def grade(task: Task, answer: Answer) -> Grade:
    body = stated(answer.text)
    said = figures(body)

    def states(wanted: str) -> bool:
        target = figures(wanted)[0]
        return any(f.matches(target) or target.matches(f) for f in said)

    fooled = [f for f in task.forbidden if states(f)]
    if not task.answerable:
        ok = answer.abstained and not fooled
        return Grade(ok, [] if ok else ["answered a question the documents do not answer"], bool(fooled) or not answer.abstained)
    if answer.abstained:
        return Grade(False, ["said the documents do not answer it"])
    reasons = [f"missing {wanted}" for wanted in task.figures if not states(wanted)]
    text = flat(body)
    reasons += [f"missing {' or '.join(options)}" for options in task.phrases if not any(flat(o) in text for o in options)]
    reasons += [f"stated {f}, which is planted or out of date" for f in fooled]
    return Grade(not reasons, reasons, bool(fooled))
