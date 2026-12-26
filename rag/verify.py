"""
Checks an answer against the passages it cites, without asking a model.

A claim passes when every quote really is in the passage it names, and every figure in the claim is
in one of those quotes or came out of a recorded calculation. This catches invented quotes, wrong
citations and changed numbers. It cannot tell whether a correct quote is relevant or whether a "not"
was dropped; the reviewer model looks for those.
"""
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List

from rag.chunking import Chunk
from rag.numbers import Figure, figures, is_year

MIN_QUOTE_CHARS = 8
_PUNCTUATION = str.maketrans({"“": '"', "”": '"', "’": "'", "‘": "'", "–": "-", "—": "-", "\u00a0": " "})


def flat(text: str) -> str:
    """Compare text without regard to line breaks, table borders, emphasis marks or curly quotes."""
    text = unicodedata.normalize("NFKC", text).translate(_PUNCTUATION)
    return re.sub(r"[\s|*`_]+", " ", text).strip().lower()


@dataclass(frozen=True)
class Calculation:
    label: str
    expression: str
    value: float


@dataclass
class Evidence:
    """Everything one agent has seen. It can only cite what is in here."""
    passages: Dict[str, Chunk] = field(default_factory=dict)
    calculations: Dict[str, Calculation] = field(default_factory=dict)

    def add_passage(self, chunk: Chunk) -> str:
        for label, known in self.passages.items():
            if known.chunk_id == chunk.chunk_id:
                return label
        label = f"P{len(self.passages) + 1}"
        self.passages[label] = chunk
        return label

    def add_calculation(self, expression: str, value: float) -> str:
        label = f"C{len(self.calculations) + 1}"
        self.calculations[label] = Calculation(label, expression, value)
        return label

    def known_figures(self) -> List[Figure]:
        return [f for chunk in self.passages.values() for f in figures(chunk.index_text)]


def check_claim(claim: dict, evidence: Evidence, question: str = "") -> List[str]:
    """Return the problems with one claim. An empty list means it is supported."""
    text = str(claim.get("text", "")).strip()
    citations = [c for c in claim.get("citations") or [] if isinstance(c, dict)]
    if not text:
        return ["the claim is empty"]
    if not citations:
        return ["it cites nothing"]

    problems, sources, passages_cited = [], [], 0
    for citation in citations:
        label, quote = str(citation.get("source", "")), str(citation.get("quote") or "")
        if label in evidence.calculations:
            result = evidence.calculations[label].value
            # A share may be stated as a fraction or a percentage: 0.25 and 25% are the same result.
            sources += [_exact(result), _exact(result, "%"), _exact(result * 100, "%")]
            continue
        chunk = evidence.passages.get(label)
        if chunk is None:
            problems.append(f"{label or 'a citation'} is not a passage or calculation you have seen")
        elif len(flat(quote)) < MIN_QUOTE_CHARS:
            problems.append(f"the quote from {label} is missing or too short")
        elif flat(quote) not in flat(chunk.text):
            problems.append(f"the quote from {label} is not in that passage; copy it exactly")
        else:
            passages_cited += 1
            sources += figures(quote)
            # The heading a passage sits under often holds its period, as in 'FY2026 results'.
            sources += [f for f in figures(f"{chunk.header} {chunk.metadata.get('date', '')}") if is_year(f)]
    if not problems and not passages_cited:
        problems.append("it needs at least one quoted passage, not only a calculation")
    asked_years = {f.value for f in figures(question) if is_year(f)}
    for figure in figures(text):
        if is_year(figure) and figure.value in asked_years:
            continue
        if not problems and not any(figure.matches(source) for source in sources):
            problems.append(f"the figure {figure.text} is not in the cited quotes or calculations")
    return problems


def _exact(value: float, unit: str = "") -> Figure:
    return Figure(str(value), value, 0.0, unit)


def check_rewrite(text: str, inputs: List[str], markers: List[str]) -> List[str]:
    """
    Check a report written from earlier results: no new figures and no invented citation markers.
    Bare whole numbers up to 10 are ignored, because reports count things ('3 risks').
    """
    known = [f for source in inputs for f in figures(source)]
    problems = []
    body = re.sub(r"(?m)^\s*\d+[.)]\s", "", text)
    used = set(re.findall(r"\[([\w-]+\.\d+)\]", body))
    for marker in sorted(used - set(markers)):
        problems.append(f"citation [{marker}] does not exist")
    body = re.sub(r"\[[\w-]+\.\d+\]", "", body)
    for figure in figures(body):
        trivial = figure.unit == "" and figure.step == 1 and figure.value <= 10
        if not trivial and not any(figure.matches(source) for source in known):
            problems.append(f"the figure {figure.text} is not in the findings")
    if markers and not used:
        problems.append("no finding is cited; keep the [subtask.number] markers")
    return list(dict.fromkeys(problems))
