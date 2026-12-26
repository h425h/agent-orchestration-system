"""Read the figures in a piece of text, so that code rather than a model can compare them."""
import re
from dataclasses import dataclass
from typing import List

_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mm": 1e6, "mn": 1e6, "million": 1e6,
          "b": 1e9, "bn": 1e9, "billion": 1e9, "%": 1.0, "percent": 1.0, "x": 1.0, "": 1.0}
_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
_WORD = re.compile(r"\b(" + "|".join(_WORDS) + r")\b", re.I)
_NUMBER = re.compile(
    r"(?:[$€£]\s?|(?<![\w.]))(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s?(%|percent\b|thousand\b|million\b|billion\b|mm\b|mn\b|bn\b|[kmbx]\b)?",
    re.I)


@dataclass(frozen=True)
class Figure:
    text: str
    value: float
    step: float      # the size of one unit in the last written digit: 0.1m -> 100,000
    unit: str        # '%', or '' for plain numbers and money

    def matches(self, source: "Figure") -> bool:
        """
        True when this figure restates `source`, allowing for rounding. '$4.2m' restates 4,213,000.
        '$5m' does not restate 4.6m: rounding may move a figure by at most 1%.
        """
        if self.unit != source.unit:
            return False
        difference = abs(self.value - source.value)
        return difference < 1e-9 or (difference <= self.step / 2 + 1e-9 and difference <= abs(source.value) * 0.01)


def figures(text: str) -> List[Figure]:
    text = _WORD.sub(lambda m: _WORDS[m.group(1).lower()], text)
    found = []
    for match in _NUMBER.finditer(text):
        whole, decimals, suffix = match.group(1).replace(",", ""), match.group(2) or "", (match.group(3) or "").lower()
        scale = _SCALE[suffix]
        step = scale * 10 ** -(len(decimals) - 1 if decimals else 0)
        unit = "%" if suffix in ("%", "percent") else ""
        found.append(Figure(match.group().strip(), float(whole + decimals) * scale, step, unit))
    return found


def is_year(figure: Figure) -> bool:
    return figure.unit == "" and figure.step == 1 and 1900 <= figure.value <= 2100
