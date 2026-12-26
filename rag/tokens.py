"""Tokens for keyword search. Identifiers and codes stay whole, and their parts are indexed too."""
import re
from typing import List

_WORD = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|[A-Za-z0-9_]+(?:[.\-/][A-Za-z0-9_]+)*")
_PARTS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i if in into is it its "
    "me my no not of on or our should so than that the their them then there these they this to was we were "
    "what when where which who why will with would you your".split()
)


def stem(word: str) -> str:
    """Light suffix stripping, so 'comparisons' meets 'comparison' and 'suppressed' meets 'suppress'."""
    if len(word) <= 3 or not word.isalpha():
        return word
    for suffix, keep in (("sses", "ss"), ("ies", "y"), ("ing", ""), ("ed", ""), ("ly", ""), ("es", "e"), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss" if suffix == "s" else "\0"):
            word = word[: -len(suffix)] + keep
            break
    if len(word) > 4 and word[-1] == word[-2] and word[-1] not in "lsz":
        word = word[:-1]
    return word[:-1] if len(word) > 4 and word.endswith("e") else word


def simple_tokens(text: str) -> List[str]:
    """Baseline: lower-case runs of letters and digits."""
    return re.findall(r"[a-z0-9]+", text.lower())


def tokens(text: str) -> List[str]:
    found = []
    for match in _WORD.finditer(text):
        word = match.group()
        if "," in word:
            found.append(word.replace(",", ""))  # '$21,000' is one figure, not '21' and '000'
            continue
        lowered = word.lower()
        parts = [part.lower() for part in _PARTS.findall(word)]
        if len(parts) > 1 or "_" in word:
            found.append(lowered)  # 'co_flags', 'CPS-230', 'str.zfill' match exactly
        found += [stem(part) for part in parts if part not in STOPWORDS]
    return found
