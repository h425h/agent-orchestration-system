"""
May the new release replace the live one? Compares results on the same tests.

A result is {"test": name, "passed": bool, "usd": cost}. Several results per test are repeated attempts.
The gate separates two questions that are easy to mix up: "is it safe to ship?" and "is it proven better?".
"""
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

from evals.stats import mcnemar

MAX_COST_RISE = 0.25
ATTEMPTS = 3  # agents vary from run to run, so passing once says little


@dataclass
class Decision:
    allowed: bool
    reasons: List[str] = field(default_factory=list)
    evidence: str = ""

    def __str__(self) -> str:
        return "\n".join([("ALLOWED" if self.allowed else "BLOCKED"), *(f"- {r}" for r in self.reasons), self.evidence])


def _group(results: Sequence[Dict[str, Any]]) -> Dict[str, List[bool]]:
    grouped: Dict[str, List[bool]] = defaultdict(list)
    for r in results:
        grouped[r["test"]].append(bool(r["passed"]))
    return grouped


def decide(live: Sequence[Dict[str, Any]], new: Sequence[Dict[str, Any]], must_pass: Sequence[str] = ()) -> Decision:
    before, after = _group(live), _group(new)
    reasons = []
    missing = sorted(set(before) - set(after)) + sorted(set(must_pass) - set(after))
    if missing:
        reasons.append(f"not tested on: {', '.join(dict.fromkeys(missing))}")
    if failing := [t for t in must_pass if t in after and not all(after[t])]:
        reasons.append(f"must-pass tests failed: {', '.join(failing)}")

    shared = sorted(set(before) & set(after))
    rate_before = [sum(before[t]) / len(before[t]) for t in shared]
    rate_after = [sum(after[t]) / len(after[t]) for t in shared]
    # Reliability counts: solved once and then failed is a worse product than solved every time.
    if broken := [t for t in shared if all(before[t]) and not any(after[t])]:
        reasons.append(f"always passed before, always fails now: {', '.join(broken)}")
    if sum(rate_after) < sum(rate_before):
        reasons.append(f"solves less: {sum(rate_after):.1f} of {len(shared)} tests, down from {sum(rate_before):.1f}")

    cost_before, cost_after = _cost_per_solved(live), _cost_per_solved(new)
    if cost_before and cost_after and cost_after > cost_before * (1 + MAX_COST_RISE):
        reasons.append(f"cost per solved test rose from ${cost_before:.3f} to ${cost_after:.3f}")

    test = mcnemar([r >= 1 for r in rate_before], [r >= 1 for r in rate_after])
    gained, lost, p = test["gained"], test["lost"], test["p"]
    better = gained > lost and p < 0.05
    evidence = (f"{'Proven better' if better else 'Not proven better'} on {len(shared)} shared tests: "
                f"{gained} gained, {lost} lost, p = {p:.2f}.\n"
                f"Passed on every attempt: {sum(r >= 1 for r in rate_after)} of {len(shared)} (live: {sum(r >= 1 for r in rate_before)}).")
    if shared and (fewest := min(len(after[t]) for t in shared)) < ATTEMPTS:
        evidence += f" Some tests ran only {fewest} time{'s' * (fewest > 1)}; {ATTEMPTS} are needed to call a result reliable."
    return Decision(not reasons, reasons, evidence)


def _cost_per_solved(results: Sequence[Dict[str, Any]]) -> float:
    solved = sum(bool(r["passed"]) for r in results)
    return sum(r.get("usd", 0.0) for r in results) / solved if solved else 0.0
