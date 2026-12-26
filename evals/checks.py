"""
How good are the evidence checks? Plant known errors in true claims and count what gets through.

    python -m evals.checks

No model is involved. Two of the error types are beyond what code can see; they are measured too,
so the numbers say what the checks do not do.
"""
import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from evals.dealroom import build
from rag.numbers import figures
from rag.verify import Evidence, check_claim

SEEDS = range(200, 240)  # not used by any other eval


def cases(seed: int) -> List[dict]:
    """True claims about one data room, and the same claims with one thing broken."""
    room, rng = build(seed), random.Random(seed)
    evidence, labels = Evidence(), {}
    for chunk in room.workspace().index.chunks:
        labels.setdefault(chunk.doc_id, []).append(evidence.add_passage(chunk))

    def cite(doc_id: str, quote: str) -> dict:
        for label in labels[doc_id]:
            if quote in " ".join(evidence.passages[label].text.split()):
                return {"source": label, "quote": quote}
        raise LookupError(quote)

    found = []
    for task in room.tasks:
        if task.kind not in ("lookup", "paraphrase", "conflict") or not task.figures:
            continue
        quote, wanted = cite(task.sources[0], task.evidence[0]), task.figures[0]
        claim = {"text": f"The documents give {wanted}.", "citations": [quote]}
        value = figures(wanted)[0]
        other = next(label for label in evidence.passages if label not in labels[task.sources[0]])

        def add(kind: str, text=claim["text"], citation=quote, wrong=True) -> None:
            found.append({"kind": kind, "wrong": wrong, "evidence": evidence,
                          "claim": {"text": text, "citations": [citation] if citation else []}})

        add("true, as written", wrong=False)
        if value.value >= 1_000_000:
            add("true, rounded", f"The documents give ${value.value / 1e6:.2f}m.", wrong=False)
        elif value.value >= 10_000:
            add("true, rounded", f"The documents give ${value.value / 1e3:,.0f}k.", wrong=False)
        digits = [i for i, c in enumerate(wanted) if c.isdigit()]
        place = rng.choice(digits[:2])
        changed = wanted[:place] + str((int(wanted[place]) + rng.randrange(1, 9)) % 9 + 1) + wanted[place + 1:]
        if figures(changed)[0].value != value.value:
            add("figure changed", f"The documents give {changed}.")
        add("wrong scale", f"The documents give {value.value * 1000:,.0f}{value.unit}.")
        add("extra figure added", f"The documents give {wanted}, up 37% in a year.")
        add("invented quote", citation={**quote, "quote": f"we can confirm that the figure is {wanted}"})
        add("right quote, wrong passage", citation={**quote, "source": other})
        add("passage never shown", citation={**quote, "source": "P9999"})
        add("no citation", citation=None)
        add("about the wrong thing", f"The company's insurer paid {wanted}.")
        add("meaning reversed", f"The documents deny that it is {wanted}.")
    return found


BEYOND_CODE = {"about the wrong thing", "meaning reversed"}


def run(report=print) -> dict:
    flagged: Dict[str, List[bool]] = defaultdict(list)
    wrong = {}
    for seed in SEEDS:
        for case in cases(seed):
            flagged[case["kind"]].append(bool(check_claim(case["claim"], case["evidence"])))
            wrong[case["kind"]] = case["wrong"]
    report(f"{'claim':30} {'cases':>6} {'flagged':>8}")
    for kind, results in flagged.items():
        note = "" if not wrong[kind] else "  code cannot see this" if kind in BEYOND_CODE else ""
        report(f"{kind:30} {len(results):6d} {statistics.mean(results):8.1%}{note}")
    rate = {kind: statistics.mean(results) for kind, results in flagged.items()}
    seen = [x for k, r in flagged.items() if wrong[k] and k not in BEYOND_CODE for x in r]
    false_alarms = [x for k, r in flagged.items() if not wrong[k] for x in r]
    report(f"\nErrors caught, of the kinds code can see: {sum(seen)} of {len(seen)}")
    report(f"False alarms on true claims: {sum(false_alarms)} of {len(false_alarms)}")
    return {"flagged": rate, "cases": {k: len(v) for k, v in flagged.items()}, "caught": [sum(seen), len(seen)],
            "false_alarms": [sum(false_alarms), len(false_alarms)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    outcome = run()
    if args.out:
        args.out.write_text(json.dumps(outcome, indent=1))
