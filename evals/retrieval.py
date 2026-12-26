"""
Does search find the right passage? Every design choice is switched on one at a time.

    python -m evals.retrieval                 # dev questions, used for choosing settings
    python -m evals.retrieval --split test    # held-out questions, for reporting

A result counts when a returned passage contains the evidence quote, so the score does not depend on
how the text was cut up. No model is called and nothing is spent.
"""
import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Callable, Dict, List

from evals.stats import auc, bootstrap_interval, mcnemar
from rag.chunking import Document, chunk_by_structure, chunk_fixed
from rag.index import Index
from rag.tokens import simple_tokens

HERE = Path(__file__).parent


def load_corpus() -> List[Document]:
    return [Document(p.stem, p.stem, p.read_text(encoding="utf-8"))
            for p in sorted((HERE / "corpora" / "python_reference").glob("*.txt"))]


def load_questions(split: str) -> List[dict]:
    lines = (HERE / "data" / "python_questions.jsonl").read_text(encoding="utf-8").split("\n")
    return [row for row in map(json.loads, filter(None, lines)) if row["split"] == split]


def plain(text: str) -> str:
    """Ignore line breaks, table borders and emphasis marks when looking for the evidence."""
    return re.sub(r"[\s|*]+", " ", text).lower()


BASELINE = "vectors only, fixed-size chunks (baseline)"
CHOSEN = "+ reference entries split out (chosen)"
CONTEXT_BUDGET = 4000  # characters, about 1,000 tokens


def build_systems(documents: List[Document]) -> Dict[str, tuple]:
    """name -> (index, search mode)"""
    fixed = [c for d in documents for c in chunk_fixed(d)]
    sections = [c for d in documents for c in chunk_by_structure(d, entries=False)]
    entries = [c for d in documents for c in chunk_by_structure(d)]
    old_style = Index(fixed, tokenize=simple_tokens, with_header=False)
    chosen = Index(entries)
    return {
        BASELINE: (old_style, "vector"),
        "keywords only, fixed-size chunks": (old_style, "keyword"),
        "hybrid, fixed-size chunks": (old_style, "hybrid"),
        "+ smaller chunks that follow sections": (Index(sections, tokenize=simple_tokens, with_header=False), "hybrid"),
        "+ title and section on every chunk": (Index(sections, tokenize=simple_tokens), "hybrid"),
        "+ identifier-aware tokens": (Index(sections), "hybrid"),
        CHOSEN: (chosen, "hybrid"),
        "  same, keywords only": (chosen, "keyword"),
        "  same, vectors only": (chosen, "vector"),
    }


def evaluate(index: Index, mode: str, questions: List[dict]) -> dict:
    """For each question: the rank of the evidence, and whether it fits in the context budget."""
    ranks, in_budget, timings = {}, {}, []
    for row in questions:
        start = time.perf_counter()
        hits = index.search(row["question"], k=40, mode=mode)
        timings.append((time.perf_counter() - start) * 1000)
        found = [plain(row["evidence"]) in plain(h.chunk.text) for h in hits]
        ranks[row["id"]] = found.index(True) + 1 if any(found) else None
        used, inside = 0, False
        for hit, correct in zip(hits, found, strict=True):
            used += len(hit.chunk.text)
            if used > CONTEXT_BUDGET:
                break
            inside |= correct
        in_budget[row["id"]] = inside
    return {"ranks": ranks, "in_budget": in_budget, "p50_ms": statistics.median(timings)}


def run(split: str, report: Callable[[str], None] = print) -> dict:
    documents, questions = load_corpus(), load_questions(split)
    systems = build_systems(documents)
    answerable = [q for q in questions if q["evidence"]]
    report(f"{split}: {len(answerable)} answerable questions, {len(documents)} documents\n")
    report("in 4k = the evidence is inside the first 4,000 characters of results (equal cost for every system)\n")
    report(f"{'system':46} {'in 4k':>6} {'95% interval':>14} {'hit@1':>6} {'hit@5':>6} {'MRR':>6}")
    results = {}
    for name, (index, mode) in systems.items():
        found = evaluate(index, mode, answerable)
        inside = [float(x) for x in found["in_budget"].values()]
        low, high = bootstrap_interval(inside)
        ranks = found["ranks"].values()
        row = {
            "in_budget": statistics.mean(inside), "interval": [round(low, 3), round(high, 3)],
            "hit@1": statistics.mean(r == 1 for r in ranks),
            "hit@5": statistics.mean(bool(r and r <= 5) for r in ranks),
            "mrr": statistics.mean(1 / r if r else 0 for r in ranks),
            "passages": len(index.chunks), "per_question": found["in_budget"],
        }
        results[name] = row
        report(f"{name:46} {row['in_budget']:6.2f} {f'{low:.2f} to {high:.2f}':>14} "
               f"{row['hit@1']:6.2f} {row['hit@5']:6.2f} {row['mrr']:6.2f}")

    chosen = results[CHOSEN]["per_question"]
    test = mcnemar(list(results[BASELINE]["per_question"].values()), list(chosen.values()))
    report(f"\nChosen against baseline: {test['gained']} questions gained, {test['lost']} lost "
           f"(exact McNemar p = {test['p']:.3f})")
    index = systems[CHOSEN][0]
    best = {q["id"]: max((h.coverage for h in index.search(q["question"], k=5)), default=0.0) for q in questions}
    separation = auc([best[q["id"]] for q in answerable], [best[q["id"]] for q in questions if not q["evidence"]])
    report(f"Answerable or not, judged by term coverage: AUC {separation:.2f}")
    by_kind = {kind: statistics.mean(chosen[q["id"]] for q in answerable if q["kind"] == kind)
               for kind in ("identifier", "plain", "paraphrase")}
    report("By question kind: " + ", ".join(f"{kind} {value:.2f}" for kind, value in by_kind.items()))
    return {"split": split, "systems": results, "against_baseline": test, "by_kind": by_kind, "coverage_auc": separation}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--out", help="write the full result as JSON")
    args = parser.parse_args()
    outcome = run(args.split)
    if args.out:
        Path(args.out).write_text(json.dumps(outcome, indent=1))
