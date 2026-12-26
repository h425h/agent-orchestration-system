"""Small-sample statistics: intervals and paired tests, with no dependency beyond the standard library."""
import math
import random
from typing import Dict, List, Sequence, Tuple


def bootstrap_interval(values: Sequence[float], rounds: int = 4000, seed: int = 0) -> Tuple[float, float]:
    """95% interval for the mean, resampling tasks."""
    if not values:
        return (float("nan"), float("nan"))
    rng, n = random.Random(seed), len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def mcnemar(before: Sequence[bool], after: Sequence[bool]) -> Dict[str, float]:
    """Exact paired test on the same tasks: how surprising is this split of the disagreements?"""
    gained = sum(1 for b, a in zip(before, after, strict=True) if a and not b)
    lost = sum(1 for b, a in zip(before, after, strict=True) if b and not a)
    n = gained + lost
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n if n else 0.5
    return {"gained": gained, "lost": lost, "p": min(1.0, 2 * tail)}


def auc(positives: List[float], negatives: List[float]) -> float:
    """Chance that a random positive scores above a random negative."""
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def wilson(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """95% interval for a success rate. Stays sensible for small samples and for 0% or 100%."""
    if not total:
        return 0.0, 1.0
    rate, spread = successes / total, z * z / total
    middle = (rate + spread / 2) / (1 + spread)
    half = z * ((rate * (1 - rate) + spread / 4) / total) ** 0.5 / (1 + spread)
    return max(0.0, middle - half), min(1.0, middle + half)
