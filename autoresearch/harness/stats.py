"""Metrics and paired statistics. No SciPy: bootstrap and a normal-approximation
Wilcoxon signed-rank test are implemented here."""
import math
import random
import typing


def gap_pp(cost: float, ref: float) -> float:
    return 100.0 * (cost - ref) / ref


def primal_integral_pp(curve, ref: float, budget: float, fail_gap_pp: float = 100.0) -> float:
    """(1/T) integral of the incumbent gap over [0, T], in pp; gap is fail_gap_pp before the
    first feasible incumbent. Infeasible writes are ignored."""
    t_prev, g_prev, area = 0.0, fail_gap_pp, 0.0
    best = math.inf
    for pt in curve:
        if not pt["feasible"] or pt["t"] > budget:
            continue
        if pt["cost"] >= best:
            continue
        area += g_prev * (pt["t"] - t_prev)
        t_prev, best = pt["t"], pt["cost"]
        g_prev = gap_pp(best, ref)
    area += g_prev * (budget - t_prev)
    return area / budget


def bootstrap_ci(diffs: typing.Sequence[float], strata: typing.Sequence[str], n_boot: int = 4000,
                 seed: int = 12345, alpha: float = 0.05) -> typing.Tuple[float, float, float]:
    """Mean of diffs and a percentile interval from a bootstrap resampled within strata."""
    by = {}
    for d, s in zip(diffs, strata):
        by.setdefault(s, []).append(d)
    n = len(diffs)
    mean = sum(diffs) / n
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        tot = 0.0
        for vals in by.values():
            k = len(vals)
            tot += sum(vals[rng.randrange(k)] for _ in range(k))
        stats.append(tot / n)
    stats.sort()
    lo = stats[int(alpha / 2 * n_boot)]
    hi = stats[int((1 - alpha / 2) * n_boot) - 1]
    return mean, lo, hi


def wilcoxon_p(diffs: typing.Sequence[float]) -> float:
    """Two-sided signed-rank test, normal approximation with tie correction; zeros dropped."""
    d = [x for x in diffs if abs(x) > 1e-12]
    n = len(d)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    tie_term = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(d[order[j + 1]]) - abs(d[order[i]])) < 1e-12:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = r
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    mu = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - tie_term / 48
    if var <= 0:
        return 1.0
    z = (w_plus - mu) / math.sqrt(var)
    return math.erfc(abs(z) / math.sqrt(2))
