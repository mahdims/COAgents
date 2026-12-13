"""Analyse A/B results from ab_moves_input.py (one or more JSON files).

Primary test (non-inferiority of `--treat` against `--base`): per instance, average the gap
over seeds for each variant, take the difference treat - base, and report the mean with a
one-sided 95% upper bound (t and bootstrap). Treat is non-inferior if the bound is below
`--margin` (in percentage points). Also reports the seed-to-seed noise floor of the base,
the share of instances worse by more than 1 pp, gap at fixed solution counts and at equal
wall time (from the per-run trajectories), and timings.

Usage: python scripts/profiling/ab_analyze.py runs/ab_main_*/task_*.json --margin 0.15
"""
import argparse, glob, json, collections
import numpy as np
from scipy import stats


def best_at(traj, key, limit, bks):
    """Gap of the best cost found within `limit` (key 0 = solutions stored, 1 = seconds)."""
    c = [t[2] for t in traj if t[key] <= limit]
    return (min(c) - bks) / bks if c else np.nan


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--base", default="stock")
    ap.add_argument("--treat", default="active")
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--exclude", default="", help="instance ids to leave out, e.g. 100-115")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()

    res = []
    for pat in a.files:
        for f in glob.glob(pat):
            res += json.load(open(f))["results"]
    excl = set()
    if a.exclude:
        lo, hi = map(int, a.exclude.split("-")); excl = set(range(lo, hi + 1))
    by = collections.defaultdict(dict)              # (variant, instance) -> {seed: run}
    for r in res:
        if r["instance"] in excl: continue
        by[(r["variant"], r["instance"])][r["seed_id"]] = r
    inst = sorted({k for (v, k) in by if v == a.base} & {k for (v, k) in by if v == a.treat})
    seeds = sorted(set.intersection(*[set(by[(a.base, k)]) & set(by[(a.treat, k)]) for k in inst]))
    pct = lambda x: 100 * x

    def gaps(v, field=lambda r: r["gap_bks"]):
        return np.array([[field(by[(v, k)][s]) for s in seeds] for k in inst])

    gb, gt = gaps(a.base), gaps(a.treat)
    d = pct(gt.mean(1) - gb.mean(1))
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    ub_t = d.mean() + stats.t.ppf(0.95, n - 1) * se
    rng = np.random.default_rng(0)
    boots = d[rng.integers(0, n, size=(a.boot, n))].mean(1)
    ub_b = np.quantile(boots, 0.95)
    print(f"instances {n}, seeds {seeds}, runs {len(res)}")
    print(f"mean gap  {a.base}: {pct(gb.mean()):.3f}%   {a.treat}: {pct(gt.mean()):.3f}%")
    print(f"diff {a.treat}-{a.base}: mean {d.mean():+.3f} pp, se {se:.3f}, one-sided 95% upper bound "
          f"t {ub_t:+.3f} / bootstrap {ub_b:+.3f}  -> {'NON-INFERIOR' if max(ub_t, ub_b) < a.margin else 'not shown'} at {a.margin} pp")
    print(f"two-sided 95% CI [{d.mean() - stats.t.ppf(0.975, n - 1) * se:+.3f}, {d.mean() + stats.t.ppf(0.975, n - 1) * se:+.3f}] pp;"
          f" Wilcoxon p {stats.wilcoxon(d).pvalue:.3f} (descriptive)")
    if len(seeds) >= 2:
        noise = pct(gb[:, 0] - gb[:, 1]); single = pct(gt[:, 0] - gb[:, 0])
        print(f"noise floor: sd({a.base} seed0-seed1) {noise.std(ddof=1):.3f} pp vs sd({a.treat}-{a.base}, seed0) {single.std(ddof=1):.3f} pp")
    print(f"instances where {a.treat} is worse by >1 pp: {np.mean(d > 1):.1%}, better by >1 pp: {np.mean(d < -1):.1%}")

    # secondary: gap at fixed numbers of stored solutions and at equal wall time
    for lim in (100, 250, 500):
        f = lambda r: best_at(r["traj"], 0, lim, r["bks"])
        dd = pct(np.nanmean(gaps(a.treat, f), 1) - np.nanmean(gaps(a.base, f), 1))
        print(f"after {lim:4d} solutions: diff {np.nanmean(dd):+.3f} pp (se {np.nanstd(dd, ddof=1) / np.sqrt(n):.3f})")
    tb = np.array([[by[(a.base, k)][s]["wall"] for s in seeds] for k in inst])
    tt = np.array([[by[(a.treat, k)][s]["wall"] for s in seeds] for k in inst])
    eq = lambda r, lim: best_at(r["traj"], 1, lim, r["bks"])
    ge = np.array([[eq(by[(a.base, k)][s], by[(a.treat, k)][s]["wall"]) for s in seeds] for k in inst])
    de = pct(gt.mean(1) - np.nanmean(ge, 1))
    print(f"equal wall time ({a.base} cut at {a.treat}'s time): diff {np.nanmean(de):+.3f} pp (se {np.nanstd(de, ddof=1) / np.sqrt(n):.3f})")
    for lab, key in (("wall", "wall"), ("moves net", "t_moves"), ("jump net", "t_jump"), ("heuristics", "t_heur")):
        mb = np.mean([by[(a.base, k)][s][key] for k in inst for s in seeds])
        mt = np.mean([by[(a.treat, k)][s][key] for k in inst for s in seeds])
        if mt > 0:
            print(f"{lab:11s} {a.base} {mb:7.2f} s   {a.treat} {mt:7.2f} s   ratio {mb / mt:5.2f}x")
