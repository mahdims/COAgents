"""Paired comparison of two eval_search.py outputs (same instances and seeds).

  python scripts/training/compare_search.py released.jsonl finetuned.jsonl --margin 0.002

Prints the mean gap of each, the mean paired difference (B - A) with a bootstrap 95 %
interval, and whether B is non-inferior: the upper end of the interval is below the
margin (in gap units; 0.002 = 0.2 percentage points).
"""
import argparse
import json

import numpy as np


def load(path):
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[(r["instance"], r["seed"])] = r
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a"); p.add_argument("b")
    p.add_argument("--margin", type=float, default=0.002)
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    A, B = load(args.a), load(args.b)
    keys = sorted(set(A) & set(B))
    ga = np.array([A[k]["gap"] for k in keys]); gb = np.array([B[k]["gap"] for k in keys])
    d = gb - ga
    rng = np.random.default_rng(args.seed)
    boots = d[rng.integers(0, len(d), size=(args.boot, len(d)))].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    res = {"pairs": len(keys), "gap_a": ga.mean(), "gap_b": gb.mean(), "diff_b_minus_a": d.mean(),
           "ci95": [lo, hi], "identical_cost": int((np.abs(d) < 1e-12).sum()), "b_better": int((d < -1e-12).sum()),
           "b_worse": int((d > 1e-12).sum()), "margin": args.margin, "non_inferior": bool(hi < args.margin)}
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
