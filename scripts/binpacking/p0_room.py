"""Step P0 of the admission gate for 2D bin packing: is there room above the
lower bound at all? (docs/ideas/shared-modules-plan.md, sections 11.3, 11.4)

For every class and size, generated dev instances get the lower bound of
problems/binpacking/bounds.py and the best of a multi-start of constructive
heuristics (problems/binpacking/constructive.py). The best bin count is recorded
after each checkpoint number of starts, so the table shows whether room is still
shrinking with more starts.

    python scripts/binpacking/p0_room.py run --count 30 --checkpoints 100 1000 --out p0.jsonl --workers 10
    python scripts/binpacking/p0_room.py report p0.jsonl

One instance per process task, each single-threaded; CPU is process time.
"""
import argparse
import collections
import json
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)

import numpy as np

from problems.binpacking.instance import CLASSES, generate, seed_of
from problems.binpacking.bounds import lower_bound
from problems.binpacking.constructive import multistart
from problems.binpacking.decoder import redecode

SIZES = (100, 200, 500)


def run_one(task) :
    (cls, n, index, checkpoints) = task
    inst = generate("dev", cls, n, index)
    t0 = time.process_time()
    (lb, who, vals) = lower_bound(inst)
    t_bound = time.process_time() - t0
    # No early stop at the bound, so every checkpoint is measured
    r = multistart(inst, max(checkpoints), seed=seed_of("dev", cls, n, index), lower=0)
    assert redecode(inst, r["best"]) , "best solution does not re-decode"
    assert lb <= r["bins"] , (inst.name, lb, r["bins"])
    at = {}
    for c in checkpoints :
        (_, cpu, bins) = r["curve"][c - 1]
        at[str(c)] = {"bins" : bins, "cpu" : round(cpu, 3)}
    return {"name" : inst.name, "cls" : cls, "n" : n, "index" : index, "lb" : lb, "lb_by" : who, "bounds" : vals,
            "bound_cpu" : round(t_bound, 3), "at" : at, "per_heur" : r["per_heur"], "lost" : r["lost"],
            "lost_better" : r["lost_better"], "best_origin" : r["best"].origin,
            "area_ratio" : round(float(inst.area.sum()) / (inst.W * inst.H), 3)}


def cmd_run(args) :
    from concurrent.futures import ProcessPoolExecutor
    tasks = [(c, n, i, tuple(args.checkpoints)) for n in args.sizes for c in args.classes for i in range(args.count)]
    tasks.sort(key=lambda t : -t[1])                  # big instances first
    with open(args.out, "a") as f, ProcessPoolExecutor(args.workers) as ex :
        for (k, rec) in enumerate(ex.map(run_one, tasks, chunksize=1)) :
            f.write(json.dumps(rec) + "\n") ; f.flush()
            if (k + 1) % 50 == 0 : print(f"{k + 1}/{len(tasks)}", flush=True)


def cmd_report(args) :
    recs = [json.loads(l) for l in open(args.path)]
    cps = sorted({int(c) for r in recs for c in r["at"]})
    hi = str(cps[-1])
    cells = collections.defaultdict(list)
    for r in recs : cells[(r["cls"], r["n"])].append(r)
    head = ["class", "n", "inst", "bins (mean LB)"] + [f"room @{c}" for c in cps] + \
           [f"gap 0/1/2+ @{hi}", f"excess % @{hi}", "LB by (L0/L1/L2/DFF)", f"CPU s @{hi}", "shelf lost (better)"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for (cls, n) in sorted(cells) :
        rs = cells[(cls, n)]
        lbs = np.array([r["lb"] for r in rs])
        row = [str(cls), str(n), str(len(rs)), f"{lbs.mean():.1f}"]
        for c in cps :
            row.append(str(sum(r["at"][str(c)]["bins"] - r["lb"] >= 1 for r in rs)))
        gaps = np.array([r["at"][hi]["bins"] - r["lb"] for r in rs])
        row.append(f"{(gaps == 0).sum()}/{(gaps == 1).sum()}/{(gaps >= 2).sum()}")
        row.append(f"{100 * (gaps / lbs).mean():.2f}")
        by = collections.Counter(r["lb_by"].split(":")[0] for r in rs)
        row.append("/".join(str(by.get(k, 0)) for k in ("L0", "L1", "L2", "DFF")))
        row.append(f"{np.mean([r['at'][hi]['cpu'] for r in rs]):.2f}")
        row.append(f"{sum(sum(r['lost'].values()) for r in rs)} ({sum(r['lost_better'] for r in rs)})")
        print("| " + " | ".join(row) + " |")


def main() :
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--classes", type=int, nargs="+", default=list(CLASSES))
    a.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    a.add_argument("--count", type=int, default=30)
    a.add_argument("--checkpoints", type=int, nargs="+", default=[100, 1000])
    a.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a.add_argument("--out", required=True)
    b = sub.add_parser("report")
    b.add_argument("path")
    args = ap.parse_args()
    (cmd_run if args.cmd == "run" else cmd_report)(args)


if __name__ == "__main__" :
    main()
