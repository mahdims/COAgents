"""Step P0 of the admission gate for 2D bin packing: is there room above the
lower bound at all? (docs/ideas/shared-modules-plan.md, sections 11.3, 11.4)

For every class and size, generated dev instances get the lower bound of
problems/binpacking/bounds.py and the best of a multi-start of constructive
heuristics (problems/binpacking/constructive.py). The best bin count is recorded
after each checkpoint number of starts, so the table shows whether room is still
shrinking with more starts.

    python scripts/binpacking/p0_room.py run --count 50 --checkpoints 300 3000 --out p0.jsonl --workers 10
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


def last_improvement(curve) -> int :
    """Start number (from 1) at which the final best count was first reached."""
    final = curve[-1][2]
    return next(i for (i, _, b) in curve if b == final)


def run_one(task) :
    (cls, n, index, checkpoints) = task
    inst = generate("dev", cls, n, index)
    t0 = time.process_time()
    (lb, who, vals) = lower_bound(inst)
    t_bound = time.process_time() - t0
    # Early stop at the bound: a gap of 0 is final, later checkpoints keep that count
    r = multistart(inst, max(checkpoints), seed=seed_of("dev", cls, n, index), lower=lb)
    assert redecode(inst, r["best"]) , "best solution does not re-decode"
    assert lb <= r["bins"] , (inst.name, lb, r["bins"])
    at = {}
    for c in checkpoints :
        (_, cpu, bins) = r["curve"][min(c, len(r["curve"])) - 1]
        at[str(c)] = {"bins" : bins, "cpu" : round(cpu, 3)}
    return {"name" : inst.name, "cls" : cls, "n" : n, "index" : index, "lb" : lb, "lb_by" : who, "bounds" : vals,
            "bound_cpu" : round(t_bound, 3), "at" : at, "per_heur" : r["per_heur"], "lost" : r["lost"],
            "lost_better" : r["lost_better"], "best_origin" : r["best"].origin,
            "starts_run" : r["starts_run"], "last_improvement" : last_improvement(r["curve"]),
            "cpu_per_start" : round(r["cpu"] / r["starts_run"], 5),
            "area_ratio" : round(float(inst.area.sum()) / (inst.W * inst.H), 3)}


def cmd_run(args) :
    from concurrent.futures import ProcessPoolExecutor
    tasks = [(c, n, i, tuple(args.checkpoints)) for n in args.sizes for c in args.classes for i in range(args.first, args.first + args.count)]
    tasks.sort(key=lambda t : -t[1])                  # big instances first
    with open(args.out, "a") as f, ProcessPoolExecutor(args.workers) as ex :
        for (k, rec) in enumerate(ex.map(run_one, tasks, chunksize=1)) :
            f.write(json.dumps(rec) + "\n") ; f.flush()
            if (k + 1) % 50 == 0 : print(f"{k + 1}/{len(tasks)}", flush=True)


def shrinking(rs, lo : str, hi : str) -> bool :
    """Room (gap >= 1) falls by more than 10 points of the instances from lo to hi starts."""
    room = lambda c : sum(r["at"][c]["bins"] - r["lb"] >= 1 for r in rs)
    return 100 * (room(lo) - room(hi)) / len(rs) > 10


def verdict(rs, hi : str) -> str :
    """Pre-registered keep rule for one cell, judged at `hi` starts (docs/ideas/binpacking-p0.md)."""
    room = sum(r["at"][hi]["bins"] - r["lb"] >= 1 for r in rs)
    big = sum(r["at"][hi]["bins"] - r["lb"] >= 2 for r in rs)
    keep = 2 * room >= len(rs) and np.median([r["lb"] for r in rs]) >= 20
    return ("firm" if 5 * big >= len(rs) else "kept") if keep else "dropped"


def cmd_report(args) :
    recs = [json.loads(l) for l in open(args.path)]
    # Extension runs (more starts on the cells whose room was still shrinking) decide those cells
    ext = collections.defaultdict(list)
    for path in args.ext or [] :
        for l in open(path) :
            r = json.loads(l) ; ext[(r["cls"], r["n"])].append(r)
    cps = sorted({int(c) for r in recs for c in r["at"]})
    (lo, hi) = (str(cps[0]), str(cps[-1]))
    cells = collections.defaultdict(list)
    for r in recs : cells[(r["cls"], r["n"])].append(r)
    head = ["class", "n", "inst", "median LB"] + [f"room @{c}" for c in cps] + \
           [f"gap 0/1/2+ @{lo}", f"gap 0/1/2+ @{hi}", f"excess % @{hi}", "LB by L0/L1/L2/DFF", "early stop",
            "last impr. (median)", "best by blf/fbs/fff", "ms per start", "shelf lost (better)", "verdict"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    kept = [] ; pending = []
    for (cls, n) in sorted(cells) :
        rs = cells[(cls, n)]
        lbs = np.array([r["lb"] for r in rs])
        row = [str(cls), str(n), str(len(rs)), f"{np.median(lbs):.0f}"]
        for c in cps :
            row.append(str(sum(r["at"][str(c)]["bins"] - r["lb"] >= 1 for r in rs)))
        for c in (lo, hi) :
            gaps = np.array([r["at"][c]["bins"] - r["lb"] for r in rs])
            row.append(f"{(gaps == 0).sum()}/{(gaps == 1).sum()}/{(gaps >= 2).sum()}")
        row.append(f"{100 * (gaps / lbs).mean():.2f}")
        by = collections.Counter(r["lb_by"].split(":")[0] for r in rs)
        row.append("/".join(str(by.get(k, 0)) for k in ("L0", "L1", "L2", "DFF")))
        row.append(str(sum(r["starts_run"] < int(hi) for r in rs)))
        row.append(f"{np.median([r['last_improvement'] for r in rs]):.0f}")
        org = collections.Counter(r["best_origin"] for r in rs)
        row.append("/".join(str(org.get(k, 0)) for k in ("blf", "fbs", "fff")))
        row.append(f"{1000 * np.mean([r['cpu_per_start'] for r in rs]):.2f}")
        row.append(f"{sum(sum(r['lost'].values()) for r in rs)} ({sum(r['lost_better'] for r in rs)})")
        if not shrinking(rs, lo, hi) :
            v = verdict(rs, hi) ; judged = (rs, hi)
        elif (cls, n) in ext and len(ext[(cls, n)]) == len(rs) :
            ers = ext[(cls, n)] ; ehi = str(max(int(c) for c in ers[0]["at"]))
            v = f"shrinking, {verdict(ers, ehi)} at {ehi}" ; judged = (ers, ehi)
        else :
            v = "shrinking, pending extension" ; judged = None ; pending.append((cls, n))
        row.append(v)
        if judged is not None and "dropped" not in v :
            (jr, jc) = judged
            kept.append((cls, n, v, sum(r["at"][jc]["bins"] - r["lb"] >= 1 for r in jr)))
        print("| " + " | ".join(row) + " |")
    firm = sum("firm" in v for (_, _, v, _) in kept)
    total = sum(k for (*_, k) in kept)
    ok = len(kept) >= 4 and len({c for (c, *_) in kept}) >= 2 and len({n for (_, n, *_) in kept}) >= 2 and total >= 150 and firm >= 1
    print(f"\nkept cells {len(kept)} (firm {firm}), classes {sorted({c for (c, *_) in kept})}, sizes {sorted({n for (_, n, *_) in kept})}, "
          f"instances with room in kept cells {total}; proceed past P0: {'yes' if ok else 'no'}"
          + (f" (cells pending their extension, not counted: {pending})" if pending else ""))


def main() :
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--classes", type=int, nargs="+", default=list(CLASSES))
    a.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    a.add_argument("--count", type=int, default=50)
    a.add_argument("--first", type=int, default=0, help="first instance index (P0 uses 0-49; the gate uses 50 and up)")
    a.add_argument("--checkpoints", type=int, nargs="+", default=[300, 3000])
    a.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a.add_argument("--out", required=True)
    b = sub.add_parser("report")
    b.add_argument("path")
    b.add_argument("--ext", nargs="*", help="extension runs that decide the cells whose room was still shrinking")
    args = ap.parse_args()
    (cmd_run if args.cmd == "run" else cmd_report)(args)


if __name__ == "__main__" :
    main()
