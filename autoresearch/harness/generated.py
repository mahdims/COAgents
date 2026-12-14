"""Generated instance sets with HGS references, built on a cluster.

Instances come from the training pipeline's generator (training/vrp/instances.py), so
the harness and training share one distribution; the harness owns seeds 30000000 and
up, which training never uses. Three steps, so references can run as an array job:

    python -m autoresearch.harness.generated make --dir <out>/gval1 --split holdout \
        --per-stratum 150 --seed-base 30000000 --gen-path <checkout with training/>
    python -m autoresearch.harness.generated ref --dir <out>/gval1 --task $K --ntasks 40 --seconds 60
    python -m autoresearch.harness.generated finish --dir <out>/gval1

`make` writes the instances and a manifest without references; `ref` runs HGS on every
ntasks-th instance and stores routes and checker cost under refs/; `finish` puts the
references into manifest.json and refuses if any is missing or infeasible. The finished
folder is a set for `sets.load`.
"""
import argparse
import importlib
import json
import os
import subprocess
import sys
import time

from autoresearch.harness import checker
from autoresearch.harness.sets import file_hash

STRATA = [("cvrp", 50), ("cvrp", 100), ("vrptw", 50), ("vrptw", 100)]
HARNESS_SEEDS = 30000000


def make(d, split, per_stratum, seed_base, gen_path):
    if seed_base < HARNESS_SEEDS:
        raise SystemExit("harness sets use seeds 30000000 and up")
    if os.path.exists(os.path.join(d, "manifest.json")):
        raise SystemExit(f"{d} exists; sets are immutable")
    os.makedirs(d, exist_ok=True)
    sys.path.insert(0, os.path.abspath(gen_path))
    gen = importlib.import_module("training.vrp.instances")
    gen_commit = subprocess.run(["git", "-C", gen_path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    items, seen = [], set()
    for s, (problem, n) in enumerate(STRATA):
        for k in range(per_stratum):
            seed = seed_base + s * 100000 + k
            inst = gen.generate(problem, n, seed, f"{problem}{n}_{seed}")
            key = gen.coordinate_hash(inst.xy, inst.demand)
            if key in seen:
                raise SystemExit(f"duplicate instance at seed {seed}")
            seen.add(key)
            tmp = os.path.join(d, ".tmp.txt")
            gen.write(inst._replace(name="instance"), tmp)   # no seed in the file
            h = file_hash(tmp)
            os.replace(tmp, os.path.join(d, f"{h[:16]}.txt"))
            items.append({"id": h[:16], "file": f"{h[:16]}.txt", "sha256": h, "problem": problem, "n": n,
                          "stratum": f"{problem}{n}", "source": f"generated seed {seed}", "coord_hash": key,
                          "ref": None, "ref_kind": None})
    m = {"set": os.path.basename(d.rstrip("/")), "split": split, "items": items,
         "selection": {"kind": "generated", "per_stratum": per_stratum, "seed_base": seed_base,
                       "generator": "training/vrp/instances.py", "generator_commit": gen_commit}}
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(m, f, indent=1)
    print(f"{len(items)} instances in {d}")


def ref(d, task, ntasks, seconds):
    from pyvrp import solve
    from pyvrp.stop import MaxRuntime
    sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "problems", "vrp", "heuristics"))
    from InstanceReader import InstanceReader
    m = json.load(open(os.path.join(d, "manifest.json")))
    os.makedirs(os.path.join(d, "refs"), exist_ok=True)
    for it in m["items"][task::ntasks]:
        out = os.path.join(d, "refs", it["id"] + ".json")
        if os.path.exists(out):
            continue
        path = os.path.join(d, it["file"])
        inst = InstanceReader(path)
        inst.setDistanceType(True)
        inst.read()
        inst.BuildPyVRPData()
        t = time.process_time()
        res = solve(inst.pyVRPData, stop=MaxRuntime(seconds), seed=1, display=False)
        routes = [[int(v) for v in r.visits()] for r in res.best.routes()]
        v = checker.check(checker.parse(path), routes)
        rec = {"routes": routes, "cost": v.cost, "feasible": v.feasible, "errors": v.errors[:3],
               "seconds": seconds, "cpu": round(time.process_time() - t, 1), "seed": 1}
        with open(out + ".tmp", "w") as f:
            json.dump(rec, f)
        os.replace(out + ".tmp", out)
        print(it["id"], it["stratum"], round(v.cost, 6), v.feasible, flush=True)


def finish(d):
    p = os.path.join(d, "manifest.json")
    m = json.load(open(p))
    bad = []
    for it in m["items"]:
        r = os.path.join(d, "refs", it["id"] + ".json")
        if not os.path.exists(r):
            bad.append(f"{it['id']}: no reference")
            continue
        rec = json.load(open(r))
        if not rec["feasible"]:
            bad.append(f"{it['id']}: infeasible reference {rec['errors']}")
            continue
        it["ref"], it["ref_kind"] = rec["cost"], f"HGS {rec['seconds']} s"
    if bad:
        raise SystemExit("\n".join(bad[:20]) + f"\n{len(bad)} problems; manifest not finished")
    with open(p + ".tmp", "w") as f:
        json.dump(m, f, indent=1)
    os.replace(p + ".tmp", p)
    print(f"finished {len(m['items'])} references")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make")
    a.add_argument("--dir", required=True)
    a.add_argument("--split", required=True, choices=["dev", "holdout"])
    a.add_argument("--per-stratum", type=int, required=True)
    a.add_argument("--seed-base", type=int, required=True)
    a.add_argument("--gen-path", required=True)
    b = sub.add_parser("ref")
    b.add_argument("--dir", required=True)
    b.add_argument("--task", type=int, required=True)
    b.add_argument("--ntasks", type=int, required=True)
    b.add_argument("--seconds", type=float, default=60)
    c = sub.add_parser("finish")
    c.add_argument("--dir", required=True)
    x = ap.parse_args()
    if x.cmd == "make":
        make(x.dir, x.split, x.per_stratum, x.seed_base, x.gen_path)
    elif x.cmd == "ref":
        ref(x.dir, x.task, x.ntasks, x.seconds)
    else:
        finish(x.dir)


if __name__ == "__main__":
    main()
