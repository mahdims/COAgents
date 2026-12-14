"""Paired A/B test of HyperHeuristic options on many instances.

Each arm is a set of HyperHeuristic attributes (`name:attr=value,attr=value`).
Every instance is solved once per arm with the same seed, iteration limit and
no early stop, in parallel worker processes (one torch thread each). One JSON
line per solve is appended to --out, so an interrupted test can be resumed:
solves already in the file are skipped (the settings are stored in
<out>.config.json and a resume with other settings is refused). `summary` prints per-arm mean gap,
wall time and peak memory, and the paired gap difference to the first arm with
a 95% confidence interval.

  python scripts/profiling/ab_options.py run --arms stock: binary:hellingerReference=binary \
      --first 0 --count 200 --procs 10 --out ab.jsonl
  python scripts/profiling/ab_options.py summary ab.jsonl
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import resource
import sys
import time
from os import path

REPO = path.abspath(path.join(path.dirname(__file__), "..", ".."))


def parse_arm(text) :
    (name, _, rest) = text.partition(":")
    attrs = {}
    for item in filter(None, rest.split(",")) :
        (k, _, v) = item.partition("=")
        if v in ("True", "False", "None") :
            attrs[k] = {"True" : True, "False" : False, "None" : None}[v]
            continue
        for cast in (int, float) :
            try :
                v = cast(v) ; break
            except ValueError :
                pass
        attrs[k] = v
    return name, attrs


def solve(job) :
    (arm, attrs, instance, a) = job
    sys.path[:0] = [REPO, path.join(REPO, "core"), path.join(REPO, "problems", "vrp"), path.join(REPO, "problems", "vrp", "heuristics"), path.join(REPO, "model")]
    os.environ["COAGENTS_DEVICE"] = "cpu"
    import random
    import numpy as np
    import torch as th
    from HyperHeuristic import HyperHeuristic
    from InstanceReader import InstanceReader
    from inferance import build_load_model, build_load_E2E_model, deploy_model
    th.set_num_threads(1)
    random.seed(a["seed"]) ; np.random.seed(a["seed"]) ; th.manual_seed(a["seed"])
    model    = deploy_model(build_load_model(path_checkpoint=f"/{a['problem_type']}/checkpoints/"), device_id=-1)
    modelE2E = deploy_model(build_load_E2E_model(path_checkpoint=f"/{a['problem_type']}/checkpointsE2E/"), device_id=-1)
    data_dir = path.join(REPO, a["data_dir"])
    with open(path.join(data_dir, "BestObj.json")) as f :
        bks = json.load(f)[instance]["cost"]
    inst = InstanceReader(path.join(data_dir, f"{instance}.txt"))
    inst.setDistanceType(True) ; inst.read() ; inst.BuildPyVRPData()
    alg = HyperHeuristic(inst, problem_type=a["problem_type"], model=model, modelE2E=modelE2E, device_id=-1, verbose=False)
    for (k, v) in attrs.items() :
        # Jump options live on the jump module on newer checkouts
        target = alg.module if hasattr(getattr(alg, "module", None), k) else alg
        assert hasattr(target, k), f"neither HyperHeuristic nor its jump module has attribute {k}"
        setattr(target, k, v)
    alg.setDelta(0.025) ; alg.setTimeLimit(a["time_limit"]) ; alg.setIterLimit(a["iters"])
    alg.setSeed(a["seed"]) ; alg.setOutput(False)
    t0 = time.perf_counter()
    alg.solve(verbose=False)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    cost = alg.best.getTotalCost()
    return {"arm": arm, "attrs": attrs, "instance": instance, "seed": a["seed"], "iters": alg.iter, "cost": cost, "bks": bks,
            "gap": (cost - bks) / bks, "wall_s": round(time.perf_counter() - t0, 2),
            "peak_rss_mb": round(rss / 2**20 if sys.platform == "darwin" else rss / 2**10, 1)}


def cmd_run(args) :
    arms = [parse_arm(x) for x in args.arms]
    base = {"seed": args.seed, "iters": args.iters, "time_limit": args.time_limit,
            "data_dir": args.data_dir, "problem_type": args.problem_type}
    # The settings are kept next to the results; a resume must use the same ones
    config = {"run": base, "arms": [[name, attrs] for (name, attrs) in arms]}
    config_path = args.out + ".config.json"
    if path.exists(config_path) :
        with open(config_path) as f :
            old = json.load(f)
        assert old["run"] == base, f"{args.out} was run with {old['run']}, not {base}"
        old_arms = {name : attrs for (name, attrs) in old["arms"]}
        for (name, attrs) in arms :
            assert old_arms.get(name, attrs) == attrs, f"arm {name} was run with {old_arms[name]}, not {attrs}"
        config["arms"] = old["arms"] + [[n, a] for (n, a) in config["arms"] if n not in old_arms]
    elif path.exists(args.out) :
        raise SystemExit(f"{args.out} exists without {config_path}; use a new --out")
    with open(config_path, "w") as f :
        json.dump(config, f, indent=1)
    done = set()
    if path.exists(args.out) :
        with open(args.out) as f :
            done = {(r["arm"], r["instance"]) for r in map(json.loads, f)}
    # Interleave arms so a partial run stays balanced
    jobs = [(name, attrs, f"instance_{i}", base) for i in range(args.first, args.first + args.count)
            for (name, attrs) in arms if (name, f"instance_{i}") not in done]
    print(f"{len(jobs)} solves to run ({len(done)} already in {args.out})", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.procs, maxtasksperchild=1) as pool :
        for rec in pool.imap_unordered(solve, jobs) :
            with open(args.out, "a") as f :
                f.write(json.dumps(rec) + "\n")
            print(f"{rec['arm']:>12} {rec['instance']:>13} gap {100 * rec['gap']:6.3f}% wall {rec['wall_s']:7.1f}s", flush=True)


def cmd_summary(args) :
    with open(args.file) as f :
        recs = [json.loads(x) for x in f]
    config_path = args.file + ".config.json"
    if path.exists(config_path) :
        with open(config_path) as f :
            arms = [name for (name, _) in json.load(f)["arms"]]
    else :
        arms = list(dict.fromkeys(r["arm"] for r in recs))
    by = {(r["arm"], r["instance"]) : r for r in recs}
    ref = args.ref or arms[0]
    assert ref in arms, f"no arm {ref}"
    arms = [ref] + [a for a in arms if a != ref]
    print(f"{'arm':>14} {'n':>4} {'mean gap %':>10} {'wall s':>8} {'peak MB':>8}   paired diff vs {ref} (pp, 95% CI)")
    for arm in arms :
        common = sorted(i for (a, i) in by if a == arm and (ref, i) in by)
        rs = [by[(arm, i)] for i in common]
        if not rs :
            continue
        mean = lambda xs : sum(xs) / len(xs)
        line = f"{arm:>14} {len(rs):>4} {100 * mean([r['gap'] for r in rs]):>10.3f} {mean([r['wall_s'] for r in rs]):>8.1f} {mean([r['peak_rss_mb'] for r in rs]):>8.0f}"
        if arm != ref and len(rs) > 1 :
            d = [100 * (by[(arm, i)]["gap"] - by[(ref, i)]["gap"]) for i in common]
            m = mean(d) ; sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1)) ; se = sd / math.sqrt(len(d))
            same = sum(1 for i in common if by[(arm, i)]["cost"] == by[(ref, i)]["cost"])
            line += f"   {m:+.3f} [{m - 1.96 * se:+.3f}, {m + 1.96 * se:+.3f}]  identical cost {same}/{len(d)}"
        print(line)


def main() :
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("run")
    q.add_argument("--arms", nargs="+", required=True, help="name:attr=value,... (first arm is the reference)")
    q.add_argument("-d", "--data_dir", default="dataset/MVMoE_data")
    q.add_argument("-t", "--problem_type", default="vrptw", choices=["vrptw", "cvrp"])
    q.add_argument("--first", type=int, default=0)
    q.add_argument("--count", type=int, default=16)
    q.add_argument("--iters", type=int, default=1000)
    q.add_argument("--time_limit", type=float, default=36000.0)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--procs", type=int, default=8)
    q.add_argument("--out", required=True)
    q = sub.add_parser("summary")
    q.add_argument("file")
    q.add_argument("--ref", help="reference arm (default: the first arm of the run)")
    args = p.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__" :
    main()
