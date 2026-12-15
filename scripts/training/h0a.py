"""Stage-0 check H0(a) on routing: does an oracle move choice inside a basin beat a random one?

Runs one arm of the solver on items [start, start+count) of a generated set (the harness's
manifest format: <set>/manifest.json or <set>/<set>.json with items {id, file, problem, n, ref}), with a wall-clock
budget per item (60 s per 100 customers) measured by the solver itself, and appends one JSON
line per item. All arms descend each basin root with three sweeps first (descend3).

Arms:
  nonet            descend3, no moves inside a basin (jump again after the descent)
  network          descend3, then the released move network
  random_best      descend3, then a random untried move on the basin's best solution
  oracle_sweep     descend3, then the best (solution, move) by move + one sweep (K lowest-key solutions)
  oracle_full      the same with move + full descent
  <oracle>_free    the oracle's lookahead time is kept off the clock
  learned          descend3, then at stalls the pair with the highest move-network score (--moves)
  <oracle>_gate    the oracle acts only when predicted to beat the basin's best, else jumps at once

  python scripts/training/h0a.py --set ~/scratch/autoresearch-data/sets/gval1 --arm random_best \
      --start 0 --count 10 --out h0a/random_best_0.jsonl
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import random
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [REPO, os.path.join(REPO, "core"), os.path.join(REPO, "problems", "vrp"),
                os.path.join(REPO, "problems", "vrp", "heuristics"), os.path.join(REPO, "model")]

ARMS = ("nonet", "network", "random_best", "oracle_sweep", "oracle_full", "oracle_sweep_free", "oracle_full_free",
        "oracle_sweep_gate", "oracle_full_gate", "oracle_sweep_gate_free", "oracle_full_gate_free", "learned")


def item_seed(set_name: str, item_id: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{set_name}/{item_id}/h0a".encode()).digest()[:4], "little")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True, help="set directory holding <name>.json and the instance files")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--stride", type=int, default=1, help="take every stride-th item from start (pilots)")
    p.add_argument("--seconds-per-100", type=float, default=60.0)
    p.add_argument("--descend-sweeps", type=int, default=3)
    p.add_argument("--candidates", type=int, default=4, help="oracles: lowest-key solutions examined")
    p.add_argument("--free-wall-factor", type=float, default=30.0,
                   help="free oracles: stop at this multiple of the budget in wall time (recorded as capped)")
    p.add_argument("--charge-ms", type=float, default=0.0, help="free oracles: ms charged per decision")
    p.add_argument("--top-k", type=int, default=1, help="oracles: uniform pick among the top k pairs")
    p.add_argument("--moves", default="released", help="moves checkpoint (.pth or directory) for network/learned arms")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    import numpy as np
    import torch as th
    from HyperHeuristic import HyperHeuristic
    from InstanceReader import InstanceReader
    from inferance import deploy_model
    from training import models
    from training.core import checkpoint
    from training.vrp.rollout_adapter import RolloutVRPAdapter

    th.set_num_threads(1)
    set_dir = os.path.expanduser(a.set)
    set_name = os.path.basename(os.path.normpath(set_dir))
    manifest = next(os.path.join(set_dir, n) for n in ("manifest.json", set_name + ".json")
                    if os.path.exists(os.path.join(set_dir, n)))
    with open(manifest) as f:
        items = json.load(f)["items"]

    nets = {}

    def net(kind, problem):
        if (kind, problem) not in nets:
            m = models.build(kind, problem)
            path = models.released_checkpoint(kind, problem)
            if kind == "moves" and a.moves != "released":
                path = checkpoint.latest(a.moves) if os.path.isdir(a.moves) else a.moves
            checkpoint.load(path, m, weights_only=True)
            if kind == "moves":
                m.loss_solutions = False ; m.loss_heuristics = False
            m.eval()
            nets[(kind, problem)] = deploy_model(m, device_id=-1)
        return nets[(kind, problem)]

    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {json.loads(l)["id"] for l in f if l.strip()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    todo = [it for it in items[a.start::a.stride][: a.count] if it["id"] not in done]

    def make(it, seed):
        random.seed(seed) ; np.random.seed(seed) ; th.manual_seed(seed)
        inst = InstanceReader(os.path.join(set_dir, it["file"]))
        inst.setDistanceType(True) ; inst.read() ; inst.BuildPyVRPData()
        problem = it["problem"]
        alg = HyperHeuristic(inst, problem_type=problem, model=net("moves", problem), modelE2E=net("jump", problem),
                             device_id=-1, verbose=False, adapter=RolloutVRPAdapter(inst, problem))
        alg.setIterLimit(10 ** 9) ; alg.setSeed(seed) ; alg.setOutput(False)
        alg.descendRootSweeps = a.descend_sweeps
        alg.descendRootNoNetwork = a.arm == "nonet"
        if a.arm not in ("nonet", "network"):
            alg.stallPolicy = a.arm.replace("_free", "").replace("_gate", "")
            alg.stallGate = "_gate" in a.arm
            alg.stallFree = a.arm.endswith("_free")
            alg.stallCharge = a.charge_ms / 1000.
            alg.stallTopK = a.top_k
            alg.stallCandidates = a.candidates
        return alg

    # untimed warm-up per process (first solves pay for lazy imports and caches; harness F62)
    for problem in sorted({it["problem"] for it in todo}):
        it = next(i for i in todo if i["problem"] == problem)
        alg = make(it, 0) ; alg.setTimeLimit(2.0) ; alg.stallWallLimit = 10.0
        with contextlib.redirect_stdout(io.StringIO()):
            alg.solve(verbose=False)

    for it in todo:
        seed = item_seed(set_name, it["id"])
        problem = it["problem"]
        alg = make(it, seed)
        budget = a.seconds_per_100 * it["n"] / 100.
        alg.setTimeLimit(budget)
        if alg.stallFree:
            alg.stallWallLimit = a.free_wall_factor * budget
        t0, c0 = time.time(), time.process_time()
        with contextlib.redirect_stdout(io.StringIO()):
            alg.solve(verbose=False)
        cost = alg.best.getTotalCost()
        st = getattr(alg, "stall", None)
        rec = {"id": it["id"], "stratum": it.get("stratum"), "problem": problem, "n": it["n"], "arm": a.arm + (f"_c{a.charge_ms:g}" if a.charge_ms else "") + (f"_top{a.top_k}" if a.top_k > 1 else ""),
               "cost": cost, "ref": it["ref"], "gap_pp": 100. * (cost - it["ref"]) / it["ref"],
               "feasible": bool(alg.best.isFeasible()), "iters": alg.iter, "budget": budget,
               "wall": round(time.time() - t0, 2), "cpu": round(time.process_time() - c0, 2), "seed": seed,
               "decisions": st.decisions if st else None,
               "lookahead_s": round(st.lookahead_seconds, 2) if st else None,
               "free_s": round(st.free_seconds, 2) if st else None,
               "gated": st.gated if st else None, "mismatches": st.mismatches if st else None, "hits": st.hits if st else None,
               "capped": bool(getattr(alg, "stallCapped", False))}
        print(json.dumps(rec), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
