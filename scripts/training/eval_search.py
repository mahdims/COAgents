"""Search quality of a pair of checkpoints on test instances, with fixed seeds.

Runs the COAgents search (HyperHeuristic) on instances [start, start+count) of a
dataset with a fixed iteration budget and seed, and appends one JSON line per instance.
Run it once with the released checkpoints and once with fine-tuned ones on the same
instances and seeds for a paired comparison (compare_search.py).

  python scripts/training/eval_search.py -d dataset/MVMoE_data -t vrptw --moves released \
      --jump released --start 0 --count 50 --iters 200 --seed 0 --out released.jsonl
"""
import argparse
import contextlib
import io
import json
import os
import random
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [REPO, os.path.join(REPO, "core"), os.path.join(REPO, "problems", "vrp"), os.path.join(REPO, "problems", "vrp", "heuristics"), os.path.join(REPO, "model")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-d", "--data_dir", default="dataset/MVMoE_data")
    p.add_argument("-t", "--problem", default="vrptw", choices=["vrptw", "cvrp"])
    p.add_argument("--moves", default="released", help="released or a checkpoint .pth / directory")
    p.add_argument("--jump", default="released", help="released or a checkpoint .pth / directory")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--time_limit", type=float, default=2000.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.environ["COAGENTS_DEVICE"] = a.device

    import numpy as np
    import torch as th
    from HyperHeuristic import HyperHeuristic
    from InstanceReader import InstanceReader
    from inferance import deploy_model
    from training import models
    from training.core import checkpoint

    th.set_num_threads(a.threads)

    def load(kind, spec):
        path = models.released_checkpoint(kind, a.problem) if spec == "released" else (
            checkpoint.latest(spec) if os.path.isdir(spec) else spec)
        m = models.build(kind, a.problem)
        checkpoint.load(path, m, weights_only=True)
        if kind == "moves":
            m.loss_solutions = False ; m.loss_heuristics = False
        m.eval()
        return deploy_model(m, device_id=-1 if a.device == "cpu" else 0), path

    model, mpath = load("moves", a.moves)
    model_e2e, jpath = load("jump", a.jump)
    data_dir = a.data_dir if os.path.isabs(a.data_dir) else os.path.join(REPO, a.data_dir)
    with open(os.path.join(data_dir, "BestObj.json")) as f:
        bks_all = json.load(f)
    for i in range(a.start, a.start + a.count):
        name = f"instance_{i}"
        random.seed(a.seed); np.random.seed(a.seed); th.manual_seed(a.seed)
        inst = InstanceReader(os.path.join(data_dir, name + ".txt"))
        inst.setDistanceType(True); inst.read(); inst.BuildPyVRPData()
        alg = HyperHeuristic(inst, problem_type=a.problem, model=model, modelE2E=model_e2e,
                             device_id=-1 if a.device == "cpu" else 0, verbose=False)
        alg.setTimeLimit(a.time_limit); alg.setIterLimit(a.iters); alg.setSeed(a.seed); alg.setOutput(False)
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            alg.solve(verbose=False)
        cost = alg.best.getTotalCost(); bks = bks_all[name]["cost"]
        rec = {"instance": name, "cost": cost, "bks": bks, "gap": (cost - bks) / bks, "feasible": alg.best.isFeasible(),
               "iters": alg.iter, "seconds": round(time.time() - t0, 2), "seed": a.seed,
               "moves": mpath, "jump": jpath}
        print(json.dumps(rec), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
