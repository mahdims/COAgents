"""Budget-only solver entry point for COAgents (the run contract).

    python solve.py --instance <file> --type <cvrp|vrptw> --seed <int> --out <dir> --time-limit <s> [--device -1]

There is no reference cost and no iteration cap: the run ends when the caller kills it
at the time limit (the limit is passed for information; the search ignores it).
Every time the search finds a new best solution, its routes are written atomically to
<out>/incumbent.json as {"routes": [[customer, ...], ...]} (depot left out). Timing and
costs are measured by the caller, not here.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "core"))
sys.path.append(os.path.join(HERE, "problems", "vrp"))
sys.path.append(os.path.join(HERE, "problems", "vrp", "heuristics"))
sys.path.append(os.path.join(HERE, "model"))
sys.path.append(HERE)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--instance", required=True)
    p.add_argument("--type", required=True, choices=["cvrp", "vrptw"])
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--out", required=True)
    p.add_argument("--time-limit", type=float, default=None, help="budget in seconds; enforced by the caller")
    p.add_argument("--device", default=-1, type=int, help="-1 for CPU, otherwise a GPU id")
    p.add_argument("--threads", default=1, type=int)
    p.add_argument("--opt", action="append", default=[], metavar="NAME=VALUE",
                   help="set a solver attribute before solving (the attribute must exist)")
    return p.parse_args()


def _value(text):
    try:
        return json.loads(text)
    except ValueError:
        return text


def report_progress(out_dir, alg, every=0.5):
    """Background thread: write the iteration counter to <out>/progress.json, so the
    harness can report iterations per CPU-second. Reads one integer; no random draws."""
    import threading
    import time

    def loop():
        tmp = os.path.join(out_dir, ".progress.tmp")
        while True:
            time.sleep(every)
            with open(tmp, "w") as f:
                json.dump({"iter": int(getattr(alg, "iter", 0))}, f)
            os.replace(tmp, os.path.join(out_dir, "progress.json"))

    threading.Thread(target=loop, daemon=True).start()


_N_WRITES = [0]


def write_incumbent(out_dir: str, routes) -> None:
    # "n" counts improvements, so the harness can compare two runs at the same step even
    # when its polling skips some writes.
    _N_WRITES[0] += 1
    tmp = os.path.join(out_dir, ".incumbent.tmp")
    with open(tmp, "w") as f:
        json.dump({"routes": routes, "n": _N_WRITES[0]}, f)
    os.replace(tmp, os.path.join(out_dir, "incumbent.json"))
    # Full sequence of improvements, for the harness's repeatability check only.
    with open(os.path.join(out_dir, "trace.jsonl"), "a") as f:
        f.write(json.dumps({"n": _N_WRITES[0], "routes": routes}) + "\n")


def main():
    args = parse_args()
    import random
    import numpy as np
    import torch as th
    th.set_num_threads(args.threads)
    # Parts of the search draw from the global generators, not only from the solver's own.
    random.seed(args.seed)
    np.random.seed(args.seed)
    th.manual_seed(args.seed)

    from InstanceReader import InstanceReader
    from HyperHeuristic import HyperHeuristic
    from beamHH import list_routes
    from inferance import build_load_model, build_load_E2E_model, deploy_model

    class Incumbent(HyperHeuristic):
        """Writes the routes every time the search stores a new best.

        bestRoute is always assigned right after a better bestValue, so hooking its
        setter sees every improvement. Reading the routes uses no random generator, so
        the search trajectory is unchanged.
        """
        @property
        def bestRoute(self):
            return self._best_route

        @bestRoute.setter
        def bestRoute(self, code):
            self._best_route = code
            routes = [[int(c) for c in r if int(c) != 0] for r in list_routes(code)]
            write_incumbent(args.out, [r for r in routes if r])

    instance = InstanceReader(os.path.abspath(args.instance))
    instance.setDistanceType(True)
    instance.read()
    instance.BuildPyVRPData()

    model = deploy_model(build_load_model(path_checkpoint=f"/{args.type}/checkpoints/"), device_id=args.device)
    model_e2e = deploy_model(build_load_E2E_model(path_checkpoint=f"/{args.type}/checkpointsE2E/"), device_id=args.device)

    alg = Incumbent(instance, problem_type=args.type, model=model, modelE2E=model_e2e,
                    device_id=args.device, verbose=False)
    alg.setDelta(0.025)
    alg.setTimeLimit(float("inf"))
    alg.setIterLimit(sys.maxsize)
    alg.setSeed(args.seed)
    alg.setOutput(False)
    for o in args.opt:
        name, _, val = o.partition("=")
        # options the solver lacks are looked up on the jump module (e.g. jumpActiveBasin)
        target = alg if hasattr(alg, name) else alg.module
        if not hasattr(target, name):
            raise SystemExit(f"--opt {name}: the solver has no such attribute")
        setattr(target, name, _value(val))
    report_progress(args.out, alg)
    alg.solve(verbose=False)


if __name__ == "__main__":
    main()
