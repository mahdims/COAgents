"""Record the full search trajectory of a seeded solve, or compare two recordings.

Use it to show that a change leaves the search unchanged: record once on the
reference checkout and once on the changed one, then compare. Every solution
added to the history is recorded with its parent, the heuristic that produced
it (19 = jump), its cost and its routes, so two runs compare equal only if they
took the same decisions and produced the same solutions at every step.

  # --repo selects the checkout whose code runs (default: the one holding this script)
  python scripts/profiling/compare_trajectory.py record --repo /path/to/reference -i instance_0 --iters 600 --out ref.json
  python scripts/profiling/compare_trajectory.py record -i instance_0 --iters 600 --out new.json
  python scripts/profiling/compare_trajectory.py diff ref.json new.json

`record --chunk K` forces K candidates per chunk in the Hellinger jump (only on
checkouts that have `heatmap_chunk_size`), to check that the choice does not
depend on the chunk size.
"""
import argparse
import json
import os
import random
import sys
from os import path

THIS_REPO = path.abspath(path.join(path.dirname(__file__), "..", ".."))


def cmd_record(args) :
    REPO = path.abspath(args.repo)
    sys.path[:0] = [REPO, path.join(REPO, "core"), path.join(REPO, "problems", "vrp"), path.join(REPO, "problems", "vrp", "heuristics"), path.join(REPO, "model")]
    os.environ["COAGENTS_DEVICE"] = args.device
    import numpy as np
    import torch as th
    import HyperHeuristic as HHmod
    from HyperHeuristic import HyperHeuristic
    from InstanceReader import InstanceReader
    from historyHH import HistoryHH
    from inferance import build_load_model, build_load_E2E_model, deploy_model

    th.set_num_threads(args.threads)
    options = []
    random.seed(args.seed) ; np.random.seed(args.seed) ; th.manual_seed(args.seed)
    if args.chunk > 0 :
        JUMPmod = sys.modules.get("problems.vrp") if hasattr(sys.modules.get("problems.vrp"), "E2E_heatmap_function") else HHmod
        assert hasattr(JUMPmod, "heatmap_chunk_size"), "this checkout has no chunked Hellinger selection"
        JUMPmod.heatmap_chunk_size = lambda *a, **k : args.chunk
    if args.dense_pairs is not None :
        import problems.vrp as VRPmod
        VRPmod.HELLINGER_DENSE_PAIRS = args.dense_pairs
    for item in args.option :
        (k, _, v) = item.partition("=")
        options.append((k, v))

    gpu_id = -1 if args.device == "cpu" else 0
    model    = deploy_model(build_load_model(path_checkpoint=f"/{args.problem_type}/checkpoints/"), device_id=gpu_id)
    modelE2E = deploy_model(build_load_E2E_model(path_checkpoint=f"/{args.problem_type}/checkpointsE2E/"), device_id=gpu_id)

    trajectory = []
    update = HistoryHH.update
    def recording_update(self, vertex, heuristic, sample) :
        trajectory.append([int(vertex), int(heuristic), float(sample.u[0, 0]), [int(x) for x in np.asarray(sample.t).reshape(-1)]])
        return update(self, vertex, heuristic, sample)
    HistoryHH.update = recording_update

    data_dir = path.join(REPO, args.data_dir) if not path.isabs(args.data_dir) else args.data_dir
    inst = InstanceReader(path.join(data_dir, f"{args.instance}.txt"))
    inst.setDistanceType(True) ; inst.read() ; inst.BuildPyVRPData()
    alg = HyperHeuristic(inst, problem_type=args.problem_type, model=model, modelE2E=modelE2E, device_id=gpu_id, verbose=False)
    alg.setDelta(0.025) ; alg.setTimeLimit(args.time_limit) ; alg.setIterLimit(args.iters)
    alg.setSeed(args.seed) ; alg.setOutput(False)
    for (k, v) in options :
        assert hasattr(alg.module, k), f"the jump module has no option {k}"
        setattr(alg.module, k, v)
    alg.solve(verbose=False)

    rec = {"instance": args.instance, "data_dir": args.data_dir, "iters": alg.iter, "seed": args.seed,
           "device": args.device, "cost": alg.best.getTotalCost(), "trajectory": trajectory}
    with open(args.out, "w") as f :
        json.dump(rec, f)
    print(f"RECORDED {args.out}: {len(trajectory)} solutions, {sum(1 for t in trajectory if t[1] == 19)} jumps, cost {rec['cost']:.6f}")


def cmd_diff(args) :
    with open(args.a) as f : a = json.load(f)
    with open(args.b) as f : b = json.load(f)
    (ta, tb) = (a["trajectory"], b["trajectory"])
    first = next((i for (i, (x, y)) in enumerate(zip(ta, tb)) if x != y), None)
    if first is None and len(ta) == len(tb) and a["cost"] == b["cost"] :
        print(f"IDENTICAL: {len(ta)} solutions, {sum(1 for t in ta if t[1] == 19)} jumps, cost {a['cost']:.6f}")
        return
    print(f"DIFFERENT: lengths {len(ta)} / {len(tb)}, costs {a['cost']:.6f} / {b['cost']:.6f}, first difference at step {first}")
    if first is not None :
        print("  a:", ta[first][:3]) ; print("  b:", tb[first][:3])
    sys.exit(1)


def main() :
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("record")
    q.add_argument("-d", "--data_dir", default="dataset/MVMoE_data")
    q.add_argument("-i", "--instance", default="instance_0")
    q.add_argument("-t", "--problem_type", default="vrptw", choices=["vrptw", "cvrp"])
    q.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    q.add_argument("--threads", type=int, default=1)
    q.add_argument("--iters", type=int, default=600)
    q.add_argument("--time_limit", type=float, default=36000.0)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--chunk", type=int, default=0, help="force this many Hellinger candidates per chunk (0 = default)")
    q.add_argument("--dense_pairs", type=int, default=None, help="override HELLINGER_DENSE_PAIRS (0 = always use edge lists)")
    q.add_argument("--option", action="append", default=[], help="jump module option as name=value (string values)")
    q.add_argument("--repo", default=THIS_REPO, help="checkout whose code and data are used (default: this one)")
    q.add_argument("--out", required=True)
    q = sub.add_parser("diff")
    q.add_argument("a") ; q.add_argument("b")
    args = p.parse_args()
    {"record": cmd_record, "diff": cmd_diff}[args.cmd](args)


if __name__ == "__main__" :
    main()
