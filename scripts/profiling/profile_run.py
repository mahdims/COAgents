"""Profile one COAgents run: wall time per phase and peak memory.

Runs the HyperHeuristic search on a single instance with a small, fixed
iteration budget and prints (and optionally appends to a JSONL file) one
record with:

  * total wall time and iterations reached, final cost and gap to the BKS
  * time and call count of each phase: node/move agent inference,
    jump agent inference, local-search heuristics, jump decoding
    (predictJump / predictBeam, which includes its own inference),
    ALNS warm start
  * peak process RSS, and device memory: on CUDA the peak allocated, on MPS
    the largest driver allocation seen right after a network call (MPS has no
    peak counter, so short-lived tensors inside a call are not captured)

Use --cprofile to also dump a cProfile file for snakeviz / pstats.

Example (from the repo root):
  .venv/bin/python scripts/profiling/profile_run.py \
      -d dataset/MVMoE_data_50 -i instance_0 -t vrptw --device mps --iters 50
"""
import argparse
import cProfile
import json
import os
import random
import resource
import sys
import time
from collections import defaultdict
from os import path

REPO = path.abspath(path.join(path.dirname(__file__), "..", ".."))
sys.path[:0] = [REPO, path.join(REPO, "core"), path.join(REPO, "problems", "vrp"), path.join(REPO, "problems", "vrp", "heuristics"), path.join(REPO, "model")]


def parse_args() :
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-d", "--data_dir", default="dataset/MVMoE_data_50")
    p.add_argument("-i", "--instance", default="instance_0")
    p.add_argument("-t", "--problem_type", default="vrptw", choices=["vrptw", "cvrp"])
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"],
                   help="auto (default) = CUDA if present, else the Mac GPU (MPS), else CPU")
    p.add_argument("--iters", type=int, default=50, help="iteration limit (paper: 1000)")
    p.add_argument("--time_limit", type=float, default=600.0, help="seconds (paper: 2000)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    p.add_argument("--no_bks_stop", action="store_true",
                   help="do not pass the BKS, so the run never stops early at gap <= 0.1%%")
    p.add_argument("--cprofile", default="", help="write a cProfile .prof file here")
    p.add_argument("--out", default="", help="append the JSON record to this .jsonl file")
    p.add_argument("--quiet", action="store_true", help="hide the per-iteration search trace")
    return p.parse_args()


def main() :
    args = parse_args()
    if args.device != "auto" :
        os.environ["COAGENTS_DEVICE"] = args.device

    import numpy as np
    import torch as th
    import HyperHeuristic as HHmod
    from HyperHeuristic import HyperHeuristic
    # Moves are applied through the problem adapter on newer checkouts
    MOVESmod = sys.modules.get("problems.vrp") if hasattr(sys.modules.get("problems.vrp"), "applyHeuristics") else HHmod
    # The jump lives in the problem module on newer checkouts
    JUMPmod = sys.modules.get("problems.vrp") if hasattr(sys.modules.get("problems.vrp"), "E2E_heatmap_function") else HHmod
    JumpCls = getattr(JUMPmod, "VRPHeatmapModule", HyperHeuristic)
    from InstanceReader import InstanceReader
    from inferance import build_load_model, build_load_E2E_model, deploy_model, resolve_device

    random.seed(args.seed); np.random.seed(args.seed); th.manual_seed(args.seed)
    if args.threads > 0 :
        th.set_num_threads(args.threads)

    device = resolve_device(0)
    dev_kind = device.type

    def dev_sync() :
        if dev_kind == "mps" : th.mps.synchronize()
        elif dev_kind == "cuda" : th.cuda.synchronize()

    def dev_mem() :
        if dev_kind == "mps" : return th.mps.driver_allocated_memory()
        if dev_kind == "cuda" : return th.cuda.max_memory_allocated()
        return 0

    # ---- phase timers: wrap the names HyperHeuristic calls -------------
    stats = defaultdict(lambda : [0.0, 0])
    peak_dev = [0]

    def timed(name, fn, sync=False) :
        def wrapper(*a, **k) :
            t0 = time.perf_counter()
            r = fn(*a, **k)
            if sync : dev_sync()
            stats[name][0] += time.perf_counter() - t0
            stats[name][1] += 1
            if sync : peak_dev[0] = max(peak_dev[0], dev_mem())
            return r
        return wrapper

    HHmod.model_inference     = timed("nsa_msa_inference", HHmod.model_inference, sync=True)
    JUMPmod.E2E_model_inference = timed("jump_inference",  JUMPmod.E2E_model_inference, sync=True)

    # The jump step prepares the heat-map inference once and then asks for the
    # heat-maps it needs; both parts count as jump inference, as one call.
    prepare_heatmaps = timed("jump_inference", JUMPmod.E2E_heatmap_function, sync=True)
    def timed_heatmap_function(*a, **k) :
        (n_solutions, heatmaps) = prepare_heatmaps(*a, **k)
        def timed_heatmaps(rows) :
            t0 = time.perf_counter()
            r = heatmaps(rows)
            dev_sync()
            stats["jump_inference"][0] += time.perf_counter() - t0
            peak_dev[0] = max(peak_dev[0], dev_mem())
            return r
        return (n_solutions, timed_heatmaps)
    JUMPmod.E2E_heatmap_function = timed_heatmap_function
    MOVESmod.applyHeuristics  = timed("local_search_heuristics", MOVESmod.applyHeuristics)
    HyperHeuristic.predictMove = timed("predictMove_total", HyperHeuristic.predictMove)
    JumpCls.predictJump = timed("predictJump_total", JumpCls.predictJump)
    JumpCls.predictBeam = timed("predictBeam_total", JumpCls.predictBeam)

    # ---- load models ---------------------------------------------------
    gpu_id = -1 if dev_kind == "cpu" else 0
    t0 = time.perf_counter()
    model    = deploy_model(build_load_model(path_checkpoint=f"/{args.problem_type}/checkpoints/"), device_id=gpu_id)
    modelE2E = deploy_model(build_load_E2E_model(path_checkpoint=f"/{args.problem_type}/checkpointsE2E/"), device_id=gpu_id)
    t_load = time.perf_counter() - t0

    # ---- instance --------------------------------------------------------
    data_dir = path.join(REPO, args.data_dir) if not path.isabs(args.data_dir) else args.data_dir
    bks = None
    try :
        with open(path.join(data_dir, "BestObj.json")) as f :
            bks = json.load(f)[args.instance].get("cost")
    except (FileNotFoundError, KeyError) :
        pass
    inst = InstanceReader(path.join(data_dir, f"{args.instance}.txt"))
    inst.setDistanceType(True); inst.read(); inst.BuildPyVRPData()

    alg = HyperHeuristic(inst, problem_type=args.problem_type, model=model, modelE2E=modelE2E,
                         device_id=gpu_id, verbose=not args.quiet)
    alg.setDelta(0.025)
    alg.setTimeLimit(args.time_limit)
    alg.setIterLimit(args.iters)
    if bks and not args.no_bks_stop :
        alg.setBKS(bks)
    alg.setSeed(args.seed)
    alg.setOutput(not args.quiet)

    prof = cProfile.Profile() if args.cprofile else None
    t0 = time.perf_counter()
    if prof : prof.enable()
    alg.solve(verbose=not args.quiet)
    if prof : prof.disable()
    t_solve = time.perf_counter() - t0
    if prof :
        os.makedirs(path.dirname(path.abspath(args.cprofile)), exist_ok=True)
        prof.dump_stats(args.cprofile)

    cost = alg.best.getTotalCost()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    rss_mb = rss / 2**20 if sys.platform == "darwin" else rss / 2**10

    rec = {
        "instance": args.instance, "data_dir": args.data_dir, "problem": args.problem_type,
        "device": str(device), "torch": th.__version__, "threads": th.get_num_threads(),
        "seed": args.seed, "iter_limit": args.iters, "iters": alg.iter,
        "cost": round(cost, 4), "bks": bks, "gap": (round((cost - bks) / bks, 5) if bks else None),
        "vehicles": len(alg.best.getRoutes()),
        "model_load_s": round(t_load, 3), "solve_s": round(t_solve, 3),
        "s_per_iter": round(t_solve / max(alg.iter, 1), 4),
        "phases": {k: {"s": round(v[0], 3), "calls": v[1], "share": round(v[0] / t_solve, 3)}
                   for k, v in sorted(stats.items())},
        "peak_rss_mb": round(rss_mb, 1),
        "peak_device_mb": round(peak_dev[0] / 2**20, 1),
        "device_mem_kind": {"cuda": "peak", "mps": "max_allocated_after_call"}.get(dev_kind, "none"),
    }
    print("PROFILE " + json.dumps(rec))
    if args.out :
        os.makedirs(path.dirname(path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "a") as f :
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__" :
    main()
