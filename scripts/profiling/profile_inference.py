"""Profile where COAgents inference time goes, without editing the solver source.

Wraps the main stages of HyperHeuristic.solve with wall-clock timers at runtime
(monkeypatching), runs a few instances, and prints/saves a per-stage breakdown.
It also replaces the two inference entry points with device-agnostic copies so the
run works on cpu / mps / cuda (the stock `-g -1` CPU path crashes in model_inference).

Usage (from the repo root):
    python scripts/profiling/profile_inference.py -d ./dataset/MVMoE_data/ -t vrptw \
        -n 3 --device cpu --out profile_vrptw100.json
Options:
    --no-bks       do not use the best-known cost for early stopping (run the full budget)
    --iters N      iteration limit (default 1000, as in RunHH)
    --cprofile F   also dump a cProfile stats file for the first instance
"""
import argparse, json, os, sys, time, collections, cProfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.append(os.path.join(ROOT, "core"))
sys.path.append(os.path.join(ROOT, "problems", "vrp"))
sys.path.append(os.path.join(ROOT, "problems", "vrp", "heuristics"))
sys.path.append(os.path.join(ROOT, "model"))

import numpy as np
import torch as th

import HyperHeuristic as HHmod
import historyHH as HISTmod
# Moves and embeddings go through the problem adapter on newer checkouts
MOVESmod = sys.modules.get("problems.vrp") if hasattr(sys.modules.get("problems.vrp"), "applyHeuristics") else HHmod
# The jump lives in the problem module on newer checkouts
JUMPmod = sys.modules.get("problems.vrp") if hasattr(sys.modules.get("problems.vrp"), "E2E_heatmap_function") else HHmod
JumpCls = getattr(JUMPmod, "VRPHeatmapModule", HHmod.HyperHeuristic)
import inferance as INF
from datastructures import Sample
from InstanceReader import InstanceReader

T = collections.defaultdict(float)   # stage -> seconds
C = collections.defaultdict(int)     # stage -> calls
TRACE = []                           # per model call: (kind, n_solutions, n_basins, seconds)
DEVICE = th.device("cpu")


def timed(name, fn):
    def wrapper(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            T[name] += time.perf_counter() - t0
            C[name] += 1
    wrapper.__wrapped__ = fn
    return wrapper


def _sync():
    if DEVICE.type == "cuda":
        th.cuda.synchronize()
    elif DEVICE.type == "mps":
        th.mps.synchronize()


def _to_dev(s):
    return Sample(n=th.from_numpy(s.n).to(DEVICE), m=th.from_numpy(s.m).to(DEVICE), l=th.from_numpy(s.l).to(DEVICE),
                  s=s.s, u_dim=s.u_dim, v_dim=s.v_dim,
                  u=th.from_numpy(s.u.copy()).to(DEVICE), v=th.from_numpy(s.v.copy()).to(DEVICE),
                  e=th.from_numpy(s.e.copy()).to(DEVICE), i_ptr=None, n_arr=None, g_dst=None, m_bst=None, t=None)


def model_inference(batches, model, device_ids=None):
    """Device-agnostic copy of inferance.model_inference (one sample per call, as used by the solver)."""
    out = []
    with th.no_grad():
        model.eval()
        for s in batches:
            t0 = time.perf_counter()
            d = _to_dev(s)
            _sync(); t1 = time.perf_counter()
            p = model.forward(d)
            _sync(); t2 = time.perf_counter()
            out.append(p.cpu().numpy())
            t3 = time.perf_counter()
            T["nn.moves.to_device"] += t1 - t0; T["nn.moves.forward"] += t2 - t1; T["nn.moves.to_cpu"] += t3 - t2
            for k in ("nn.moves.to_device", "nn.moves.forward", "nn.moves.to_cpu"): C[k] += 1
            TRACE.append(("moves", int(s.n.sum()), int(len(s.n)), t2 - t1))
    return out


def E2E_model_inference(test_samples, model, device_ids=None):
    """Device-agnostic copy of inferance.E2E_model_inference."""
    model.eval()
    with th.no_grad():
        t0 = time.perf_counter()
        d = [_to_dev(s) for s in test_samples]
        _sync(); t1 = time.perf_counter()
        o = th.sigmoid(model.forward(*d))
        _sync(); t2 = time.perf_counter()
        o = o.cpu().numpy()
        t3 = time.perf_counter()
    T["nn.jump.to_device"] += t1 - t0; T["nn.jump.forward"] += t2 - t1; T["nn.jump.to_cpu"] += t3 - t2
    for k in ("nn.jump.to_device", "nn.jump.forward", "nn.jump.to_cpu"): C[k] += 1
    TRACE.append(("jump", int(test_samples[0].n.sum()), int(len(test_samples[0].n)), t2 - t1))
    return o


def timed_heatmap_function(orig):
    """Wrap E2E_heatmap_function: time the backbone pass and each row request separately."""
    def wrapper(sample, model, device_ids=None):
        os.environ["COAGENTS_DEVICE"] = DEVICE.type
        t0 = time.perf_counter()
        (n_sol, rows_fn) = orig(sample, model, device_ids=[-1 if DEVICE.type == "cpu" else 0])
        _sync(); t1 = time.perf_counter()
        T["nn.jump.backbone"] += t1 - t0; C["nn.jump.backbone"] += 1
        TRACE.append(("jump", int(sample.n.sum()), int(len(sample.n)), t1 - t0))
        def rows(r):
            t2 = time.perf_counter()
            out = rows_fn(r)
            t3 = time.perf_counter()
            T["nn.jump.rows"] += t3 - t2; C["nn.jump.rows"] += 1
            return out
        return (n_sol, rows)
    return wrapper


def install_timers():
    H = HHmod.HyperHeuristic
    HHmod.model_inference = model_inference
    JUMPmod.E2E_model_inference = E2E_model_inference
    JUMPmod.E2E_heatmap_function = timed_heatmap_function(JUMPmod.E2E_heatmap_function)
    # top-level stages
    H.intialPhase = timed("stage.warmstart_ALNS", H.intialPhase)
    H.predictMove = timed("stage.predictMove(total)", H.predictMove)
    JumpCls.predictJump = timed("stage.predictJump(total)", JumpCls.predictJump)
    JumpCls.predictBeam = timed("stage.predictBeam(total)", JumpCls.predictBeam)
    # pieces
    orig_apply = MOVESmod.applyHeuristics
    def apply(idx, sol):
        t0 = time.perf_counter()
        r = orig_apply(idx, sol)
        dt = time.perf_counter() - t0
        T["heur.total"] += dt; C["heur.total"] += 1
        T[f"heur.{idx:02d}"] += dt; C[f"heur.{idx:02d}"] += 1
        return r
    MOVESmod.applyHeuristics = apply
    MOVESmod.embed_sample = timed("psg.embed_sample", MOVESmod.embed_sample)
    HISTmod.get_rw_landing_probs = timed("psg.rw_landing_probs", HISTmod.get_rw_landing_probs)
    HH = HISTmod.HistoryHH
    HH.update = timed("psg.history.update(total)", HH.update)
    HH.sample = timed("psg.history.sample", HH.sample)
    HH.psg3to2 = staticmethod(timed("psg.psg3to2", HH.psg3to2))
    HH.get_solution = timed("psg.get_solution", HH.get_solution)
    JUMPmod.construct_routes_from_predictions = timed("jump.greedy_decode", JUMPmod.construct_routes_from_predictions)
    B = HHmod.constrainedBeamHH
    B.constrained_partial_beam_search_vrp = timed("jump.beam_search", B.constrained_partial_beam_search_vrp)


def run_instance(name, data_dir, problem_type, model, modelE2E, bks, iters, tlimit, seed):
    inst = InstanceReader(os.path.join(data_dir, f"{name}.txt"))
    inst.setDistanceType(True)
    inst.read()
    inst.BuildPyVRPData()
    alg = HHmod.HyperHeuristic(inst, problem_type=problem_type, model=model, modelE2E=modelE2E, device_id=0, verbose=False)
    alg.setTimeLimit(tlimit); alg.setIterLimit(iters)
    if bks: alg.setBKS(bks)
    alg.seed = seed
    alg.setOutput(False)
    t0 = time.perf_counter()
    alg.solve(verbose=False)
    wall = time.perf_counter() - t0
    cost = alg.best.getTotalCost()
    return dict(name=name, wall=wall, loop_time=alg.time, iters=alg.iter, cost=cost,
                gap=(cost - bks) / bks if bks else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--data_dir", default="./dataset/MVMoE_data/")
    ap.add_argument("-t", "--problem_type", default="vrptw", choices=["vrptw", "cvrp"])
    ap.add_argument("-n", "--n_instances", type=int, default=3)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--time_limit", type=float, default=2000.0)
    ap.add_argument("--no-bks", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="")
    ap.add_argument("--cprofile", default="")
    a = ap.parse_args()

    if a.threads: th.set_num_threads(a.threads)
    DEVICE = th.device(a.device)
    np.random.seed(a.seed)
    model = INF.build_load_model(f"/{a.problem_type}/checkpoints/").to(DEVICE).eval()
    modelE2E = INF.build_load_E2E_model(f"/{a.problem_type}/checkpointsE2E/").to(DEVICE).eval()
    install_timers()
    with open(os.path.join(a.data_dir, "BestObj.json")) as f:
        best = json.load(f)

    runs = []
    for k in range(a.first, a.first + a.n_instances):
        name = f"instance_{k}"
        bks = None if a.no_bks else best[name]["cost"]
        if a.cprofile and k == a.first:
            pr = cProfile.Profile(); pr.enable()
            r = run_instance(name, a.data_dir, a.problem_type, model, modelE2E, bks, a.iters, a.time_limit, a.seed)
            pr.disable(); pr.dump_stats(a.cprofile)
        else:
            r = run_instance(name, a.data_dir, a.problem_type, model, modelE2E, bks, a.iters, a.time_limit, a.seed)
        r["gap_bks"] = (r["cost"] - best[name]["cost"]) / best[name]["cost"]
        runs.append(r)
        print("{name}: wall {wall:.1f}s iters {iters} cost {cost:.3f} gap {gap_bks:.2%}".format(**r), flush=True)

    total = sum(r["wall"] for r in runs)
    print(f"\ntotal wall {total:.1f}s over {len(runs)} instances, device={a.device}, torch threads={th.get_num_threads()}")
    print(f"{'stage':34s} {'sec':>9s} {'%wall':>7s} {'calls':>7s} {'ms/call':>9s}")
    for k in sorted(T, key=lambda k: -T[k]):
        print(f"{k:34s} {T[k]:9.2f} {100 * T[k] / total:6.1f}% {C[k]:7d} {1e3 * T[k] / max(C[k], 1):9.2f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(args=vars(a), runs=runs, total_wall=total, seconds=dict(T), calls=dict(C), trace=TRACE), f)
