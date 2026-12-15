"""Card 0010 equivalence check: do two checkouts make the same decisions for a fixed number of iterations?

Usage (any machine, CPU, one torch thread per process):
    python scripts/fir/equiv_0010.py --base <checkout A> --cand <checkout B> \
        [--iters 600] [--seeds 1 2] [--fresh 1 0] <instance.txt>:<cvrp|vrptw> [...]

Example on Fir, 4 gdev1 instances (one per stratum):
    python equiv_0010.py --base $SCRATCH/ar-0009ship --cand $SCRATCH/ar-0010 \
        /path/cvrp50.txt:cvrp /path/cvrp100.txt:cvrp /path/vrptw50.txt:vrptw /path/vrptw100.txt:vrptw

For each instance, seed and value of moveFreshOnly, both checkouts run the unmodified
HyperHeuristic.solve to the iteration cap. Every history update is recorded as (parent or -1 for a
jump, move, stored key), plus the final incumbent. The runs are compared entry by entry. The script
prints one line per run and exits non-zero if any run differs.
"""
import argparse, json, os, subprocess, sys, tempfile

def worker(repo, inst, pt, seed, iters, fresh, out):
    for p in ("core", "problems/vrp", "problems/vrp/heuristics", "model", ""):
        sys.path.append(os.path.join(repo, p))
    import random
    import numpy as np, torch as th
    th.set_num_threads(1)
    random.seed(seed); np.random.seed(seed); th.manual_seed(seed)
    from HyperHeuristic import HyperHeuristic
    import historyHH
    from InstanceReader import InstanceReader
    from inferance import build_load_model, build_load_E2E_model, deploy_model
    log = []
    _upd = historyHH.HistoryHH.update
    def upd(self, vertex, heuristic, sample):
        r = _upd(self, vertex, heuristic, sample)
        log.append([int(vertex), int(heuristic), float(self.get_cost(len(self) - 1)[-1 if vertex >= 0 else 0])])
        return r
    historyHH.HistoryHH.update = upd
    class Capped(HyperHeuristic):
        def stoppingCriteriaMet(self): return self.iter >= iters
    model = deploy_model(build_load_model(path_checkpoint=f"/{pt}/checkpoints/"), device_id=-1)
    model_e2e = deploy_model(build_load_E2E_model(path_checkpoint=f"/{pt}/checkpointsE2E/"), device_id=-1)
    ins = InstanceReader(os.path.abspath(inst)); ins.setDistanceType(True); ins.read(); ins.BuildPyVRPData()
    alg = Capped(ins, problem_type=pt, model=model, modelE2E=model_e2e, device_id=-1, verbose=False)
    if hasattr(alg, "moveFreshOnly"): alg.moveFreshOnly = fresh
    elif fresh: raise SystemExit("checkout has no moveFreshOnly option")
    alg.setDelta(0.025); alg.setTimeLimit(float("inf")); alg.setIterLimit(sys.maxsize); alg.setSeed(seed); alg.setOutput(False)
    alg.solve(verbose=False)
    json.dump({"log": log, "best": float(alg.bestValue), "iters": alg.iter}, open(out, "w"))

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        a = sys.argv[2:]
        worker(a[0], a[1], a[2], int(a[3]), int(a[4]), int(a[5]), a[6]); return
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--cand", required=True)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--fresh", type=int, nargs="+", default=[1, 0])
    ap.add_argument("instances", nargs="+", help="path:cvrp or path:vrptw")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="equiv0010_"); bad = 0
    for spec in a.instances:
        inst, pt = spec.rsplit(":", 1)
        for seed in a.seeds:
            for fresh in a.fresh:
                outs = {}
                procs = []
                for tag, repo in (("base", a.base), ("cand", a.cand)):
                    outs[tag] = os.path.join(tmp, f"{tag}_{os.path.basename(inst)}_{seed}_{fresh}.json")
                    procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", repo, inst, pt, str(seed), str(a.iters), str(fresh), outs[tag]],
                                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
                errs = [p.communicate()[1] for p in procs]
                if any(p.returncode for p in procs):
                    bad += 1; print(f"FAIL {inst} seed {seed} fresh {fresh}: {[e.decode()[-300:] for e in errs]}"); continue
                A = json.load(open(outs["base"])); B = json.load(open(outs["cand"]))
                first = next((i for i, (x, y) in enumerate(zip(A["log"], B["log"])) if x != y), None)
                same = first is None and len(A["log"]) == len(B["log"]) and A["best"] == B["best"]
                bad += not same
                jumps = sum(1 for x in A["log"] if x[0] == -1)
                print(f"{'SAME' if same else 'DIFF'} {os.path.basename(inst)} seed {seed} fresh {fresh}: "
                      f"{len(A['log'])}/{len(B['log'])} updates, {jumps} jumps, best {A['best']:.4f}/{B['best']:.4f}"
                      + ("" if first is None else f", first difference at update {first}"), flush=True)
    print("ALL IDENTICAL" if bad == 0 else f"{bad} run(s) differ or failed")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
