"""Decision-equivalence check of trace11.py, ITER_CAP iterations, one instance per stratum, two seeds.

python eq10.py <checkout> <outdir> (--set <set dir> | --inst <file>:<cvrp|vrptw> ...) [--cap 300] [--workers 8]

Compares the full list of history updates (parent or -1, move, key) of:
  main against the unwrapped solver of <checkout> (only HistoryHH.update is wrapped, to log);
  netfree, rp1.5, rp3 against main (charging only; same decisions under an iteration cap);
  ctl1.5 against start (charging only);
and reports, without a pass condition, where main+B and rp1.5-top3 first leave main and how often B fired.
Exit status 1 if a required equality fails.
"""
import argparse, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))

def worker(repo, inst, pt, seed, cap, out):
    import random, time
    for p in ("core", "problems/vrp", "problems/vrp/heuristics", "model", ""):
        sys.path.append(os.path.join(repo, p))
    import numpy as np, torch as th
    th.set_num_threads(1)
    random.seed(seed); np.random.seed(seed); th.manual_seed(seed)
    from HyperHeuristic import HyperHeuristic
    import historyHH
    import problems.vrp as PV
    from InstanceReader import InstanceReader
    from inferance import build_load_model, build_load_E2E_model, deploy_model
    model = deploy_model(build_load_model(path_checkpoint=f"/{pt}/checkpoints/"), device_id=-1)
    model_e2e = deploy_model(build_load_E2E_model(path_checkpoint=f"/{pt}/checkpointsE2E/"), device_id=-1)
    ins = InstanceReader(os.path.abspath(inst)); ins.setDistanceType(True); ins.read(); ins.BuildPyVRPData()
    log = []
    _u = historyHH.HistoryHH.update
    def upd(self, vertex, heuristic, sample):
        r = _u(self, vertex, heuristic, sample)
        log.append([int(vertex), int(heuristic), float(self.get_cost(len(self) - 1)[-1 if vertex >= 0 else 0])])
        return r
    historyHH.HistoryHH.update = upd
    class Run(HyperHeuristic):
        def stoppingCriteriaMet(self): return self.iter >= cap
    alg = Run(ins, problem_type=pt, model=model, modelE2E=model_e2e, device_id=-1, verbose=False)
    alg.setDelta(0.025); alg.setTimeLimit(float("inf")); alg.setIterLimit(sys.maxsize); alg.setSeed(seed); alg.setOutput(False)
    alg.solve(verbose=False)
    json.dump({"log": log}, open(out, "w"))

ARMS = json.load(open(os.path.join(HERE, "arms10.json"))); ARMS.update({k: v for k, v in json.load(open(os.path.join(HERE, "arms11.json"))).items() if k in ("jumpfree", "tailfree")})
USE = ["main", "netfree", "rp1.5", "rp3", "ctl1.5", "start", "main+B", "rp1.5-top3", "jumpfree", "tailfree"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("outdir")
    ap.add_argument("--set"); ap.add_argument("--inst", nargs="*", default=[])
    ap.add_argument("--cap", type=int, default=300); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[21, 22])
    a = ap.parse_args()
    insts = [tuple(x.rsplit(":", 1)) for x in a.inst]
    if a.set:
        m = json.load(open(os.path.join(a.set, "manifest.json"))); seen = set()
        for it in m["items"]:
            if it["stratum"] not in seen: seen.add(it["stratum"]); insts.append((os.path.join(a.set, it["file"]), it["problem"]))
    os.makedirs(a.outdir, exist_ok=True)
    env = dict(os.environ, ITER_CAP=str(a.cap), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    jobs = []
    for k, (path, pt) in enumerate(insts):
        for seed in a.seeds:
            for arm in USE:
                jobs.append([sys.executable, os.path.join(HERE, "trace11.py"), a.repo, path, pt, str(seed), "0", f"{a.outdir}/t_{arm}_{k}_{seed}.json", json.dumps(ARMS[arm])])
            jobs.append([sys.executable, __file__, "--worker", a.repo, path, pt, str(seed), str(a.cap), f"{a.outdir}/u_{k}_{seed}.json"])
    def run(cmd):
        r = subprocess.run(cmd, capture_output=True, text=True, env=env); return r.returncode, r.stderr[-600:]
    bad = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for rc, err in ex.map(run, jobs):
            if rc: print("FAIL", err); bad += 1
    if bad: sys.exit(1)
    def dec(arm, k, seed): return [list(x) for x in json.load(open(f"{a.outdir}/t_{arm}_{k}_{seed}.json"))["decisions"]]
    def first_diff(x, y): return next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None if len(x) == len(y) else min(len(x), len(y)))
    for k, (path, pt) in enumerate(insts):
        for seed in a.seeds:
            mn = dec("main", k, seed); u = json.load(open(f"{a.outdir}/u_{k}_{seed}.json"))["log"]
            checks = [("main = unwrapped", mn, u)] + [(f"{x} = main", dec(x, k, seed), mn) for x in ("netfree", "rp1.5", "rp3", "jumpfree", "tailfree")] + \
                     [("ctl1.5 = start", dec("ctl1.5", k, seed), dec("start", k, seed))]
            line = []
            for name, x, y in checks:
                ok = x == y; bad += not ok; line.append(f"{name} {'SAME' if ok else 'DIFF'}")
            rb = json.load(open(f"{a.outdir}/t_main+B_{k}_{seed}.json"))
            line.append(f"main+B leaves main at update {first_diff(dec('main+B', k, seed), mn)} (B fired {rb['B']['fired']}, checked {rb['B']['checked']})")
            rt = json.load(open(f"{a.outdir}/t_rp1.5-top3_{k}_{seed}.json"))["acct"]
            line.append(f"top3 leaves main at update {first_diff(dec('rp1.5-top3', k, seed), mn)} (changed {rt.get('top3_changed', 0)}/{rt.get('top3', 0)})")
            print(f"{os.path.basename(path)} {pt} seed {seed} ({len(mn)} updates): " + "; ".join(line), flush=True)
    print("EQUIVALENCE " + ("PASS" if not bad else f"FAIL ({bad})"))
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        r, i, p, s, c, o = sys.argv[2:8]; worker(r, i, p, int(s), int(c), o)
    else:
        main()
