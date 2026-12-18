"""Student gates before any closed-loop batch (round10-review.md, B' change 4), on held-out training-generator
instances (k >= 50000; never used for data).

python gates.py --student S.npz --out DIR [--per-stratum 10] [--workers 40] [--budget-scale 1.0]
python gates.py --one <stratum> <k> <out.json> --student S.npz [--budget s] [--cap iters]

Each run is the solver with moveStudent=S (student at improve sites, network elsewhere), one core per run
(taskset on Linux), CPU budget 30/60 s as T2. At every student site:
  price     CPU of the whole predictMove call (sample, psg3to2, features, student, masks, argmax), timed as the
            solver runs it; the network's calls at basin starts are timed the same way for reference.
  fidelity  from the same state and generator state (restored after), the picks of the student (the solver's own),
            the teacher (released network on the same input), the random lowest-node move (lowestNodeRandomMove)
            and a uniform random legal pair are each applied once; "improve" = child key below the parent's.
            Probe CPU is not charged.
Gate 1: median student-site CPU <= 3 ms (pinned core). Gate 2: recovery (student - random) / (teacher - random)
>= 0.5, random = lowest-node random move (the uniform pair is reported too), pooled over held-out sites.
"""
import argparse, json, os, queue, random, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np


def one(stratum, k, out, student, budget, cap):
    import common
    pt_ = time.process_time
    tmp = tempfile.mkdtemp(prefix="r10g_")
    path = common.make_instance(stratum, k, tmp); problem, n = common.STRATA[stratum]
    HH, ins, model, model_e2e = common.build(path, problem, 1)
    st = {"unch": 0.0}; R = {"student_ms": [], "net_ms": [], "sites": 0, "skipped": 0,
                             "improve": {"student": 0, "teacher": 0, "lnr": 0, "uniform": 0}, "same_as_teacher": 0}
    urng = random.Random(1000003 * common.instance_seed(stratum, k) + 11)
    def gens(alg): return (random.getstate(), np.random.get_state(), alg.rand.getstate())
    def set_gens(alg, g): random.setstate(g[0]); np.random.set_state(g[1]); alg.rand.setstate(g[2])
    def child_improves(alg, node, move, g):
        set_gens(alg, g); b = len(alg.history) - 1
        s = alg.history.get_solution(b, node, alg.adapter.new_solution(alg.rand))
        alg.adapter.apply_move(move, s)
        return alg.searchKey(s) < float(alg.history.get_cost(b)[node])
    _pm = HH.predictMove
    def pm(self, type="PSG2"):
        site = self.studentSite
        t = pt_(); r = _pm(self, type); dt = pt_() - t
        if not site:
            R["net_ms"].append(1000 * dt); return r
        R["student_ms"].append(1000 * dt)
        tu = pt_()
        if r[0] != -1:
            g = gens(self); la = int(r[0])
            self.studentSite = False; rt = _pm(self, type); self.studentSite = True; set_gens(self, g)
            rl = self.lowestNodeRandomMove(); set_gens(self, g)
            cst = self.history.get_cost(len(self.history) - 1)
            lg = np.ones((cst.size, self.adapter.n_moves), dtype=bool); e = self.history[-1].e
            lg[e[:, 0], e[:, 2]] = False; lg[e[cst[e[:, 0]] <= cst[e[:, 1]], 1], :] = False
            pairs = np.argwhere(lg)
            if rt[0] != -1 and rl[0] != -1 and len(pairs):
                up = pairs[urng.randrange(len(pairs))]
                picks = {"student": (int(r[1]) - la, int(r[2])), "teacher": (int(rt[1]) - la, int(rt[2])),
                         "lnr": (int(rl[1]) - la, int(rl[2])), "uniform": (int(up[0]), int(up[1]))}
                R["sites"] += 1; R["same_as_teacher"] += int(picks["student"] == picks["teacher"])
                for nm, (nd, mv) in picks.items():
                    R["improve"][nm] += int(child_improves(self, nd, mv, g))
            else:
                R["skipped"] += 1
            set_gens(self, g)
        st["unch"] += pt_() - tu
        return r
    HH.predictMove = pm
    class Run(HH):
        def stoppingCriteriaMet(self):
            return self.iter >= cap if cap else pt_() - st["unch"] >= budget
    alg = Run(ins, problem_type=problem, model=model, modelE2E=model_e2e, device_id=-1, verbose=False)
    alg.moveStudent = student
    alg.setDelta(0.025); alg.setTimeLimit(float("inf")); alg.setIterLimit(sys.maxsize); alg.setSeed(1); alg.setOutput(False)
    alg.solve(verbose=False)
    R.update({"stratum": stratum, "k": k, "iters": alg.iter, "cost": float(alg.bestValue)})
    json.dump(R, open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
    print(os.path.basename(out), R["sites"], "sites", round(float(np.median(R["student_ms"])) if R["student_ms"] else -1, 3), "ms", flush=True)


def report(outdir):
    rs = [json.load(open(os.path.join(outdir, f))) for f in sorted(os.listdir(outdir)) if f.endswith(".json")]
    names = ["cvrp50", "cvrp100", "vrptw50", "vrptw100"]
    tot = {"student": 0, "teacher": 0, "lnr": 0, "uniform": 0}; sites = 0; allms = []
    print(f"{'stratum':9s} {'runs':>4s} {'sites':>6s} {'stud ms med/p90':>16s} {'net ms med':>10s} {'improve % stud/teach/lnr/unif':>32s} {'same pick %':>11s}")
    for s in range(4):
        g = [r for r in rs if r["stratum"] == s]
        if not g: continue
        ms = np.concatenate([r["student_ms"] for r in g]) if any(r["student_ms"] for r in g) else np.array([np.nan])
        nms = np.concatenate([r["net_ms"] for r in g]); n_ = sum(r["sites"] for r in g); allms.append(ms)
        imp = {k: sum(r["improve"][k] for r in g) for k in tot}
        for k in tot: tot[k] += imp[k]
        sites += n_
        print(f"{names[s]:9s} {len(g):4d} {n_:6d} {np.median(ms):7.3f}/{np.percentile(ms, 90):7.3f} {np.median(nms):10.3f} " +
              "/".join(f"{100 * imp[k] / max(1, n_):5.1f}" for k in tot).rjust(32) + f" {100 * sum(r['same_as_teacher'] for r in g) / max(1, n_):11.1f}")
    ms = np.concatenate(allms); rate = {k: tot[k] / max(1, sites) for k in tot}
    rec = (rate["student"] - rate["lnr"]) / (rate["teacher"] - rate["lnr"]) if rate["teacher"] > rate["lnr"] else float("nan")
    recu = (rate["student"] - rate["uniform"]) / (rate["teacher"] - rate["uniform"]) if rate["teacher"] > rate["uniform"] else float("nan")
    g1 = float(np.median(ms)) <= 3.0; g2 = rec >= 0.5
    print(f"\nGate 1 (price): median student-site CPU {np.median(ms):.3f} ms (p90 {np.percentile(ms, 90):.3f}) <= 3 ms -> {'PASS' if g1 else 'FAIL'}")
    print(f"Gate 2 (fidelity): improve rates student {100 * rate['student']:.1f} %, teacher {100 * rate['teacher']:.1f} %, "
          f"random lowest-node {100 * rate['lnr']:.1f} %, uniform pair {100 * rate['uniform']:.1f} %; recovery {rec:.2f} (uniform: {recu:.2f}) >= 0.5 -> {'PASS' if g2 else 'FAIL'}")
    print("BOTH GATES PASS" if g1 and g2 else "GATES FAIL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", nargs=3); ap.add_argument("--student", required=True); ap.add_argument("--out")
    ap.add_argument("--per-stratum", type=int, default=10); ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--budget", type=float, default=0.0); ap.add_argument("--budget-scale", type=float, default=1.0); ap.add_argument("--cap", type=int, default=0)
    a = ap.parse_args()
    if a.one:
        s, k, out = int(a.one[0]), int(a.one[1]), a.one[2]
        one(s, k, out, os.path.abspath(a.student), a.budget or (30.0 if s in (0, 2) else 60.0) * a.budget_scale, a.cap); return
    os.makedirs(a.out, exist_ok=True)
    jobs = [(s, 50000 + k) for k in range(a.per_stratum) for s in range(4)]
    cores = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    free = None
    if len(cores) > a.workers and shutil.which("taskset"):
        free = queue.Queue(); [free.put(c) for c in cores[:a.workers]]; os.sched_setaffinity(0, set(cores[a.workers:]))
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    def run(j):
        s, k = j; out = os.path.join(a.out, f"gate_{s}_{k}.json")
        if os.path.exists(out): return "skip"
        c = free.get() if free else None
        try:
            r = subprocess.run((["taskset", "-c", str(c)] if c is not None else []) + [sys.executable, __file__, "--one", str(s), str(k), out,
                               "--student", a.student, "--budget-scale", str(a.budget_scale), "--cap", str(a.cap)], capture_output=True, text=True, env=env)
        finally:
            if c is not None: free.put(c)
        return r.stdout.strip() if r.returncode == 0 else f"FAIL {out}\n{r.stderr[-1500:]}"
    with ThreadPoolExecutor(a.workers) as ex:
        for m in ex.map(run, jobs): print(m, flush=True)
    report(a.out)


if __name__ == "__main__":
    main()
