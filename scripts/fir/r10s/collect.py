"""Improve-site snapshots for distilling the move network (round 10, iteration 2), from training-generator
instances only (seeds 29000000 + stratum*100000 + k, k < 50000; the harness owns 30000000 and up).

python collect.py --out DIR --task T --runs R [--keep 0.25] [--budget-scale 1.0]
    task T takes stratum T % 4 and instances k = (T // 4) * R ... + R - 1, one solver run each (seed 1),
    in a subprocess per run; writes DIR/snap_<stratum>_<k>.npz per run (skips existing).
python collect.py --one <stratum> <k> <out.npz> [--keep p] [--budget s] [--cap iters]

Each run is main's search (released network, call schedule of main = the student schedule): basin-start and
warm-start calls by the network, improve sites (later calls in a basin) where the student would answer. At an
improve site, with probability keep (own generator), the snapshot is stored: student features of the active
basin (model/student.py featurize), predictMove's legal mask on the same rows, the teacher's pair scores
(log p_i + log p_ij on legal pairs) and the teacher's pick. Capture CPU is not charged to the run's budget
(30 s CPU for N=50, 60 s for N=100, startup included, as the tracer).
"""
import argparse, json, os, random, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np


def one(stratum, k, out, keep, budget, cap):
    import common
    from student import featurize
    pt_ = time.process_time
    tmp = tempfile.mkdtemp(prefix="r10s_")
    path = common.make_instance(stratum, k, tmp); problem, n = common.STRATA[stratum]
    HH, ins, model, model_e2e = common.build(path, problem, 1)
    import historyHH, problems.vrp as PV
    st = {"start": True, "jumps": 0, "unch": 0.0, "vmap": None, "improve": 0}
    rows = {"X": [], "L": [], "T": [], "pick": [], "n": []}
    rng = random.Random(1000003 * common.instance_seed(stratum, k) + 5)
    _p32 = historyHH.HistoryHH.psg3to2
    def p32(psg3):
        r = _p32(psg3); st["vmap"] = r[0]; return r
    historyHH.HistoryHH.psg3to2 = staticmethod(p32)
    _jump = PV.VRPHeatmapModule.jump
    def jump(self, *a):
        st["start"] = True; st["jumps"] += 1; return _jump(self, *a)
    PV.VRPHeatmapModule.jump = jump
    _abi = HH.activeBasinInference
    def abi(self, sample):
        out_ = _abi(self, sample)
        improve = st["jumps"] > 0 and not st["start"]; st["start"] = False
        if improve:
            st["improve"] += 1
            if rng.random() < keep:
                t = pt_()
                active, pn, pm = common.active_part(sample, out_)
                legal, la, vm = common.legal_rows(self, st["vmap"])
                if legal.shape[0] == pn.shape[0]:
                    s, pick = common.teacher_scores(pn, pm, legal)
                    if s is not None:
                        rows["X"].append(featurize(active)); rows["L"].append(legal); rows["T"].append(s.astype(np.float32))
                        rows["pick"].append(pick); rows["n"].append(pn.shape[0])
                st["unch"] += pt_() - t
        return out_
    HH.activeBasinInference = abi
    class Run(HH):
        def stoppingCriteriaMet(self):
            return self.iter >= cap if cap else pt_() - st["unch"] >= budget
    alg = Run(ins, problem_type=problem, model=model, modelE2E=model_e2e, device_id=-1, verbose=False)
    alg.setDelta(0.025); alg.setTimeLimit(float("inf")); alg.setIterLimit(sys.maxsize); alg.setSeed(1); alg.setOutput(False)
    alg.solve(verbose=False)
    nn_ = np.array(rows["n"], dtype=np.int32)
    T = np.concatenate(rows["T"]) if rows["T"] else np.zeros((0, 19), np.float32)
    np.savez_compressed(out + ".tmp.npz", X=np.concatenate(rows["X"]) if rows["X"] else np.zeros((0, 1), np.float32),
                        L=np.concatenate(rows["L"]) if rows["L"] else np.zeros((0, 19), bool),
                        T=np.where(np.isfinite(T), T, -1e4).astype(np.float16), pick=np.array(rows["pick"], dtype=np.int16).reshape(-1, 2),
                        n=nn_, stratum=stratum, k=k, iters=alg.iter, improve_sites=st["improve"], cost=float(alg.bestValue))
    os.replace(out + ".tmp.npz", out)
    print(f"{os.path.basename(out)} iters {alg.iter} improve sites {st['improve']} kept {len(nn_)} rows {int(nn_.sum())}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", nargs=3); ap.add_argument("--out"); ap.add_argument("--task", type=int); ap.add_argument("--runs", type=int, default=6)
    ap.add_argument("--keep", type=float, default=0.25); ap.add_argument("--budget", type=float, default=0.0)
    ap.add_argument("--budget-scale", type=float, default=1.0); ap.add_argument("--cap", type=int, default=0)
    a = ap.parse_args()
    if a.one:
        s, k, out = int(a.one[0]), int(a.one[1]), a.one[2]
        one(s, k, out, a.keep, a.budget or (30.0 if s in (0, 2) else 60.0) * a.budget_scale, a.cap); return
    os.makedirs(a.out, exist_ok=True)
    s = a.task % 4; k0 = (a.task // 4) * a.runs
    for k in range(k0, k0 + a.runs):
        assert k < 50000
        out = os.path.join(a.out, f"snap_{s}_{k}.npz")
        if os.path.exists(out): continue
        cmd = [sys.executable, __file__, "--one", str(s), str(k), out, "--keep", str(a.keep), "--budget-scale", str(a.budget_scale), "--cap", str(a.cap)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(r.stdout.strip() if r.returncode == 0 else f"FAIL {out}\n{r.stderr[-2000:]}", flush=True)


if __name__ == "__main__":
    main()
