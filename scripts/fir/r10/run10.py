"""Run trace11.py over a generated harness set for a set of arms, interleaved, in parallel, one core per run.

python run10.py <checkout> <set dir> <outdir> <arms.json> --seeds 21 22 --workers 62 [--tier T2] [--only a b] [--inst k]

<set dir> is a harness set folder (manifest.json plus instance files); only the manifest's items, problem and
size are read, never its references. Jobs are ordered seed, instance (shuffled), arm (shuffled), so every arm
sees the same machine load. On Linux each run is pinned to its own core (taskset) and this process keeps the
cores left over. Existing outputs are skipped, so a killed job can be resubmitted. Budgets are charged CPU
seconds: T1 10/20, T2 30/60 (N=50/100). Exit status 1 if any run failed (see <out>.err).
"""
import argparse, json, os, queue, random, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))

def instances(setdir):
    m = json.load(open(os.path.join(setdir, "manifest.json")))
    return [(f'{it["stratum"]}__{it["id"]}', os.path.join(setdir, it["file"]), it["problem"], int(it["n"])) for it in m["items"]]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("setdir"); ap.add_argument("outdir"); ap.add_argument("arms")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tier", default="T2", choices=["T1", "T2"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--inst", type=int, default=0, help="use only the first k instances of each stratum")
    ap.add_argument("--dry", action="store_true", help="list the jobs, run nothing")
    a = ap.parse_args()
    arms = json.load(open(a.arms))
    if a.only: arms = {k: v for k, v in arms.items() if k in a.only}
    insts = instances(a.setdir)
    if a.inst:
        keep, seen = [], {}
        for it in insts:
            k = it[0].split("__")[0]; seen[k] = seen.get(k, 0) + 1
            if seen[k] <= a.inst: keep.append(it)
        insts = keep
    rng = random.Random(12345)
    jobs = []
    for seed in a.seeds:
        order = list(insts); rng.shuffle(order)
        for (src, path, pt, n) in order:
            names = list(arms); rng.shuffle(names)
            for name in names:
                out = os.path.join(a.outdir, name, f"{src}__s{seed}.json")
                if os.path.exists(out): continue
                budget = (10.0 if n == 50 else 20.0) if a.tier == "T1" else (30.0 if n == 50 else 60.0)
                jobs.append((out, [sys.executable, os.path.join(HERE, "trace11.py"), a.repo, path, pt, str(seed), str(budget), out, json.dumps(arms[name])]))
    print(len(jobs), "jobs", flush=True)
    if a.dry:
        for out, cmd in jobs[:3]: print(" ".join(cmd))
        return
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cores = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    free = None
    if len(cores) > a.workers and shutil.which("taskset"):
        free = queue.Queue()
        for c in cores[:a.workers]: free.put(c)
        os.sched_setaffinity(0, set(cores[a.workers:]))
        print(f"pinned: {a.workers} run cores, runner on {sorted(cores[a.workers:])}", flush=True)
    def run(job):
        out, cmd = job
        os.makedirs(os.path.dirname(out), exist_ok=True)
        c = free.get() if free is not None else None
        try:
            try:   # wall guard: free arms run several times their charged CPU; a hung run must not hold the job
                r = subprocess.run((["taskset", "-c", str(c)] if c is not None else []) + cmd, capture_output=True, text=True, env=env,
                                   timeout=10 * float(cmd[-3]) + 300)
            except subprocess.TimeoutExpired as ex_:
                r = subprocess.CompletedProcess(cmd, 124, "", f"timeout after {ex_.timeout:.0f} s")
        finally:
            if c is not None: free.put(c)
        if r.returncode != 0 or not os.path.exists(out):
            open(out + ".err", "w").write(r.stderr[-4000:])
            return f"FAIL {out}"
        if os.path.exists(out + ".err"): os.remove(out + ".err")
        return r.stdout.strip()
    nfail = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for i, msg in enumerate(ex.map(run, jobs)):
            nfail += msg.startswith("FAIL")
            print(i + 1, msg, flush=True)
    print(f"done, {nfail} failed", flush=True)
    sys.exit(1 if nfail else 0)

if __name__ == "__main__":
    main()
