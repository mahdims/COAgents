"""Card 0012 checks: does the beam's heat-map read from the active basin match the full history?

Usage (any machine, CPU, one torch thread per process):
    python scripts/fir/equiv_0012.py shadow    --cand <checkout> [--budget 10 20 | --iters N] [--seeds 1 2] [-j 8] <inst>:<cvrp|vrptw> ...
    python scripts/fir/equiv_0012.py decisions --base <checkout> --cand <checkout> [--iters 600] [--seeds 1 2] [--opt k=v ...] [--cand-opt k=v ...] [-j 8] <inst>:<type> ...
    python scripts/fir/equiv_0012.py timing    --cand <checkout> --iters-file caps.json [--repeats 3] [-j 8] <inst>:<type> ...

shadow     Runs the candidate's unmodified solve() (option on) to a CPU budget (--budget for N=50 and
           N=100, seconds, checks not charged) or an iteration cap. At every beam it computes the
           heat-map row four more ways and compares them with the shipped row (history.sample(1)):
             full    the full-history row (the old path), float32;
             pert    the full-history row with every other basin's u and v replaced by noise: must
                     equal 'full' bit for bit if no layer crosses basins;
             f64     full-history and active-basin rows with the network and inputs in float64:
                     their difference must be at the 1e-12 level;
             landing the beam run from the same generator state with the full row and with the shipped
                     row: changed landings are counted.
           It also checks the applicability test (beamReadsActiveBasin) and that the shipped sample
           equals the last basin sliced out of the full sample.
decisions  Both checkouts to the iteration cap; every history update (parent or -1, move, key) and the
           incumbent compared. Use --opt jumpBasinMean=false for the control (must be identical) and
           --cand-opt jumpActiveBasin=false to compare the candidate with the option off against base.
timing     The candidate with the option off and on, to a per-instance iteration cap (--iters-file:
           {"<instance file name>": cap}), --repeats times each, interleaved. Reports CPU per
           iteration after startup (option off minus on, paired per instance over the repeats, bootstrap
           interval over instances, per stratum), ms per beam, jump share of CPU and non-jump ms per iteration.
Instances are given as paths; the stratum is the parent directory's name, and --budget picks the N=50
budget for directories ending in "_50" (dataset/NeuOpt_50, dataset/MVMoE_data_50), else the N=100 one.
Elsewhere use --iters. --iters-file is keyed by the bare instance file name (e.g. "instance_121.txt").
Prints one line per run and a summary; exits non-zero if a check fails.
"""
import argparse, copy, json, os, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

def _setup(repo, seed):
    for p in ("core", "problems/vrp", "problems/vrp/heuristics", "model", ""):
        sys.path.append(os.path.join(repo, p))
    import random
    import numpy as np, torch as th
    th.set_num_threads(1)
    random.seed(seed); np.random.seed(seed); th.manual_seed(seed)

def _solver(repo, inst, pt, seed, opts, stop):
    from HyperHeuristic import HyperHeuristic
    from InstanceReader import InstanceReader
    from inferance import build_load_model, build_load_E2E_model, deploy_model
    class Run(HyperHeuristic):
        def stoppingCriteriaMet(self): return stop(self)
    model = deploy_model(build_load_model(path_checkpoint=f"/{pt}/checkpoints/"), device_id=-1)
    model_e2e = deploy_model(build_load_E2E_model(path_checkpoint=f"/{pt}/checkpointsE2E/"), device_id=-1)
    ins = InstanceReader(os.path.abspath(inst)); ins.setDistanceType(True); ins.read(); ins.BuildPyVRPData()
    alg = Run(ins, problem_type=pt, model=model, modelE2E=model_e2e, device_id=-1, verbose=False)
    for o in opts:
        k, _, v = o.partition("=")
        v = {"true": True, "false": False}.get(v.lower(), v)
        if not isinstance(v, bool):
            try: v = int(v)
            except ValueError: v = float(v)
        target = alg if hasattr(alg, k) else alg.module
        assert hasattr(target, k), k
        setattr(target, k, v)
    alg.setDelta(0.025); alg.setTimeLimit(float("inf")); alg.setIterLimit(sys.maxsize); alg.setSeed(seed); alg.setOutput(False)
    return alg

def w_shadow(repo, inst, pt, seed, budget, iters, out):
    _setup(repo, seed)
    import numpy as np, torch as th
    import problems.vrp as PV, historyHH
    from datastructures import Sample
    pt_ = time.process_time; unc = [0.0]
    stop = (lambda a: a.iter >= iters) if iters else (lambda a: pt_() - unc[0] >= budget)
    alg = _solver(repo, inst, pt, seed, [], stop)
    m64 = copy.deepcopy(alg.E2E_model).double()
    for layer in getattr(m64, 'transs', []): layer.basin_mean_shortcut = True
    rec = {"beams": 0, "applies": [], "max_diff": 0.0, "rows_differ": 0, "landings_differ": 0, "pert_max": 0.0,
           "f64_max": 0.0, "slice_same": 0, "differ": [], "iters": 0}
    _pb = PV.VRPHeatmapModule.predictBeam
    def row(module, model, data, r):
        (_, hm) = PV.E2E_heatmap_function(data, model=model, device_ids=[module.device_id])
        return hm([int(r)])[0]
    def rowd(model, d, r, dt):
        """Heat-map row of solution r (backbone, then the row head, before the sigmoid) with inputs cast to dt."""
        batch = Sample(n=th.from_numpy(d.n), m=th.from_numpy(d.m), l=th.from_numpy(d.l), s=d.s, u_dim=d.u_dim, v_dim=d.v_dim,
                       u=th.from_numpy(d.u.astype(dt)), v=th.from_numpy(d.v.astype(dt)), e=th.from_numpy(d.e),
                       i_ptr=None, n_arr=None, g_dst=None, m_bst=None, t=None)
        old = th.get_default_dtype(); th.set_default_dtype(th.float64 if dt == np.float64 else th.float32)
        try:
            with th.no_grad():
                (v0, layers) = model.forward_backbone(batch)
                return model.forward_rows(v0, layers, [int(r)]).numpy()
        finally:
            th.set_default_dtype(old)
    def cast64(d):
        return Sample(n=d.n, m=d.m, l=d.l, s=d.s, u_dim=d.u_dim, v_dim=d.v_dim, u=d.u.astype(np.float64), v=d.v.astype(np.float64),
                      e=d.e, i_ptr=None, n_arr=None, g_dst=None, m_bst=None, t=None)
    def pb(self, history, t):
        t0 = pt_()
        applies = self.beamReadsActiveBasin(); rec["applies"].append(applies)
        full = history.sample(); act = history.sample(1)
        b = len(full.n) - 1; n0 = int(full.n[:b].sum()); l = int(np.asarray(full.l).reshape(-1)[0])
        sol_id = int(np.argmin(history.get_cost(len(history) - 1)))
        assert np.array_equal(act.u, full.u[n0:]) and np.array_equal(act.v, full.v[n0 * l:]) and np.array_equal(act.n, full.n[b:])
        r_full = row(self, self.E2E_model, full, n0 + sol_id); r_act = row(self, self.E2E_model, act, sol_id)
        rng = np.random.default_rng(seed * 1000 + rec["beams"])
        pert = Sample(n=full.n, m=full.m, l=full.l, s=full.s, u_dim=full.u_dim, v_dim=full.v_dim,
                      u=np.concatenate([rng.standard_normal(full.u[:n0].shape).astype(full.u.dtype), full.u[n0:]]),
                      v=np.concatenate([rng.standard_normal(full.v[:n0 * l].shape).astype(full.v.dtype), full.v[n0 * l:]]),
                      e=full.e, i_ptr=None, n_arr=None, g_dst=None, m_bst=None, t=None)
        r_pert = row(self, self.E2E_model, pert, n0 + sol_id)
        r64f = rowd(m64, full, n0 + sol_id, np.float64); r64a = rowd(m64, act, sol_id, np.float64)
        # the same comparison in float32: shows the float64 test can see the rounding that float32 has
        r32f = rowd(self.E2E_model, full, n0 + sol_id, np.float32)
        rec["f32_logit_max"] = max(rec.get("f32_logit_max", 0.0), float(np.abs(r32f - rowd(self.E2E_model, act, sol_id, np.float32)).max()))
        # sanity: the float64 row is a real float64 computation (differs from float32 at rounding level, not 0)
        assert r64f.dtype == np.float64
        rec["f64_vs_f32_max"] = max(rec.get("f64_vs_f32_max", 0.0), float(np.abs(r64f - r32f).max()))
        d = float(np.abs(r_full - r_act).max())
        rec["max_diff"] = max(rec["max_diff"], d); rec["pert_max"] = max(rec["pert_max"], float(np.abs(r_pert - r_full).max()))
        rec["f64_max"] = max(rec["f64_max"], float(np.abs(r64f - r64a).max()))
        N = history.NUMBER_NODES; spr = max(1, 1024 // max(l, 1))   # solutions per row slice (model/rowwise.py)
        info = {"basins": len(full.n), "sols": int(full.n.sum()), "active": int(full.n[-1]), "pos": n0 + sol_id,
                "pos_mod": (n0 + sol_id) % spr, "act_mod": sol_id % spr, "spr": spr, "diff": d}
        if (n0 + sol_id) % spr == sol_id % spr: rec["slice_same"] += 1
        # landing from the same generator state, with each row
        g = np.random.get_state()
        (c1, t1) = self.beam.constrained_partial_beam_search_vrp(r_full.reshape(N, N), t); np.random.set_state(g)
        (c2, t2) = self.beam.constrained_partial_beam_search_vrp(r_act.reshape(N, N), t); np.random.set_state(g)
        if d > 0: rec["rows_differ"] += 1
        if c1 != c2 or not np.array_equal(t1, t2): rec["landings_differ"] += 1; info["landing"] = True
        if d > 0: rec["differ"].append(info)
        rec["beams"] += 1
        unc[0] += pt_() - t0
        return _pb(self, history, t)
    PV.VRPHeatmapModule.predictBeam = pb
    alg.solve(verbose=False)
    rec["iters"] = alg.iter; rec["applies"] = [all(rec["applies"]), len(rec["applies"])]
    json.dump(rec, open(out, "w"))

def w_decisions(repo, inst, pt, seed, iters, opts, out):
    _setup(repo, seed)
    import historyHH
    log = []
    _upd = historyHH.HistoryHH.update
    def upd(self, vertex, heuristic, sample):
        r = _upd(self, vertex, heuristic, sample)
        log.append([int(vertex), int(heuristic), float(self.get_cost(len(self) - 1)[-1 if vertex >= 0 else 0])])
        return r
    historyHH.HistoryHH.update = upd
    alg = _solver(repo, inst, pt, seed, opts, lambda a: a.iter >= iters)
    alg.solve(verbose=False)
    json.dump({"log": log, "best": float(alg.bestValue), "iters": alg.iter}, open(out, "w"))

def w_timing(repo, inst, pt, seed, iters, opts, out):
    _setup(repo, seed)
    import HyperHeuristic as HH
    pt_ = time.process_time; st = {"startup": None, "jump": 0.0, "beams": 0, "beam_cpu": 0.0}
    alg = _solver(repo, inst, pt, seed, opts, lambda a: a.iter >= iters)
    _ip = HH.HyperHeuristic.intialPhase
    def ip(self, cur):
        r = _ip(self, cur); st["startup"] = pt_(); return r
    HH.HyperHeuristic.intialPhase = ip
    _j = type(alg.module).jump
    def j(self, *a):
        t = pt_(); r = _j(self, *a); dt = pt_() - t; st["jump"] += dt
        if r[1] == "beam": st["beams"] += 1; st["beam_cpu"] += dt
        return r
    type(alg.module).jump = j
    alg.solve(verbose=False)
    tot = pt_()
    json.dump({"iters": alg.iter, "loop_cpu": tot - st["startup"], "cpu_per_iter_ms": 1000 * (tot - st["startup"]) / alg.iter,
               "ms_per_beam": 1000 * st["beam_cpu"] / max(st["beams"], 1), "jump_share": st["jump"] / (tot - st["startup"]),
               "nonjump_ms_per_iter": 1000 * (tot - st["startup"] - st["jump"]) / alg.iter, "beams": st["beams"]}, open(out, "w"))

def timing_summary(S):
    import glob, collections
    import numpy as np
    S = S.rstrip('/') + '/'
    rng = np.random.default_rng(0)
    d = collections.defaultdict(dict)
    for f in glob.glob(S + 'time_*.json'):
        b = f.split('/')[-1][5:-5]; tag, rest = b.split('_', 1); key, rep = rest.rsplit('_', 1)
        d[(key, rep)][tag] = json.load(open(f))
    per = collections.defaultdict(list)
    for (key, rep), v in d.items():
        if 'on' in v and 'off' in v: per[key].append(v)
    def strat(k): return k.split('_instance')[0]
    def boot(vals):
        v = np.array(vals); b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(4000)]; return (v.mean(), *np.percentile(b, [2.5, 97.5]))
    rows = {}
    for k, L in per.items():
        on = [x['on'] for x in L]; off = [x['off'] for x in L]
        m = lambda xs, c: np.mean([o[c] for o in xs])
        rows[k] = dict(red=100 * (1 - m(on, 'cpu_per_iter_ms') / m(off, 'cpu_per_iter_ms')), on_ms=m(on, 'cpu_per_iter_ms'), off_ms=m(off, 'cpu_per_iter_ms'),
                       beam_on=m(on, 'ms_per_beam'), beam_off=m(off, 'ms_per_beam'), js_on=m(on, 'jump_share'), js_off=m(off, 'jump_share'),
                       nj_on=m(on, 'nonjump_ms_per_iter'), nj_off=m(off, 'nonjump_ms_per_iter'), reps=len(L),
                       cv=np.std([o['cpu_per_iter_ms'] for o in off]) / m(off, 'cpu_per_iter_ms'))
    print('instances', len(rows), 'repeats', sorted(set(r['reps'] for r in rows.values())))
    for name, keys in [('all', list(rows))] + [(s, [k for k in rows if strat(k) == s]) for s in sorted(set(map(strat, rows)))]:
        mm, lo, hi = boot([rows[k]['red'] for k in keys]); f = lambda c: np.mean([rows[k][c] for k in keys])
        print(f"{name:14s} CPU/iter -{mm:.1f}% [{lo:.1f}, {hi:.1f}]  ms/iter {f('off_ms'):.2f} -> {f('on_ms'):.2f}  ms/beam {f('beam_off'):.0f} -> {f('beam_on'):.0f}  "
              f"jump share {100*f('js_off'):.1f} -> {100*f('js_on'):.1f} %  non-jump ms/iter {f('nj_off'):.3f} -> {f('nj_on'):.3f}  repeat cv {100*f('cv'):.1f} %")

def run_jobs(jobs, j):
    def go(job):
        cmd, out = job
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return (out, r.returncode, r.stderr.decode()[-400:])
    with ThreadPoolExecutor(j) as ex:
        return list(ex.map(go, jobs))

def stratum(inst):
    return os.path.basename(os.path.dirname(os.path.abspath(inst)))

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        kind, a = sys.argv[2], sys.argv[3:]
        if kind == "shadow": w_shadow(a[0], a[1], a[2], int(a[3]), float(a[4]), int(a[5]), a[6])
        elif kind == "decisions": w_decisions(a[0], a[1], a[2], int(a[3]), int(a[4]), json.loads(a[5]), a[6])
        else: w_timing(a[0], a[1], a[2], int(a[3]), int(a[4]), json.loads(a[5]), a[6])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["shadow", "decisions", "timing"])
    ap.add_argument("--base"); ap.add_argument("--cand", required=True)
    ap.add_argument("--iters", type=int, default=0); ap.add_argument("--budget", type=float, nargs=2, default=None)
    ap.add_argument("--iters-file"); ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2]); ap.add_argument("--opt", nargs="*", default=[])
    ap.add_argument("--cand-opt", nargs="*", default=[], help="decisions: options set on the candidate only")
    ap.add_argument("-j", type=int, default=4); ap.add_argument("--out")
    ap.add_argument("instances", nargs="+", help="path:cvrp or path:vrptw")
    a = ap.parse_args()
    tmp = a.out or tempfile.mkdtemp(prefix="equiv0012_"); os.makedirs(tmp, exist_ok=True)
    me = os.path.abspath(__file__); bad = 0
    specs = [s.rsplit(":", 1) for s in a.instances]
    if a.mode == "shadow":
        jobs = []
        for inst, pt in specs:
            for seed in a.seeds:
                n100 = not stratum(inst).endswith("_50")
                budget = (a.budget[1] if n100 else a.budget[0]) if a.budget else 0
                out = os.path.join(tmp, f"shadow_{stratum(inst)}_{os.path.basename(inst)}_{seed}.json")
                jobs.append(([sys.executable, me, "--worker", "shadow", a.cand, inst, pt, str(seed), str(budget), str(a.iters), out], out))
        tot = {"beams": 0, "rows_differ": 0, "landings_differ": 0, "max_diff": 0.0, "pert_max": 0.0, "f64_max": 0.0}
        for out, rc, err in run_jobs(jobs, a.j):
            if rc: bad += 1; print("FAIL", out, err); continue
            r = json.load(open(out))
            for k in ("beams", "rows_differ", "landings_differ"): tot[k] += r[k]
            for k in ("max_diff", "pert_max", "f64_max"): tot[k] = max(tot[k], r[k])
            ok = r["applies"][0] and r["pert_max"] == 0.0 and r["f64_max"] <= 1e-12
            bad += not ok
            print(f"{'OK  ' if ok else 'BAD '} {os.path.basename(out)}: {r['iters']} iters, {r['beams']} beams, applies {r['applies']}, "
                  f"row diff max {r['max_diff']:.3g} ({r['rows_differ']} rows, {r['landings_differ']} landings), "
                  f"perturbed max {r['pert_max']:.3g}, float32 logit max {r.get('f32_logit_max', 0):.3g}, float64 logit max {r['f64_max']:.3g} (float64 vs float32 {r.get('f64_vs_f32_max', 0):.2g})", flush=True)
        print("TOTAL", json.dumps(tot))
    elif a.mode == "decisions":
        jobs = []
        for inst, pt in specs:
            for seed in a.seeds:
                for tag, repo in (("base", a.base), ("cand", a.cand)):
                    out = os.path.join(tmp, f"dec_{tag}_{stratum(inst)}_{os.path.basename(inst)}_{seed}.json")
                    opts = list(a.opt) + (list(a.cand_opt) if tag == "cand" else [])
                    jobs.append(([sys.executable, me, "--worker", "decisions", repo, inst, pt, str(seed), str(a.iters), json.dumps(opts), out], out))
        res = {o: (rc, e) for o, rc, e in run_jobs(jobs, a.j)}
        for inst, pt in specs:
            for seed in a.seeds:
                fb = os.path.join(tmp, f"dec_base_{stratum(inst)}_{os.path.basename(inst)}_{seed}.json"); fc = fb.replace("dec_base_", "dec_cand_")
                if res[fb][0] or res[fc][0]: bad += 1; print("FAIL", fb, res[fb][1], res[fc][1]); continue
                A = json.load(open(fb)); B = json.load(open(fc))
                first = next((i for i, (x, y) in enumerate(zip(A["log"], B["log"])) if x != y), None)
                same = first is None and len(A["log"]) == len(B["log"]) and A["best"] == B["best"]
                bad += not same
                print(f"{'SAME' if same else 'DIFF'} {stratum(inst)}/{os.path.basename(inst)} seed {seed}: {len(A['log'])}/{len(B['log'])} updates, "
                      f"{sum(1 for x in A['log'] if x[0] == -1)} jumps" + ("" if first is None else f", first difference at update {first}"), flush=True)
    else:
        caps = json.load(open(a.iters_file)); jobs = []
        for rep in range(a.repeats):
            for inst, pt in specs:
                for tag, opts in (("off", ["jumpActiveBasin=false"]), ("on", [])):
                    out = os.path.join(tmp, f"time_{tag}_{stratum(inst)}_{os.path.basename(inst)}_{rep}.json")
                    jobs.append(([sys.executable, me, "--worker", "timing", a.cand, inst, pt, "1", str(caps[os.path.basename(inst)]), json.dumps(opts), out], out))
        for out, rc, err in run_jobs(jobs, a.j):
            if rc: bad += 1; print("FAIL", out, err)
        print("timing outputs in", tmp); timing_summary(tmp)
    print("ALL CHECKS PASSED" if bad == 0 else f"{bad} run(s) failed a check")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
