"""Round 10 batch 2: closed-loop student on gdev2 (T2, seeds 23 24), fully charged. Lines registered before the run.

python analyze10b.py <outdir> [--boot 4000]

Registered (round10-review.md plan, coordinator 2026-12-21):
  Validity: never - main inside -0.50 to -0.27; otherwise stop and find the difference.
  Go to holdout: student - main <= -0.15, interval high below 0, both problems below 0, at least 3 of 4 strata below 0,
                 and mean peak RSS of student over main (paired runs) <= 1.05.
  Stop: student - main above -0.15 (or any go clause fails).
  Report: student - ctl1.0 ("price" if the interval includes 0, "price and choice" if it lies below 0),
          student - never, student - start.
"""
import argparse, glob, json, os
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--boot", type=int, default=4000)
a = ap.parse_args(); rng = np.random.default_rng(0)
STRATA = ["cvrp50", "cvrp100", "vrptw50", "vrptw100"]
def stratum(src): return src.split("__")[0]
def load(arm):
    o = {}
    for f in glob.glob(os.path.join(a.out, arm, "*.json")):
        r = json.load(open(f)); o[(os.path.basename(f).rsplit("__s", 1)[0], r["seed"])] = r
    return o
ARMS = sorted(x for x in os.listdir(a.out) if os.path.isdir(os.path.join(a.out, x))); D = {x: load(x) for x in ARMS}
errs = glob.glob(os.path.join(a.out, "*", "*.err"))
print("runs per arm:", {x: len(D[x]) for x in ARMS}, f"| failed runs: {len(errs)}")
print("infeasible finals:", {x: sum(not r["feasible"] for r in D[x].values()) for x in ARMS})

def per_inst(arm, ref, f=lambda r: r["cost"]):
    keys = sorted(set(D[arm]) & set(D[ref])); per = {}
    for k in keys: per.setdefault(k[0], []).append(100 * (f(D[arm][k]) / f(D[ref][k]) - 1))
    return {s: float(np.mean(v)) for s, v in per.items()}
def boot(per, sel=None):
    srcs = sorted(s for s in per if sel is None or sel(s))
    if not srcs: return (np.nan,) * 5
    v = np.array([per[s] for s in srcs]); st = np.array([stratum(s) for s in srcs])
    g = [np.flatnonzero(st == s) for s in sorted(set(st))]
    b = [v[np.concatenate([rng.choice(ix, len(ix)) for ix in g])].mean() for _ in range(a.boot)]
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int((v < -1e-9).sum()), int((v > 1e-9).sum())
def summ(per):
    r = {"pooled": boot(per), "cvrp": boot(per, lambda s: s.startswith("cvrp")), "vrptw": boot(per, lambda s: s.startswith("vrptw"))}
    for st in STRATA: r[st] = boot(per, lambda s, st=st: stratum(s) == st)
    return r
def fmt(v): return f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
RES = {}
def cmp(arm, ref):
    if (arm, ref) not in RES:
        RES[(arm, ref)] = summ(per_inst(arm, ref)) if arm in D and ref in D and D[arm] and D[ref] else None
    return RES[(arm, ref)]
print("\n== all arms against main, never, ctl1.5 (pp; pooled | cvrp | vrptw | strata means)")
for ref in ("main", "never", "ctl1.0", "start"):
    if ref not in D: continue
    print(f"-- reference {ref}")
    for x in ARMS:
        if x == ref: continue
        r = cmp(x, ref)
        if r is None: continue
        print(f"  {x:11s} {fmt(r['pooled'])} W/L {r['pooled'][3]}/{r['pooled'][4]} | cvrp {fmt(r['cvrp'])} | vrptw {fmt(r['vrptw'])} | " +
              " ".join(f"{st} {r[st][0]:+.3f}" for st in STRATA))
def clauses(r, line):
    """mean <= line, interval high below 0, both problems below 0, at least 3 of 4 strata below 0."""
    c = {"mean": r["pooled"][0] <= line, "ci": r["pooled"][2] < 0, "both": r["cvrp"][0] < 0 and r["vrptw"][0] < 0,
         "strata": sum(r[st][0] < 0 for st in STRATA) >= 3}
    return all(c.values()), c


print("\n== validity (read first)")
nm = cmp("never", "main"); v1 = -0.50 <= nm["pooled"][0] <= -0.27
print(f"  never - main {fmt(nm['pooled'])}: inside -0.50 to -0.27? {v1} -> {'VALID' if v1 else 'INVALID: stop and find the difference'}")
print(f"  netfree - main {fmt(cmp('netfree', 'main')['pooled'])}; netfree - never {fmt(cmp('netfree', 'never')['pooled'])} (report)")

print("\n== student (go to holdout)")
sm = cmp("student", "main"); ok, c = clauses(sm, -0.15)
rr = [D["student"][k]["maxrss_mb"] / D["main"][k]["maxrss_mb"] for k in D["student"] if k in D["main"]]
rss = float(np.mean(rr)); c["rss"] = rss <= 1.05; ok = ok and c["rss"]
print(f"  student - main {fmt(sm['pooled'])} W/L {sm['pooled'][3]}/{sm['pooled'][4]} | cvrp {fmt(sm['cvrp'])} | vrptw {fmt(sm['vrptw'])} | " +
      " ".join(f"{st} {sm[st][0]:+.3f}" for st in STRATA))
print(f"  peak RSS student/main {rss:.3f}; clauses {c}")
print("  -> " + ("GO to holdout" if ok and v1 else "STOP" if sm["pooled"][0] > -0.15 or not ok else "?") + ("" if v1 else " (but the batch is INVALID)"))
sc = cmp("student", "ctl1.0")
print(f"  student - ctl1.0 {fmt(sc['pooled'])} | cvrp {fmt(sc['cvrp'])} | vrptw {fmt(sc['vrptw'])} -> " +
      ("price and choice" if sc["pooled"][2] < 0 else "price" if sc["pooled"][1] <= 0 else "student behind its price-matched control"))
for ref in ("never", "start"):
    r = cmp("student", ref); print(f"  student - {ref} {fmt(r['pooled'])} | cvrp {fmt(r['cvrp'])} | vrptw {fmt(r['vrptw'])}")

print("\n== mechanics (means over runs)")
print(f"  {'arm':8s} {'prob':5s} {'RSS/main':>8s} {'iters':>7s} {'calls':>6s} {'inf ms/call':>11s} {'basins/s':>8s} {'newbest':>7s} {'ctl chg':>7s}")
rss_main = {k: r["maxrss_mb"] for k, r in D.get("main", {}).items()}
for x in ARMS:
    for p in ("cvrp", "vrptw"):
        L = [(k, r) for k, r in D[x].items() if k[0].startswith(p)]
        if not L: continue
        rr = [r["maxrss_mb"] / rss_main[k] for k, r in L if k in rss_main]
        B = [[b for b in r["basins"] if b.get("end_cpu") is not None] for _, r in L]
        im = [1000 * r["acct"]["inf_cpu"] / r["acct"]["calls"] for _, r in L if r["acct"]["calls"]]
        print(f"  {x:8s} {p:5s} {np.mean(rr) if rr else np.nan:8.3f} {np.mean([r['iters'] for _, r in L]):7.0f} {np.mean([r['acct']['calls'] for _, r in L]):6.0f} "
              f"{np.mean(im) if im else np.nan:11.2f} {np.mean([len(bs) / (r['charged'] - r['t_loop']) for bs, (_, r) in zip(B, L)]):8.2f} "
              f"{np.mean([sum(b['new_best'] for b in bs) for bs in B]):7.2f} {np.mean([r['acct'].get('ctl_charged', 0) for _, r in L]):7.0f}")
