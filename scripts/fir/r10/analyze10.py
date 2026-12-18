"""Round 10 batch 1: analysis of trace10 outputs under the lines registered in docs/autoresearch/ideas/round10-review.md.

python analyze10.py <outdir> [--boot 4000]

Paired relative final cost (pp, negative = better than the reference), seeds averaged per instance, bootstrap by
instance stratified over the 4 strata. Prints, in order: completeness; validity anchors; B' go/stop; top-3;
start; B with its rule-7 interaction; then mechanics per arm (peak RSS against main, iterations, network calls,
measured teacher ms per improve-site call, B firing, descendant-origin new bests, failed beams).
Needs only numpy; runs on Fir from the job's environment.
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
for ref in ("main", "never", "ctl1.5"):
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
nm = cmp("never", "main"); nf = cmp("netfree", "main"); rp = cmp("rp1.5", "main")
v1 = -0.50 <= nm["pooled"][0] <= -0.27
v2 = nf["pooled"][0] < 0 and nf["pooled"][2] < 0
v3 = nf["pooled"][0] <= rp["pooled"][0] <= 0
print(f"  never - main {fmt(nm['pooled'])}: inside -0.50 to -0.27? {v1}")
print(f"  netfree - main {fmt(nf['pooled'])}: negative, interval excludes 0? {v2}")
print(f"  rp1.5 - main {rp['pooled'][0]:+.3f} between netfree ({nf['pooled'][0]:+.3f}) and main (0)? {v3}")
print(f"  netfree - never {fmt(cmp('netfree', 'never')['pooled'])} (report)")
print("  VALID" if v1 and v2 and v3 else "  INVALID: stop and find the difference from the scale check")

print("\n== B' (repriced teacher)")
ok1, c1 = clauses(rp, -0.25); r3 = cmp("rp3", "main")
go = ok1 and r3["pooled"][0] <= -0.18
stop = rp["pooled"][0] > -0.18 or rp["pooled"][2] >= 0
print(f"  rp1.5 - main {fmt(rp['pooled'])} clauses {c1}; rp3 - main {fmt(r3['pooled'])} (<= -0.18? {r3['pooled'][0] <= -0.18})")
print(f"  rp1.5 - ctl1.5 {fmt(cmp('rp1.5', 'ctl1.5')['pooled'])}; rp1.5 - never {fmt(cmp('rp1.5', 'never')['pooled'])}")
print("  -> " + ("GO" if go else "STOP" if stop else "neither GO nor STOP: rp1.5 passes, rp3 fails -> owner decides" if ok1 else "neither GO nor STOP"))
print("\n== stochastic top-3")
t3 = cmp("rp1.5-top3", "rp1.5")
print(f"  rp1.5-top3 - rp1.5 {fmt(t3['pooled'])} -> {'ADOPT' if t3['pooled'][0] <= -0.05 and t3['pooled'][2] < 0 else 'DROP'}")
print("\n== start (one call per basin)")
st_ = cmp("start", "main"); oks, cs = clauses(st_, -0.25)
print(f"  start - main {fmt(st_['pooled'])} clauses {cs} -> {'passes (owner decides, rule 7)' if oks else 'fails'}; start - never {fmt(cmp('start', 'never')['pooled'])}")
print("\n== B (continuation from the basin minimum)")
bm = cmp("main+B", "main"); okb, cb = clauses(bm, -0.10)
pm = per_inst("main+B", "main"); pn = per_inst("never+B", "never"); inter = {s: pm[s] - pn[s] for s in pm if s in pn}
ib = summ(inter); nb = cmp("never+B", "never")
print(f"  main+B - main {fmt(bm['pooled'])} clauses {cb}; never+B - never {fmt(nb['pooled'])}")
print(f"  interaction (main+B - main) - (never+B - never) {fmt(ib['pooled'])}")
if not okb: verdict = "STOP"
elif ib["pooled"][2] < 0: verdict = "GO, network-specific"
else: verdict = "GO as a framework gain (interaction includes 0): only stacked, bar becomes never+B"
if okb and bm["pooled"][0] > -0.15: verdict += "; mean above -0.15: proceeds only stacked"
print(f"  -> {verdict}")

print("\n== mechanics (means over runs)")
rss_main = {k: r["maxrss_mb"] for k, r in D.get("main", {}).items()}
print(f"  {'arm':11s} {'prob':5s} {'RSS/main':>8s} {'iters':>7s} {'calls':>6s} {'imp ms':>6s} {'basins/s':>8s} {'newbest':>7s} {'B fire %':>8s} {'B origin nb':>11s} {'failed beams':>12s} {'top3 chg %':>10s}")
for x in ARMS:
    for p in ("cvrp", "vrptw"):
        L = [(k, r) for k, r in D[x].items() if k[0].startswith(p)]
        if not L: continue
        rr = [r["maxrss_mb"] / rss_main[k] for k, r in L if k in rss_main]
        B = [[b for b in r["basins"] if b.get("end_cpu") is not None] for _, r in L]
        beams = [sum(b["kind"] == "beam" for b in bs) for bs in B]
        fired = [(r["B"] or {}).get("fired", 0) for _, r in L]
        fire = 100 * sum(fired) / max(1, sum(beams)) if any(r["B"] for _, r in L) else np.nan
        onb = np.mean([sum(b["new_best"] for b in bs if b.get("exc", 0) > 0) for bs in B]) if any(r["B"] for _, r in L) else np.nan
        fb = np.mean([sum(1 for b in bs if b["kind"] == "jump" and b["iter"] > 127) for bs in B])
        imp = [1000 * r["acct"].get("rp_cpu", 0) / r["acct"]["rp_calls"] for _, r in L if r["acct"].get("rp_calls")]
        t3 = [r["acct"].get("top3_changed", 0) / r["acct"]["top3"] for _, r in L if r["acct"].get("top3")]
        print(f"  {x:11s} {p:5s} {np.mean(rr) if rr else np.nan:8.3f} {np.mean([r['iters'] for _, r in L]):7.0f} {np.mean([r['acct']['calls'] for _, r in L]):6.0f} "
              f"{np.mean(imp) if imp else np.nan:6.2f} {np.mean([len(bs) / (r['charged'] - r['t_loop']) for bs, (_, r) in zip(B, L)]):8.2f} "
              f"{np.mean([sum(b['new_best'] for b in bs) for bs in B]):7.2f} {fire:8.1f} {onb:11.2f} {fb:12.2f} {100 * np.mean(t3) if t3 else np.nan:10.1f}")
print("  RSS/main: keep rule allows 1.05. B fire %: jumps leaving from a basin minimum per beam jump. B origin nb: new bests per run in")
print("  basins on a continuation (exc > 0). imp ms: measured teacher CPU per improve-site call (uncharged in rp arms).")
