"""Round 11 batch 1 (card 0021, jumps and landings): analysis of trace11 outputs on gdev2, T2, seeds 25 26, main c187594b.

python analyze11.py <outdir> [--boot 4000]

Registered before the run:
  Validity: never - main inside -0.20 to +0.05.
  Headroom: pat6 - main or rand-cheap - main: pooled mean at or under -0.15, interval high below 0, and both
            problem means below 0.
  Kill: neither pat6 nor rand-cheap reaches that, and jumpfree, min4-free and tailfree - main are all above -0.15.
  Ceiling-only pass: a free arm (jumpfree, min4-free, tailfree) at or under -0.15 with interval high below 0 while no
            charged arm (pat6, rand-cheap) passes: one priced follow-up on that site only.
  Report: rand-eq - main (interval including 0 = jump choice unused); all arms against never; failed beams and
          fallbacks per arm by problem; iterations, jumps per second, CPU per jump, new bests.
  Owner calls: a rand-cheap pass is a no-network jump (rule 7, Mahdi). A VRPTW-only pass is read against the fallbacks.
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
for ref in ("main", "never"):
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



def passes(arm, line=-0.15):
    r = cmp(arm, "main")
    return r is not None and r["pooled"][0] <= line and r["pooled"][2] < 0 and r["cvrp"][0] < 0 and r["vrptw"][0] < 0
print("\n== validity (read first)")
nm = cmp("never", "main"); v1 = -0.20 <= nm["pooled"][0] <= 0.05
print(f"  never - main {fmt(nm['pooled'])}: inside -0.20 to +0.05? {v1} -> {'VALID' if v1 else 'INVALID: stop and find the difference'}")
print("\n== registered lines (against main)")
for x in ("pat6", "rand-cheap", "jumpfree", "min4-free", "tailfree", "rand-eq"):
    r = cmp(x, "main")
    if r is None: print(f"  {x}: missing"); continue
    print(f"  {x:10s} {fmt(r['pooled'])} | cvrp {fmt(r['cvrp'])} | vrptw {fmt(r['vrptw'])} | " + " ".join(f"{st} {r[st][0]:+.3f}" for st in STRATA) +
          ("  PASSES -0.15 (both problems)" if passes(x) else ""))
charged_pass = [x for x in ("pat6", "rand-cheap") if passes(x)]
free_pass = [x for x in ("jumpfree", "min4-free", "tailfree") if passes(x)]
free_all_above = all(cmp(x, "main") is not None and cmp(x, "main")["pooled"][0] > -0.15 for x in ("jumpfree", "min4-free", "tailfree"))
if charged_pass: verdict = "HEADROOM: " + ", ".join(charged_pass) + (" (rand-cheap is a no-network jump: owner call, rule 7)" if "rand-cheap" in charged_pass else "")
elif free_pass: verdict = "CEILING-ONLY PASS: " + ", ".join(free_pass) + " -> one priced follow-up on that site only"
elif free_all_above: verdict = "KILL: no charged arm reaches -0.15 and every free arm is above -0.15"
else: verdict = "no line met (a free arm is at or under -0.15 without the interval or both-problem clauses)"
print("  -> " + verdict + ("" if v1 else " (batch INVALID)"))
re_ = cmp("rand-eq", "main")
print(f"  rand-eq - main {fmt(re_['pooled'])}: " + ("interval includes 0 -> jump choice from the heat map is unused" if re_["pooled"][1] <= 0 <= re_["pooled"][2] else "interval excludes 0"))
for p in ("cvrp", "vrptw"):
    v = [x for x in charged_pass + free_pass if cmp(x, "main")[p][0] <= -0.15]
    if v: print(f"  {p}: arms at or under -0.15 in this problem: {v}")

print("\n== mechanics (means over runs)")
print(f"  {'arm':10s} {'prob':5s} {'iters':>7s} {'jumps':>6s} {'jumps/s':>7s} {'ms/jump':>7s} {'beams':>6s} {'failed beams':>12s} {'hm jumps':>9s} {'newbest':>7s} {'tail s':>6s} {'sent':>5s} {'cpu/charged':>11s}")
for x in ARMS:
    for p in ("cvrp", "vrptw"):
        L = [r for k, r in D[x].items() if k[0].startswith(p)]
        if not L: continue
        B = [[b for b in r["basins"] if b.get("end_cpu") is not None] for r in L]
        jumps = [r["acct"]["jumps"] for r in L]
        loop = [max(1e-9, r["charged"] - r["t_loop"]) for r in L]
        fb = [sum(1 for b in bs if b["kind"] == "jump" and b["iter"] > 127) for bs in B]   # failed beams fall back to the heat-map jump
        print(f"  {x:10s} {p:5s} {np.mean([r['iters'] for r in L]):7.0f} {np.mean(jumps):6.1f} {np.mean([j / l for j, l in zip(jumps, loop)]):7.2f} "
              f"{1000 * np.mean([r['acct']['jump_cpu'] / max(1, r['acct']['jumps']) for r in L]):7.1f} {np.mean([sum(b['kind'] == 'beam' for b in bs) for bs in B]):6.1f} "
              f"{np.mean(fb):12.2f} {np.mean([sum(b['kind'] == 'jump' for b in bs) for bs in B]):9.2f} {np.mean([sum(b['new_best'] for b in bs) for bs in B]):7.2f} "
              f"{np.mean([(r.get('r11') or {}).get('tail_s', 0) for r in L]):6.1f} {np.mean([(r.get('r11') or {}).get('sentinels', 0) for r in L]):5.0f} "
              f"{np.mean([r['cpu_total'] / r['charged'] for r in L]):11.2f}")
print("  failed beams = jumps after iteration 127 that fell back to the heat-map jump (the beam found nothing); hm jumps = all\n  heat-map jumps (the first ones before iteration 128 included); for min4-free,")
print("  'fell' counts in the run JSON. A VRPTW-only pass is read against these.")
