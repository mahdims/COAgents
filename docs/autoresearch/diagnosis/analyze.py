import json, glob, os, sys
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
T1 = {"cvrp50": 10, "vrptw50": 10, "cvrp100": 20, "vrptw100": 20}
rows = []
for f in sorted(glob.glob(f"{D}/tr/*_*.json")):
    name = os.path.basename(f)[:-5]
    if name == "test": continue
    strat = name.rsplit("_", 1)[0]
    r = json.load(open(f)); ref = json.load(open(f"{D}/ref/{name}.json"))["cost"]
    ev = np.array(r["events"])  # t, iter, best, K, nbasins, active
    T = T1[strat]
    def gap_at(t):
        m = ev[:, 0] <= t
        return 100 * (ev[m, 2][-1] / ref - 1) if m.any() else float("nan")
    loop = r["t_end"] - r["t_loop_start"]
    ph = r["phase"]
    sh = lambda k: ph.get(k, [0, 0])[0] / loop
    # iterations and jumps by time T
    mT = ev[:, 0] <= T
    itT = int(ev[mT, 1][-1]); jumpsT = int(ev[mT, 4][-1]) - 1
    # global best improvements: did they happen at a jump iteration (basins increased)?
    imp = np.where(np.diff(ev[:, 2]) < -1e-9)[0] + 1
    at_jump = sum(ev[i, 4] > ev[i - 1, 4] for i in imp)
    impT = [i for i in imp if ev[i, 0] <= T]
    rows.append(dict(name=name, startup=r["t_loop_start"], imp=r["t_import"], g0=gap_at(r["t_loop_start"] + 1e-3),
                     gT2=gap_at(T / 2), gT=gap_at(T), g2T=gap_at(2 * T), g4T=gap_at(4 * T), itT=itT, jumpsT=jumpsT,
                     ips=(ev[mT, 1][-1]) / max(T - r["t_loop_start"], 1e-9),
                     K_T=int(ev[mT, 3][-1]), act_T=int(ev[mT, 5][-1]), Kmean=ev[mT, 3].mean(), actmean=ev[mT, 5].mean(),
                     move=sh("move_net"), heur=sh("heuristics"), embed=sh("embed"), jump=sh("jump_total"), warm=ph["warm_start"][0],
                     nimp=len(imp), imp_jump=int(at_jump), last_imp_t=ev[imp[-1], 0] if len(imp) else 0, nimpT=len(impT)))
keys = list(rows[0])
print(" ".join(f"{k:>8s}" for k in keys))
for r in rows:
    print(" ".join(f"{r[k]:>8.3f}" if isinstance(r[k], float) else f"{str(r[k]):>8s}" for k in keys))
print("mean", " ".join(f"{np.mean([r[k] for r in rows]):.3f}" if k != "name" else "" for k in keys))
