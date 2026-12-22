"""Admission gate G0 to G5 for 2D bin packing (docs/ideas/shared-modules-plan.md,
section 11.3), on the adapter in problems/binpacking/adapter.py.

The loop has the core's shape, as in scripts/jssp/baselines.py: a basin grows
from its start until STAGNATION steps pass without a new basin minimum of the
search key, or the basin holds BASIN_CAP solutions; then the kick jump restarts
from the best solution. Each step picks a node of the basin (uniformly) and a
move, applies it, and adds the result to the basin. Arms:

    random            uniform move
    roulette          adaptive roulette: weights follow the mean key gain per call, with a floor
    sweep             moves in a fixed cyclic order (repeated first-improvement sweeps)
    mix               static move frequencies (--mix), tuned once on separate instances
    only:k, random-no:k   one move alone; uniform over the others
    multistart        constructive multi-start at the same CPU (no loop)

Free oracles (G3) charge only the CPU of the trial they keep, and each has a
resampling control that keeps the best of as many trials of one random choice
(one random node and move, retried with fresh random streams):

    move-oracle       all moves from one random node        control  move-repeat   (8 trials)
    node-oracle       one random move on up to 8 nodes      control  node-repeat   (8)
    joint-oracle      all moves on up to 4 nodes            control  joint-repeat  (32)
    descent-oracle    all moves from one node, scored after a descent sweep; the move's own
                      result is kept                        control  descent-repeat (8)
    leave-oracle      a random step or a jump now (kick plus descent sweep), whichever
                      has the lower key                     control  leave-repeat  (2 trials of the step)
    land-oracle       jump side: best of 4 kicks after a descent sweep
                      against land-first (one kick plus the sweep, charged) and land-lowkey
                      (the kick with the lowest key before the sweep, all kicks charged)
    source-oracle     jump side: kick from each of up to 8 stored basin bests (best solution of each
                      finished basin), after the sweep,
                      best kept                             control  land-oracle with 8 kicks (land8-oracle)

Priced oracles (G5): `<oracle>@<ms>` charges every decision <ms> of CPU and picks
uniformly from the top third of the options by oracle rank instead of the best.
    land-net@<ms>     the landing choice as a network would make it (amendment
                      2026-12-22): 4 kicks, all kicks charged, <ms> per jump, pick
                      uniformly from the best 2 of 4 by the swept key; only the
                      sweeps of the 3 landings not kept are free.

--stagnation sets the steps without a new basin minimum before a jump (default 12).

The metric is the number of bins at each budget of --budgets (read from one run
of the longest budget). Budgets are CPU seconds of the process.

    python scripts/binpacking/gate.py run --cells 5x500 7x500 --count 20 --arms random roulette --seeds 0 1 --budgets 5 20 --out g.jsonl
    python scripts/binpacking/gate.py report g.jsonl --base random
"""
import argparse
import collections
import json
import math
import os
import random
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)

import numpy as np

from problems.binpacking.instance import generate, seed_of
from problems.binpacking.bounds import lower_bound
from problems.binpacking.constructive import multistart
from problems.binpacking.adapter import BinPackingAdapter, MOVE_NAMES

STAGNATION = 12
BASIN_CAP = 96
N_MOVES = len(MOVE_NAMES)
SITES = ("move", "node", "joint", "descent", "leave")


class Controller :
    def __init__(self, kind : str, rng : random.Random, mix = None) -> None :
        self.kind = kind ; self.rng = rng ; self.mix = mix
        self.count = np.zeros(N_MOVES) ; self.reward = np.zeros(N_MOVES) ; self.next = 0

    def pick(self) -> int :
        k = self.kind
        if k.startswith("only:") : return int(k[5:])
        if k.startswith("random-no:") :
            left = [m for m in range(N_MOVES) if m != int(k[10:])]
            return left[self.rng.randrange(len(left))]
        if k == "sweep" :
            m = self.next ; self.next = (self.next + 1) % N_MOVES
            return m
        if k == "mix" : return self.rng.choices(range(N_MOVES), weights=self.mix)[0]
        if k == "roulette" :
            untried = np.flatnonzero(self.count == 0)
            if len(untried) : return int(untried[0])
            mean = self.reward / self.count
            w = np.maximum(mean, 0.) + 0.05 * max(mean.max(), 1e-9)
            return self.rng.choices(range(N_MOVES), weights=w.tolist())[0]
        return self.rng.randrange(N_MOVES)

    def update(self, move : int, gain : float) -> None :
        self.count[move] += 1 ; self.reward[move] += max(gain, 0.)


def trial(ad, node, move : int, seed : int) :
    sol = node.copy()
    t = time.process_time() ; ad.apply_move(move, sol, random.Random(seed))
    return (sol, time.process_time() - t)


def sweep(ad, sol, seed : int) :
    """One descent sweep: every move once, in order, from sol (a copy is changed)."""
    cur = sol.copy() ; rng = random.Random(seed)
    for m in range(N_MOVES) : ad.apply_move(m, cur, rng)
    return cur


def site_options(site : str, ad, basin, rng : random.Random, repeat : bool) :
    """(node, move) pairs of one decision of a site; the repeat control retries
    one random pair as many times."""
    if site in ("move", "descent") :
        node = basin[rng.randrange(len(basin))]
        pairs = [(node, m) for m in range(N_MOVES)]
    elif site == "node" :
        m = rng.randrange(N_MOVES)
        pairs = [(node, m) for node in rng.sample(basin, min(8, len(basin)))]
    elif site == "joint" :
        pairs = [(node, m) for node in rng.sample(basin, min(4, len(basin))) for m in range(N_MOVES)]
    elif site == "leave" :
        pairs = [(basin[rng.randrange(len(basin))], rng.randrange(N_MOVES)), ("jump", None)]
    else : raise ValueError(site)
    if repeat :
        one = (basin[rng.randrange(len(basin))], rng.randrange(N_MOVES))
        pairs = [one] * len(pairs)
    return pairs


def run_one(task) -> dict :
    (cls, n, index, arm, seed, budgets, key_kind, mix, opts) = task
    inst = generate("dev", cls, n, index)
    lb = lower_bound(inst)[0]
    rng = random.Random(seed * 1_000_003 + seed_of("dev", cls, n, index))
    T = max(budgets)
    base = {"cls" : cls, "n" : n, "index" : index, "arm" : arm, "seed" : seed, "lb" : lb, "key" : key_kind, "budgets" : list(budgets), "opts" : opts}
    if arm == "multistart" :
        r = multistart(inst, 10 ** 9, seed=rng.getrandbits(32), lower=lb, check=False, seconds=T)
        trace = [(round(cpu, 4), b) for (_, cpu, b) in r["curve"]]
        trace = [t for (k, t) in enumerate(trace) if k == 0 or t[1] < trace[k - 1][1]]
        return dict(base, bins={str(b) : at(trace, b) for b in budgets}, trace=trace, steps=r["starts_run"], jumps=0)
    ad = BinPackingAdapter(inst, key_kind, kick=opts["kick"], eval_cap=opts["cap"], bounded=opts.get("bounded", ()))
    priced = None
    if "@" in arm :
        (site_arm, ms) = arm.split("@") ; priced = float(ms) / 1000.
    else : site_arm = arm
    assert site_arm != "land-net" or priced is not None, "land-net needs a price, e.g. land-net@6"
    oracle = site_arm.endswith("-oracle") or site_arm.endswith("-repeat")
    site = site_arm.rsplit("-", 1)[0] if oracle else None
    if site in ("land", "land8", "source") or site_arm in ("land-first", "land-lowkey") : oracle = False   # jump-side arms
    ctrl = Controller(arm if not oracle else "random", rng, mix)

    t0 = time.process_time() ; uncharged = 0. ; penalty = 0.
    charged = lambda : time.process_time() - t0 - uncharged + penalty
    if opts["seed_share"] > 0 :
        # Start from a charged constructive multi-start over the first share of the budget
        ms = multistart(inst, 10 ** 9, seed=rng.getrandbits(32), lower=lb, check=False, seconds=opts["seed_share"] * T)
        start = ad.from_assignment(ms["best"].bin_of, ms["best"].rank)
    else :
        start = ad.initial_solution()
    basin = [start] ; best = start.copy() ; best_key = basin_min = ad.search_key(start)
    # Best solution of each finished basin (the candidates of the source oracle)
    minima = [] ; basin_best = start
    since = 0 ; steps = 0 ; jumps = 0
    calls = np.zeros(N_MOVES, np.int64) ; cpu = np.zeros(N_MOVES) ; hits = np.zeros(N_MOVES, np.int64)
    if opts["seed_share"] > 0 :
        # The multi-start's own improvements, so a budget inside its share is credited correctly
        trace = [(round(c, 4), b) for (_, c, b) in ms["curve"] if b is not None]
        trace = [t for (k, t) in enumerate(trace) if k == 0 or t[1] < trace[k - 1][1]]
        if best.n_bins < trace[-1][1] : trace.append((round(charged(), 4), best.n_bins))
    else :
        trace = [(round(charged(), 4), best.n_bins)]

    def note_best(sol, k) :
        nonlocal best, best_key
        if k < best_key :
            if sol.n_bins < best.n_bins : trace.append((round(charged(), 4), sol.n_bins))
            best = sol.copy() ; best_key = k

    def do_jump() :
        nonlocal uncharged, penalty
        if site_arm in ("land-oracle", "land8-oracle", "land-first", "land-lowkey", "source-oracle", "land-net") or (priced and site in ("land", "source")) :
            if site_arm == "source-oracle" :
                srcs = sorted(minima, key=ad.search_key)[:8] or [best]
            else :
                srcs = [best] * (8 if site_arm.startswith("land8") else (1 if site_arm == "land-first" else 4))
            outs = []
            for s in srcs :
                t = time.process_time()
                land = ad.kick(s, random.Random(rng.getrandbits(32)))
                tk = time.process_time() - t
                outs.append((land, tk))
            if site_arm == "land-lowkey" :
                (land, _) = min(outs, key=lambda o : ad.search_key(o[0]))
                return sweep(ad, land, rng.getrandbits(32))
            res = []
            for (land, tk) in outs :
                t = time.process_time() ; d = sweep(ad, land, rng.getrandbits(32)) ; td = time.process_time() - t
                res.append((ad.search_key(d), rng.random(), d, tk + td, td))
            res.sort(key=lambda r : r[:2])
            pick = res[0]
            if priced : pick = res[rng.randrange(max(1, math.ceil(len(res) / 3)))] ; penalty += priced
            if site_arm == "land-net" :
                uncharged += sum(r[4] for r in res) - pick[4]    # kicks charged, other sweeps free
            else :
                uncharged += sum(r[3] for r in res) - pick[3]
            return pick[2]
        return ad.kick(best, random.Random(rng.getrandbits(32)))

    stagnation = opts.get("stagnation", STAGNATION)
    while charged() < T :
        if since >= stagnation or len(basin) >= BASIN_CAP :
            minima.append(basin_best.copy())
            sol = do_jump() ; jumps += 1
            basin = [sol] ; since = 0 ; basin_min = ad.search_key(sol) ; basin_best = sol
            if len(minima) > 64 : minima = sorted(minima, key=ad.search_key)[:32]
            note_best(sol, basin_min)
        if oracle :
            pairs = site_options(site, ad, basin, rng, site_arm.endswith("-repeat"))
            res = []
            for (node, m) in pairs :
                if node == "jump" :
                    t = time.process_time()
                    land = sweep(ad, ad.kick(best, random.Random(rng.getrandbits(32))), rng.getrandbits(32))
                    res.append((ad.search_key(land), rng.random(), -1, land, time.process_time() - t, None, 0.))
                    continue
                (sol, dt) = trial(ad, node, m, rng.getrandbits(32))
                score = ad.search_key(sol) ; extra = 0.
                if site == "descent" :
                    t = time.process_time() ; score = ad.search_key(sweep(ad, sol, rng.getrandbits(32))) ; extra = time.process_time() - t
                # The lookahead sweep is free (uncharged) for the kept trial too
                res.append((score, rng.random(), m, sol, dt, node, extra))
            res.sort(key=lambda r : r[:2])
            pick = res[0]
            if priced :
                pick = res[rng.randrange(max(1, math.ceil(len(res) / 3)))] ; penalty += priced
            uncharged += sum(r[4] + r[6] for r in res) - pick[4]
            (_, _, move, sol, dt, node, _) = pick
            if move == -1 :                       # leave: jump now
                minima.append(basin_best.copy())
                jumps += 1 ; basin = [sol] ; since = 0 ; basin_min = ad.search_key(sol) ; basin_best = sol
                note_best(sol, basin_min) ; steps += 1
                continue
        else :
            node = basin[rng.randrange(len(basin))]
            move = ctrl.pick()
            (sol, dt) = trial(ad, node, move, rng.getrandbits(32))
        k = ad.search_key(sol)
        calls[move] += 1 ; cpu[move] += dt ; steps += 1
        ctrl.update(move, ad.search_key(node) - k)
        basin.append(sol)
        if k < basin_min - 1e-12 :
            basin_min = k ; since = 0 ; hits[move] += 1 ; basin_best = sol
            note_best(sol, k)
        else : since += 1
    assert ad.is_feasible(best) , "infeasible best solution"
    assert best.n_bins >= lb
    return dict(base, bins={str(b) : at(trace, b) for b in budgets}, trace=trace, steps=steps, jumps=jumps,
                calls=calls.tolist(), cpu=cpu.round(4).tolist(), hits=hits.tolist(), start=start.n_bins,
                cpu_total=round(time.process_time() - t0, 3), uncharged=round(uncharged, 3), penalty=round(penalty, 3),
                decodes=ad.packer.decodes, lookups=ad.packer.lookups)


def at(trace, budget : float) -> int :
    """Best bin count at a charged CPU budget. A budget before the first entry has
    no solution yet and is an error."""
    if budget < trace[0][0] : raise ValueError(f"budget {budget} s is before the first solution at {trace[0][0]} s")
    v = trace[0][1]
    for (t, b) in trace :
        if t <= budget : v = b
    return v


def common_budgets(recs) -> list :
    """The budgets every record has (a file can mix runs of different lengths)."""
    common = set.intersection(*(set(r["bins"]) for r in recs))
    return sorted(common, key=float)


def parse_cells(cells) :
    return [tuple(int(x) for x in c.split("x")) for c in cells]


def cmd_run(a) :
    from concurrent.futures import ProcessPoolExecutor
    mix = [float(x) for x in a.mix.split(",")] if a.mix else None
    done = set()
    if os.path.exists(a.out) :
        for l in open(a.out) :
            r = json.loads(l) ; done.add((r["cls"], r["n"], r["index"], r["arm"], r["seed"], r["key"], json.dumps(r.get("opts"), sort_keys=True),
                      tuple(float(b) for b in r["bins"]), json.dumps(r.get("mix") if r["arm"] == "mix" else None)))
    opts = {"kick" : a.kick, "cap" : a.eval_cap, "seed_share" : a.seed_share}
    if a.bounded : opts["bounded"] = [int(x) for x in a.bounded.split(",")]
    if a.stagnation != STAGNATION : opts["stagnation"] = a.stagnation
    ok = json.dumps(opts, sort_keys=True)
    bk = tuple(float(b) for b in a.budgets)
    mk = lambda arm : json.dumps(mix if arm == "mix" else None)
    # The done-key includes the budgets and the mix weights, so a run with other ones is not skipped
    tasks = [(c, n, i, arm, s, tuple(a.budgets), a.key, mix, opts) for (c, n) in parse_cells(a.cells) for i in range(a.first, a.first + a.count)
             for s in a.seeds for arm in a.arms if (c, n, i, arm, s, a.key, ok, bk, mk(arm)) not in done]
    print(f"{len(tasks)} runs of {max(a.budgets)} s on {a.workers} workers", flush=True)
    with open(a.out, "a") as f, ProcessPoolExecutor(a.workers) as ex :
        for (k, r) in enumerate(ex.map(run_one, tasks, chunksize=1)) :
            if mix and r["arm"] == "mix" : r["mix"] = mix
            f.write(json.dumps(r) + "\n") ; f.flush()
            if (k + 1) % 20 == 0 : print(f"{k + 1}/{len(tasks)}", flush=True)


def paired(recs, arm : str, base : str, budget : str) :
    """Per instance (mean over seeds) difference in bins and in excess over the bound (pp), arm minus base."""
    by = collections.defaultdict(dict)
    for r in recs : by[(r["cls"], r["n"], r["index"])].setdefault(r["arm"], []).append(r)
    d_bins = [] ; d_pp = []
    for (inst, arms) in by.items() :
        if arm not in arms or base not in arms : continue
        a = np.mean([r["bins"][budget] for r in arms[arm]]) ; b = np.mean([r["bins"][budget] for r in arms[base]])
        lb = arms[arm][0]["lb"]
        d_bins.append(a - b) ; d_pp.append(100. * (a - b) / lb)
    return (np.array(d_bins), np.array(d_pp))


def sign_test(d) -> float :
    """Two-sided sign test p-value on the nonzero differences."""
    pos = int((d > 0).sum()) ; neg = int((d < 0).sum()) ; m = pos + neg
    if m == 0 : return 1.
    k = min(pos, neg)
    p = sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m
    return min(1., 2 * p)


def interval(d) :
    if len(d) < 2 : return (float(d.mean()) if len(d) else 0., 0.)
    return (float(d.mean()), 1.96 * float(d.std(ddof=1)) / math.sqrt(len(d)))


def cmd_report(a) :
    recs = [json.loads(l) for f in a.files for l in open(f)]
    if a.cells : recs = [r for r in recs if (r["cls"], r["n"]) in set(parse_cells(a.cells))]
    budgets = common_budgets(recs)
    arms = sorted({r["arm"] for r in recs})
    insts = {(r["cls"], r["n"], r["index"]) for r in recs}
    print(f"{len(insts)} instances, cells {sorted({(r['cls'], r['n']) for r in recs})}, seeds {sorted({r['seed'] for r in recs})}, key {sorted({r['key'] for r in recs})}\n")
    head = ["arm"] + [f"excess % @{b}" for b in budgets] + [f"minus {a.base} @{b}: pp ± 95 %, bins, better/same/worse, sign p" for b in budgets] + ["steps", "jumps", "CPU share per move"]
    print("| " + " | ".join(head) + " |") ; print("|" + "---|" * len(head))
    for arm in arms :
        rs = [r for r in recs if r["arm"] == arm]
        row = [arm]
        for b in budgets : row.append(f"{np.mean([100. * (r['bins'][b] - r['lb']) / r['lb'] for r in rs]):.3f}")
        for b in budgets :
            if arm == a.base : row.append("-") ; continue
            (dbin, dpp) = paired(recs, arm, a.base, b)
            if not len(dpp) : row.append("-") ; continue
            (m, h) = interval(dpp)
            row.append(f"{m:+.3f} ± {h:.3f}, {dbin.mean():+.2f}, {(dbin < 0).sum()}/{(dbin == 0).sum()}/{(dbin > 0).sum()}, {sign_test(dbin):.3f}")
        row.append(f"{np.mean([r['steps'] for r in rs]):.0f}") ; row.append(f"{np.mean([r['jumps'] for r in rs]):.0f}")
        if "cpu" in rs[0] :
            c = np.sum([r["cpu"] for r in rs], axis=0) ; row.append(" ".join(f"{100 * x / max(c.sum(), 1e-9):.0f}" for x in c))
        else : row.append("-")
        print("| " + " | ".join(row) + " |")
    print("\nMove order: " + ", ".join(MOVE_NAMES))


SITE_PAIRS = (("move", "move-oracle", "move-repeat"), ("node", "node-oracle", "node-repeat"), ("joint", "joint-oracle", "joint-repeat"),
              ("leave", "leave-oracle", "leave-repeat"), ("descent", "descent-oracle", "descent-repeat"),
              ("landing", "land-oracle", "land-first"), ("landing, lowest key", "land-lowkey", "land-first"),
              ("source", "source-oracle", "land8-oracle"))


def cmd_sites(a) :
    """G3: one pooled comparison per site, control minus oracle (positive = the oracle is better), in pp."""
    recs = [json.loads(l) for f in a.files for l in open(f)]
    budgets = common_budgets(recs)
    print("| site | oracle | control | n | " + " | ".join(f"headroom @{b}: pp ± 95 %, oracle better/same/worse, sign p" for b in budgets) + f" | passes (lower end >= {a.threshold}) |")
    print("|---|---|---|---|" + "---|" * len(budgets) + "---|")
    for (site, orc, ctl) in SITE_PAIRS :
        row = None ; ok = True
        cells = []
        for b in budgets :
            (dbin, dpp) = paired(recs, ctl, orc, b)
            if not len(dpp) : break
            (m, h) = interval(dpp)
            cells.append(f"{m:+.3f} ± {h:.3f}, {(dbin > 0).sum()}/{(dbin == 0).sum()}/{(dbin < 0).sum()}, {sign_test(dbin):.3f}")
            ok = ok and (m - h >= a.threshold) and sign_test(dbin) < 0.05 and m > 0
            n = len(dpp)
        if len(cells) == len(budgets) :
            print(f"| {site} | {orc} | {ctl} | {n} | " + " | ".join(cells) + f" | {'yes' if ok else 'no'} |")


def cmd_curve(a) :
    """Anytime curve of one arm: mean excess over the bound (pp) at CPU times."""
    recs = [json.loads(l) for f in a.files for l in open(f) if json.loads(l)["arm"] == a.arm]
    for t in a.times :
        print(f"{t:8.2f} s  {np.mean([100. * (at(r['trace'], t) - r['lb']) / r['lb'] for r in recs]):.3f} %  bins {np.mean([at(r['trace'], t) for r in recs]):.3f}")


def cmd_aa(a) :
    """A/A resolution: the same arm under two seeds, per instance difference in excess (pp)."""
    recs = [json.loads(l) for f in a.files for l in open(f)]
    recs = [r for r in recs if r["arm"] == a.arm]
    (s0, s1) = a.seeds
    by = collections.defaultdict(dict)
    for r in recs : by[(r["cls"], r["n"], r["index"])][r["seed"]] = r
    for b in [str(x) for x in recs[0]["budgets"]] :
        d = np.array([100. * (v[s0]["bins"][b] - v[s1]["bins"][b]) / v[s0]["lb"] for v in by.values() if s0 in v and s1 in v])
        (m, h) = interval(d)
        print(f"budget {b:>5s} s: {len(d)} instances, mean {m:+.3f} pp, 95 % half-width {h:.3f} pp, differ on {(d != 0).sum()}; "
              f"threshold max(0.3, 2 x {h:.3f}) = {max(0.3, 2 * h):.3f} pp")


def cmd_tune_mix(a) :
    """Static mix from random-arm runs: weights follow new basin minima per CPU second of each move."""
    recs = [json.loads(l) for f in a.files for l in open(f) if json.loads(l)["arm"] == "random"]
    hits = np.sum([r["hits"] for r in recs], axis=0) ; cpu = np.sum([r["cpu"] for r in recs], axis=0)
    rate = hits / np.maximum(cpu, 1e-9) ; w = rate / rate.sum()
    w = np.maximum(w, 0.02) ; w = w / w.sum()
    print(",".join(f"{x:.4f}" for x in w))


def main() :
    p = argparse.ArgumentParser() ; sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cells", nargs="+", required=True, help="class x size, e.g. 5x500")
    r.add_argument("--first", type=int, default=50) ; r.add_argument("--count", type=int, default=20)
    r.add_argument("--arms", nargs="+", required=True) ; r.add_argument("--seeds", nargs="+", type=int, default=[0])
    r.add_argument("--budgets", nargs="+", type=float, required=True)
    r.add_argument("--key", default="sqfill", choices=("sqfill", "minfill"))
    r.add_argument("--mix", default="") ; r.add_argument("--out", required=True)
    r.add_argument("--kick", default="local", choices=("local", "share"))
    r.add_argument("--stagnation", type=int, default=STAGNATION, help="steps without a new basin minimum before a jump")
    r.add_argument("--bounded", default="", help="moves applied once per call instead of to a local optimum, e.g. 6,7")
    r.add_argument("--eval-cap", type=int, default=400, help="bin packings tried per move call at most")
    r.add_argument("--seed-share", type=float, default=0., help="share of the budget spent on the constructive start (0: five sorted orders)")
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    s = sub.add_parser("report") ; s.add_argument("files", nargs="+") ; s.add_argument("--base", default="random") ; s.add_argument("--cells", nargs="*")
    c = sub.add_parser("curve") ; c.add_argument("files", nargs="+") ; c.add_argument("--arm", default="random") ; c.add_argument("--times", nargs="+", type=float, required=True)
    w = sub.add_parser("sites") ; w.add_argument("files", nargs="+") ; w.add_argument("--threshold", type=float, default=0.3)
    q = sub.add_parser("aa") ; q.add_argument("files", nargs="+") ; q.add_argument("--arm", default="random") ; q.add_argument("--seeds", nargs=2, type=int, default=[0, 1])
    t = sub.add_parser("tune-mix") ; t.add_argument("files", nargs="+")
    a = p.parse_args()
    {"run" : cmd_run, "report" : cmd_report, "aa" : cmd_aa, "sites" : cmd_sites, "curve" : cmd_curve, "tune-mix" : cmd_tune_mix}[a.cmd](a)


if __name__ == "__main__" :
    main()
