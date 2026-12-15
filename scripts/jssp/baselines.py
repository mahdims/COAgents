"""Job shop search without learning (E2 in docs/ideas/jssp-integration-design.md).

The loop has the core's shape, with no networks: a basin of solutions grows
from its start until the search stagnates (STAGNATION steps without a new basin
minimum, compared by search key, as in core/HyperHeuristic.py) or
the basin is full, then the jump module restarts from a perturbed best. Each
step picks a solution of the basin (node) and a move, applies it, and adds the
result to the basin. Controllers differ only in how they pick the move:

    random     uniform over the moves
    roulette   adaptive roulette wheel: weights follow the mean improvement per
               CPU second of each move, with a floor
    bandit     UCB1 on the same reward
    only:<k>   move k alone (each move's own strength)
    random-no:<k>  uniform over the moves other than k
    oracle     one-step oracle: applies every move to the node and keeps the
               best result (ties at random); all calls count against the budget
    oracle-free  the same, but only the kept move's CPU counts: an upper bound
               for any move choice that looks one step ahead
    node-oracle  a random move tried on up to 8 nodes of the basin, the best
               result kept (node-choice headroom)
    joint-oracle every move tried on up to 4 nodes, the best result kept
    descent-oracle  every move from a random node, scored by the key after the
               move plus one descent sweep (the rollout label); the move's own
               result is kept (multi-step headroom)
    The three oracles above charge only the kept trial's CPU, like oracle-free.
    Oracles compare by search key.

The jump is the kick (default) or the frozen SLIM proposer (--jump slim).

Nodes are chosen uniformly from the current basin. Budgets are CPU seconds of
this process (time.process_time), so a loaded machine does not change results
much. Usage:

    python scripts/jssp/baselines.py run --set taillard --instances ta01 ta02 --seconds 10 --seeds 0 1 --out runs.jsonl
    python scripts/jssp/baselines.py run --generated 20x15 30x15 --count 50 --split dev --seconds 10 --out dev.jsonl
    python scripts/jssp/baselines.py report runs.jsonl

Decisions use generated instances (--generated, split dev; see
training/jssp/instances.py). Taillard and the classic sets are for reporting.
Gaps are to the best known makespan, or to the trivial lower bound for
generated instances, which have no best known value.
"""
import argparse
import json
import math
import os
import random
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [REPO, os.path.join(REPO, "model"), os.path.join(REPO, "core"), os.path.join(REPO, "problems", "vrp"), os.path.join(REPO, "problems", "vrp", "heuristics")]

import numpy as np
import torch

# Budgets are process CPU time, which counts every thread: keep torch on one
torch.set_num_threads(1)

from problems.jssp.instance import read_orlib, generate_taillard
from training.jssp import instances as corpus
from problems.jssp.adapter import JSSPAdapter
from problems.jssp.jump import JSSPKickModule, SLIMJumpModule
from problems.jssp.moves import MOVE_NAMES

STAGNATION = 12   # the core's stagnation threshold
BASIN_CAP  = 96   # the core's basin size cap
# Stagnation rule, recorded in each run: "basin-min" (the core's); runs before it
# counted steps without a new global best ("global-best")
LOOP = "basin-min"
def loop_label() -> str :
    # The stagnation threshold is part of the rule when it is not the core's 12
    label = LOOP if STAGNATION == 12 else f"{LOOP}-s{STAGNATION}"
    return label if BASIN_CAP == 96 else f"{label}-cap{BASIN_CAP}"


ORACLES = ("oracle", "oracle-free", "node-oracle", "joint-oracle", "descent-oracle")


class Controller :
    def __init__(self, kind : str, n_moves : int, rng : random.Random) -> None :
        self.kind = kind ; self.n = n_moves ; self.rng = rng
        self.count = np.zeros(n_moves) ; self.reward = np.zeros(n_moves) ; self.total = 0

    def pick(self) -> int :
        if self.kind.startswith("only:") : return int(self.kind.split(":")[1])
        if self.kind in ("random", "oracle", "oracle-free") : return self.rng.randrange(self.n)
        if self.kind.startswith("random-no:") :
            left = [k for k in range(self.n) if k != int(self.kind.split(":")[1])]
            return left[self.rng.randrange(len(left))]
        untried = np.flatnonzero(self.count == 0)
        if len(untried) : return int(untried[0])
        mean = self.reward / self.count
        if self.kind == "roulette" :
            weights = np.maximum(mean, 0.) + 0.05 * max(mean.max(), 1e-9)
            return int(self.rng.choices(range(self.n), weights=weights.tolist())[0])
        if self.kind == "bandit" :
            scale = max(mean.max(), 1e-9)
            ucb = mean / scale + math.sqrt(2.) * np.sqrt(math.log(self.total) / self.count)
            return int(np.argmax(ucb))
        raise ValueError(self.kind)

    def update(self, move : int, gain : float, seconds : float) -> None :
        # Reward: relative improvement of the result over the node, per CPU second
        self.count[move] += 1 ; self.total += 1
        self.reward[move] += max(gain, 0.) / max(seconds, 1e-4)


def trial(adapter, node, move : int, seed : int) :
    sol = node.copy() ; adapter.set_rng(sol, random.Random(seed))
    t = time.process_time() ; adapter.apply_move(move, sol)
    return (sol, time.process_time() - t)


def descend(adapter, sol, seed : int) -> float :
    """Search key after one first-improvement sweep over the adapter's descent moves."""
    cur = sol ; key = adapter.search_key(sol)
    for (i, m) in enumerate(adapter.descent_moves()) :
        (nxt, _) = trial(adapter, cur, m, seed + i)
        k = adapter.search_key(nxt)
        if k < key : (cur, key) = (nxt, k)
    return key


def oracle_step(kind : str, adapter, basin, rng : random.Random) :
    """(move, result, CPU of the kept trial, CPU of the others) for an oracle controller."""
    if kind in ("oracle", "oracle-free", "descent-oracle") :
        pairs = [(basin[rng.randrange(len(basin))], m) for m in range(adapter.n_moves)]
        pairs = [(pairs[0][0], m) for (_, m) in pairs]
    elif kind == "node-oracle" :
        move = rng.randrange(adapter.n_moves)
        pairs = [(node, move) for node in rng.sample(basin, min(8, len(basin)))]
    elif kind == "joint-oracle" :
        pairs = [(node, m) for node in rng.sample(basin, min(4, len(basin))) for m in range(adapter.n_moves)]
    else :
        raise ValueError(kind)
    results = [] ; extra = 0.
    for (node, move) in pairs :
        (sol, dt) = trial(adapter, node, move, rng.getrandbits(32))
        score = adapter.search_key(sol)
        if kind == "descent-oracle" :
            t = time.process_time() ; score = descend(adapter, sol, rng.getrandbits(32)) ; extra += time.process_time() - t
        results.append((score, rng.random(), move, sol, dt))
    adapter.set_rng(basin[0], rng)
    (_, _, move, sol, dt) = min(results, key=lambda r : r[:2])
    return (move, sol, dt, sum(r[4] for r in results) - dt + extra)


def run_one(instance_path : str, kind : str, seed : int, seconds : float, jump_kind : str = "kick", slim_k : int = 16) -> dict :
    gen = corpus.parse_name(instance_path)
    inst = generate_taillard(*gen) if gen else read_orlib(instance_path)
    adapter = JSSPAdapter(inst) ; rng = random.Random(seed)
    jump = JSSPKickModule(adapter) if jump_kind == "kick" else SLIMJumpModule(adapter, k=slim_k)
    ctrl = Controller(kind, adapter.n_moves, rng)
    start = adapter.new_solution(rng) ; adapter.initial_solution(start)
    basin = [start] ; best = start.copy() ; since_best = 0
    best_key = basin_min = adapter.search_key(start)
    calls = np.zeros(adapter.n_moves, dtype=np.int64) ; cpu = np.zeros(adapter.n_moves)
    trace = [(0., best.makespan)] ; t0 = time.process_time() ; steps = 0 ; jumps = 0 ; uncharged = 0.
    while time.process_time() - t0 - uncharged < seconds :
        if since_best >= STAGNATION or len(basin) >= BASIN_CAP :
            (sol, _) = jump.jump(None, best.sequence.ravel(), steps, jumps, rng)
            basin = [sol] ; since_best = 0 ; jumps += 1
            basin_min = adapter.search_key(sol)
            if basin_min < best_key :
                best = sol.copy() ; best_key = basin_min ; trace.append((time.process_time() - t0 - uncharged, best.makespan))
        node = basin[rng.randrange(len(basin))]
        if kind in ORACLES :
            (move, sol, dt, others) = oracle_step(kind, adapter, basin, rng)
            if kind != "oracle" : uncharged += others
        else :
            move = ctrl.pick() ; sol = node.copy()
            t = time.process_time() ; adapter.apply_move(move, sol) ; dt = time.process_time() - t
        calls[move] += 1 ; cpu[move] += dt ; steps += 1
        ctrl.update(move, (node.makespan - sol.makespan) / node.makespan, dt)
        basin.append(sol)
        key = adapter.search_key(sol)
        if key < basin_min :
            basin_min = key ; since_best = 0
            if key < best_key :
                best = sol.copy() ; best_key = key ; trace.append((time.process_time() - t0 - uncharged, best.makespan))
        else :
            since_best += 1
    assert adapter.is_feasible(best)
    seconds_used = time.process_time() - t0   # all CPU, including what oracle-free does not charge
    return {"instance" : inst.name if gen else os.path.basename(instance_path)[:-4], "lower" : inst.lower_bound, "controller" : kind, "seed" : seed, "seconds" : seconds, "jump" : jump_kind if jump_kind == "kick" else f"slim{slim_k}", "loop" : loop_label(),
            "start" : start.makespan, "best" : best.makespan, "steps" : steps, "jumps" : jumps,
            "calls" : calls.tolist(), "cpu" : cpu.round(3).tolist(), "trace" : trace, "cpu_total" : round(seconds_used, 3)}


def cmd_run(a) -> None :
    kinds = a.controllers or (["random", "roulette", "bandit"] + [f"only:{k}" for k in range(len(MOVE_NAMES))])
    valid = {"random", "roulette", "bandit"} | set(ORACLES) | {f"random-no:{k}" for k in range(len(MOVE_NAMES))} | {f"only:{k}" for k in range(len(MOVE_NAMES))}
    unknown = [k for k in kinds if k not in valid]
    if unknown :
        sys.exit(f"unknown controllers {unknown}; choose from {sorted(valid)}")
    done = set()
    if os.path.exists(a.out) :
        with open(a.out) as f :
            previous = [json.loads(line) for line in f]
        budgets = {(r["seconds"], r.get("jump", "kick"), r.get("loop", "global-best")) for r in previous}
        label = a.jump if a.jump == "kick" else f"slim{a.slim_k}"
        if budgets and budgets != {(a.seconds, label, loop_label())} :
            sys.exit(f"{a.out} holds runs with (budget, jump, loop) {sorted(budgets)}, not {(a.seconds, label, loop_label())}: use another output file")
        done = {(r["instance"], r["controller"], r["seed"]) for r in previous}
    names = a.instances or [] 
    for size in a.generated or [] :
        (n, m) = map(int, size.split("x"))
        names += [corpus.generate(a.split, n, m, i).name for i in range(a.count)]
    if not names : sys.exit("give --instances or --generated")
    for name in names :
        path = name if corpus.parse_name(name) else os.path.join(REPO, "dataset", "jssp", a.set, name + ".txt")
        for seed in a.seeds :
            for kind in kinds :
                if (name, kind, seed) in done : continue
                r = run_one(path, kind, seed, a.seconds, a.jump, a.slim_k)
                with open(a.out, "a") as f : f.write(json.dumps(r) + "\n")
                print(f"{name} {kind:10s} seed {seed}: {r['start']} -> {r['best']} ({r['steps']} steps, {r['jumps']} jumps)", flush=True)


def cmd_report(a) -> None :
    rows = [] ; best_known = {}
    for path in a.files :
        with open(path) as f : rows += [json.loads(line) for line in f]
    for s in ("taillard", "classic") :
        with open(os.path.join(REPO, "dataset", "jssp", s, "BestObj.json")) as f :
            for (k, v) in json.load(f).items() : best_known[k] = v["cost"] or v["lower"]
    budgets = sorted({(r["seconds"], r.get("jump", "kick"), r.get("loop", "global-best")) for r in rows})
    if len(budgets) != 1 :
        sys.exit(f"the files mix (budget, jump, loop) settings {budgets}; report one at a time")
    kinds = sorted({r["controller"] for r in rows}, key=lambda k : (k.startswith("only"), k))
    instances = sorted({r["instance"] for r in rows})
    ref = lambda r : best_known.get(r["instance"]) or r["lower"]
    gap = lambda r : 100. * (r["best"] - ref(r)) / ref(r)
    print(f"Mean gap to best known (lower bound for generated instances), % ({len(instances)} instances, seeds {sorted({r['seed'] for r in rows})}, {rows[0]['seconds']} CPU s, {rows[0].get('jump', 'kick')} jump)\n")
    base = "random" if "random" in kinds else kinds[0]
    base_gap = {(r["instance"], r["seed"]) : gap(r) for r in rows if r["controller"] == base}
    print(f"| controller | mean gap | minus {base}, 95 % interval | wins | steps | share of CPU per move |")
    print("|---|---|---|---|---|---|")
    by = {k : [r for r in rows if r["controller"] == k] for k in kinds}
    per_instance_best = {(r["instance"], r["seed"]) : min(x["best"] for x in rows if x["instance"] == r["instance"] and x["seed"] == r["seed"]) for r in rows}
    for k in kinds :
        rs = by[k] ; name = k if not k.startswith("only:") else "only " + MOVE_NAMES[int(k[5:])]
        cpu = np.sum([r["cpu"] for r in rs], axis=0) ; share = cpu / max(cpu.sum(), 1e-9)
        wins = sum(r["best"] == per_instance_best[(r["instance"], r["seed"])] for r in rs)
        shares = " ".join(f"{100 * x:.0f}" for x in share) if not k.startswith("only") else "-"
        d = np.array([gap(r) - base_gap[(r["instance"], r["seed"])] for r in rs if (r["instance"], r["seed"]) in base_gap])
        diff = "-" if k == base or len(d) < 2 else f"{d.mean():+.2f} ± {1.96 * d.std(ddof=1) / np.sqrt(len(d)):.2f}"
        print(f"| {name} | {np.mean([gap(r) for r in rs]):.2f} | {diff} | {wins}/{len(rs)} | {int(np.mean([r['steps'] for r in rs]))} | {shares} |")
    print("\nMove order for the CPU shares: " + ", ".join(MOVE_NAMES))


if __name__ == "__main__" :
    p = argparse.ArgumentParser() ; sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--set", default="taillard") ; r.add_argument("--instances", nargs="+")
    r.add_argument("--generated", nargs="+", help="sizes such as 20x15, generated in --split")
    r.add_argument("--split", default="dev", choices=sorted(corpus.SPLITS)) ; r.add_argument("--count", type=int, default=50)
    r.add_argument("--controllers", nargs="*") ; r.add_argument("--seeds", nargs="+", type=int, default=[0])
    r.add_argument("--seconds", type=float, default=10.) ; r.add_argument("--out", required=True)
    r.add_argument("--jump", choices=("kick", "slim"), default="kick")
    r.add_argument("--slim-k", type=int, default=16, help="proposals per SLIM jump")
    s = sub.add_parser("report") ; s.add_argument("files", nargs="+")
    r.add_argument("--basin-cap", type=int, default=BASIN_CAP, help="basin size that forces a jump")
    r.add_argument("--stagnation", type=int, default=STAGNATION, help="steps without a new basin minimum before a jump")
    a = p.parse_args()
    if a.cmd == "run" : (STAGNATION, BASIN_CAP) = (a.stagnation, a.basin_cap)
    cmd_run(a) if a.cmd == "run" else cmd_report(a)
