"""Round-11 tracer (jumps and landings, card 0021): trace10.py plus

  jumpfree true: the CPU of every jump (heat map, beam, fallback) is not charged.
  rand     "eq" | "cheap": the beam ignores the heat map: routes to rebuild are drawn uniformly and the beam runs on a
           flat map (0.5 everywhere). "eq" still computes the heat-map row as main does (charged) and discards it;
           "cheap" makes no heat-map call.
  tailfree true: decisions unchanged; at each jump the charged CPU since the basin's last new minimum (stamped in
           the history update) is refunded.
  pat      k: jump after k consecutive moves without a new basin minimum (main: 12). The tracer counts them and
           returns the (-1, -1, -1) sentinel from the wrapped predictMove and lowestNodeRandomMove, which makes the
           solver jump at the next iteration.
Logged: "r11" (refunded tail seconds, sentinels returned, rand beams and their failures).

Round-10 tracer (batch 1 of docs/autoresearch/ideas/round10-review.md): trace9.py plus

  rp       {"ms": m, "top3": bool}: the network decides every call as in main; at improve sites (calls after the
           first of a basin, warm-start basin excluded) the call's CPU is not charged and m ms is charged instead
           (repriced teacher). Basin-start and warm-start calls are charged in full. top3: at improve sites the move
           on the network's node is drawn from its three highest-scoring legal moves with probabilities 0.5/0.3/0.2
           (renormalised if fewer are legal; rescue-path picks are left alone), from a separate generator.
  site_charge_ms  with "sites": m ms charged at every improve site the arm answers with the random lowest-node
           move instead of the network (ctl1.5 = sites [start, warm] + 1.5 ms).
  B        {"pct": 2.0, "cap": 2}: continuation from the basin minimum (review simplifications). At a jump, if the
           active basin's minimum key is above the incumbent's key (bestValue) and at most pct % above it, its
           decoded solution is feasible (adapter.is_feasible), and fewer than cap consecutive jumps have already
           left from a basin minimum, the jump receives that minimum's route code instead of the incumbent's.
           The counter resets when a jump leaves from the incumbent or the incumbent improves. Charged (solver
           work). Applied only where the jump tries the beam (iteration > BEAM_AFTER_ITERATION); the other jumps
           ignore the route code. Logged per basin: "origin" (inc | min), "exc" (depth); totals in "B".
Peak RSS is reported in MB on Linux (KB units) and macOS (bytes).

Round-9 tracer: trace8.py plus the card 0018 fork pass (review change 2), diagnosis only.

Added arm key:
  fork     {"every": n, "late": f}: at every n-th beam jump after the share f of the loop budget, from the generator
           state the solver's own beam will use, draw candidates on the heat-map row the solver computed:
           c3_0..c3_3 four three-route beams (flip-probability route choice, as deployed; c3_0 is the solver's own
           draw), c2 one two-route beam, u3_0..u3_3 four three-route beams with uniform route choice. Each feasible
           candidate is descended by the round-6 replay (random untried move on the lowest-cost live solution,
           the solver's masks, 11 stalled moves). All uncharged; generators restored; the solver then runs its own
           beam, so decisions are unchanged. Logged per candidate in "forks".
  min4     {"k": 4, "charge_ms": c, "beams_charged": b}: closed-loop H0(c) oracle. At every beam jump, k three-route
           beam candidates on the solver's heat-map row (the first from the solver's own generator state, the others
           from seeded draws) are each descended by the round-6 replay; the jump lands at the candidate whose
           replayed basin minimum is lowest. The heat-map and the first beam are charged as in base; the descents are
           uncharged; the k-1 extra beam searches are charged if b, and c ms are charged per jump (a ranker call).
           If no candidate is feasible the jump falls back as today.
Basin records also carry "inc_h" (the incumbent's route hash at the jump), so a return to the incumbent is
min_h == inc_h.
Round-7 tracer (trace7.py plus the probe oracle and exit logging):

Added arm keys:
  oracle   {"charge_ms": c}: at every network call site (predictMove), the network is not called. All legal untried
           moves on the lowest-cost live solution of the active basin are probed from the generator state the
           solver's own move will use (probe CPU uncharged); a move whose child beats the basin minimum is taken,
           drawn uniformly among such moves from a separate generator; if there is none, the solver's random
           untried move on that solution (lowestNodeRandomMove). Each call is charged c ms of CPU.
  cap      {"k": 5, "mode": "tree" | "rand"} (card 0016): the network call reads a connected context of at most k
           solutions of the active basin after psg3to2 (direct active sample): tree = the lowest-cost live solution,
           its ancestors nearest first, then the cheapest live neighbour (else cheapest neighbour) until k;
           rand = grown from a random live solution through random neighbours; ctx = the whole active basin is
           read (as deployed) but the pick is restricted to the tree set (the context control). Stored u rows. The pick is the argmax
           of node x move score over legal pairs in the context; if all are zero, the deployed call is made instead.
           Charged as a network call (netfree applies to it).
Added logging: at every exit, the untried legal moves left on the basin minimum ("min_untried").

python trace8.py <checkout> <instance.txt> <cvrp|vrptw> <seed> <cpu_budget_s> <out.json> '<arm json>'

Runs the unmodified HyperHeuristic.solve of <checkout> (0012 branch, 42bc01ec) and instruments it
by wrapping. Every arm is charged its full process CPU (startup included) except where stated.
Arm keys:
  opts     attributes set on the solver, or on the jump module when the solver lacks them
           (the bar: descendRootSweeps 3, descendRootNoNetwork true, moveFreshOnly 0)
  netfree  true: CPU inside predictMove is not charged (price bound)
  never    true: predictMove is replaced by lowestNodeRandomMove (no network calls at all)
  probe    true: at every network call, every one of the 19 moves is tried on the network's node
           and on the lowest-cost live node of the active basin, from the generator state the
           solver's own move will use (CPU uncharged, generators restored, decisions unchanged)
Logged in every arm: CPU by part (network call, its model_inference, solver moves, embeddings,
jumps, root descents and their trials), per-basin records, and every new best.
ITER_CAP=<n> replaces the budget by an iteration cap and records decisions (equivalence).
"""
import os, sys, time, json, random, resource
pt = time.process_time
REPO, INST, PT, SEED, BUDGET, OUT = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
ARM = json.loads(sys.argv[7]) if len(sys.argv) > 7 else {}
for p in ("core", "problems/vrp", "problems/vrp/heuristics", "model", ""):
    sys.path.append(os.path.join(REPO, p))
import numpy as np
import torch as th
th.set_num_threads(1)
random.seed(SEED); np.random.seed(SEED); th.manual_seed(SEED)
import HyperHeuristic as HHmod
from HyperHeuristic import HyperHeuristic
import historyHH
import problems.vrp as PV
from InstanceReader import InstanceReader
from inferance import build_load_model, build_load_E2E_model, deploy_model

model = deploy_model(build_load_model(path_checkpoint=f"/{PT}/checkpoints/"), device_id=-1)
model_e2e = deploy_model(build_load_E2E_model(path_checkpoint=f"/{PT}/checkpointsE2E/"), device_id=-1)
inst = InstanceReader(os.path.abspath(INST)); inst.setDistanceType(True); inst.read(); inst.BuildPyVRPData()
CAP = int(os.environ.get("ITER_CAP", "0"))
A = {"uncharged": 0.0, "call_cpu": 0.0, "calls": 0, "inf_cpu": 0.0, "move_cpu": 0.0, "moves": 0, "embed_cpu": 0.0,
     "embeds": 0, "jump_cpu": 0.0, "jumps": 0, "desc_cpu": 0.0, "desc_trials": 0, "desc_steps": 0, "nocall_cpu": 0.0,
     "nocalls": 0, "probe_cpu": 0.0}
def charged(): return pt() - A["uncharged"]
ctx = {"where": "solver", "after_jump": False}
RP = ARM.get("rp"); BB = ARM.get("B"); SCM = float(ARM.get("site_charge_ms", 0.0))
trng = random.Random(1000003 * SEED + 29)
R11 = {"stall": 0, "min": float("inf"), "min_t": None, "tail_s": 0.0, "sentinels": 0, "rand_beams": 0, "rand_fail": 0}
PAT = int(ARM.get("pat", 0)); RAND = ARM.get("rand")
bstate = {"exc": 0, "inc": float("inf"), "fired": 0, "checked": 0, "infeasible": 0, "capped": 0}
last = {}
decisions = []; imp = []; basins = []; calls = []
run_best = [float("inf")]
alg = None

_upd = historyHH.HistoryHH.update
def upd(self, vertex, heuristic, sample):
    r = _upd(self, vertex, heuristic, sample)
    c = float(self.get_cost(len(self) - 1)[-1 if vertex >= 0 else 0])
    if CAP: decisions.append((int(vertex), int(heuristic), c))
    if vertex < 0 or c < R11["min"]: R11["min"] = c; R11["stall"] = 0; R11["min_t"] = charged()
    elif ctx["where"] == "solver": R11["stall"] += 1
    if alg is not None and basins:
        b = basins[-1]
        if vertex >= 0 and ctx["where"] == "solver":
            pc = float(self.get_cost(len(self) - 1)[vertex])
            k = f'{ctx.get("src", "?")}|{"low" if ctx.get("node_low", True) else "other"}|{"par" if c < pc else "nopar"}|{"min" if c < b["min"] else "nomin"}'
            b.setdefault("mv", {}); b["mv"][k] = b["mv"].get(k, 0) + 1
        b["min"] = min(b["min"], c); b["size"] = int(self[-1].n[0])
        if vertex < 0: b["land"] = c
        if ctx["where"] == "desc": b["desc_steps"] += 1; A["desc_steps"] += 1
    if vertex >= 0 and ctx["where"] == "solver" and ctx.get("pending") is not None:
        ctx["pending"]["child"] = c; ctx["pending"] = None   # the solver's own child of a probed call
    if c < run_best[0]:
        src = "land" if vertex < 0 else ("desc" if ctx["where"] == "desc" else ctx.get("src", "warm"))
        run_best[0] = c; imp.append((round(charged(), 3), c, alg.iter if alg is not None else 0, src))
        if basins: basins[-1]["new_best"] = True
    return r
historyHH.HistoryHH.update = upd

_am = PV.VRPAdapter.apply_move
def am(self, move_id, solution):
    t = pt(); r = _am(self, move_id, solution); dt = pt() - t
    if ctx["where"] == "solver": A["move_cpu"] += dt; A["moves"] += 1
    elif ctx["where"] == "desc": A["desc_trials"] += 1
    return r
PV.VRPAdapter.apply_move = am
_emb = PV.VRPAdapter.embed
def emb(self, solution):
    t = pt(); r = _emb(self, solution)
    if ctx["where"] == "solver": A["embed_cpu"] += pt() - t; A["embeds"] += 1
    return r
PV.VRPAdapter.embed = emb

_jump = PV.VRPHeatmapModule.jump
import hashlib, beamHH
DEPOT = int(inst.depot)
def canon_t(t):
    rs = []
    for rt in beamHH.list_routes(np.asarray(t)):
        rt = tuple(int(c) for c in rt if int(c) != DEPOT)
        if not rt: continue
        if PT == "cvrp": rt = min(rt, rt[::-1])
        rs.append(rt)
    return hashlib.blake2b(repr(tuple(sorted(rs))).encode(), digest_size=8).hexdigest()
def canon_sol(sol):
    rs = []
    for rt in sol.routes:
        rt = tuple(int(c) for c in rt if int(c) != DEPOT)
        if not rt: continue
        if PT == "cvrp": rt = min(rt, rt[::-1])
        rs.append(rt)
    return hashlib.blake2b(repr(tuple(sorted(rs))).encode(), digest_size=8).hexdigest()
seen = {"min": set(), "land": set()}
def jump(self, history, best_code, iteration, n_jumps, rng):
    if ARM.get("tailfree") and R11["min_t"] is not None:
        dt_ = max(0.0, charged() - R11["min_t"]); A["uncharged"] += dt_; R11["tail_s"] += dt_
    if basins: basins[-1]["end_cpu"] = round(charged(), 4)   # the basin's own work ends where the jump starts
    tu = pt()
    if len(history):                                         # the basin being left: its minimum, repeated or new (uncharged)
        cst = history.get_cost(len(history) - 1); hm = canon_t(history.get_route(len(history) - 1, int(np.argmin(cst))))
        if basins: basins[-1]["min_rep"] = hm in seen["min"]; basins[-1]["min_h"] = hm
        if basins and history is alg.history:
            _c, _lg = legal_mask(alg); basins[-1]["min_untried"] = int(_lg[int(np.argmin(_c))].sum())
        seen["min"].add(hm)
    A["uncharged"] += pt() - tu
    origin = "inc"
    if BB is not None and alg is not None and history is alg.history and len(history) and iteration > self.BEAM_AFTER_ITERATION:
        if alg.bestValue < bstate["inc"]: bstate["inc"] = float(alg.bestValue); bstate["exc"] = 0
        cst = history.get_cost(len(history) - 1); im = int(np.argmin(cst)); km = float(cst[im]); inc = float(alg.bestValue)
        if inc < km <= inc * (1 + BB.get("pct", 2.0) / 100.0):
            bstate["checked"] += 1
            if bstate["exc"] >= BB.get("cap", 2): bstate["capped"] += 1
            else:
                code = history.get_route(len(history) - 1, im)
                if alg.adapter.is_feasible(alg.adapter.decode(code, alg.adapter.new_solution(alg.rand))):
                    best_code = code; origin = "min"; bstate["fired"] += 1
                else: bstate["infeasible"] += 1
        if origin == "min": bstate["exc"] += 1
        else: bstate["exc"] = 0
    t = pt(); r = _jump(self, history, best_code, iteration, n_jumps, rng); dj = pt() - t; A["jump_cpu"] += dj; A["jumps"] += 1
    if ARM.get("jumpfree"): A["uncharged"] += dj
    tu = pt(); hl = canon_sol(r[0]); land_rep = hl in seen["land"] or hl in seen["min"]; seen["land"].add(hl); A["uncharged"] += pt() - tu
    basins.append({"i": len(basins), "iter": alg.iter, "cpu": round(charged(), 4), "kind": r[1], "land": None, "min": float("inf"),
                   "size": 1, "moves": 0, "calls": 0, "nocalls": 0, "desc_steps": 0, "new_best": False, "inc_before": run_best[0],
                   "land_rep": land_rep, "walk_fb": 0, "walk": 0, "inc_h": canon_t(alg.bestRoute), "origin": origin, "exc": bstate["exc"]})
    ctx["after_jump"] = True
    return r
PV.VRPHeatmapModule.jump = jump

_dr = HyperHeuristic.descendRoot
def descendRoot(self, root):
    t = pt(); ctx["where"] = "desc"
    try: return _dr(self, root)
    finally: ctx["where"] = "solver"; A["desc_cpu"] += pt() - t
HyperHeuristic.descendRoot = descendRoot

_abi = HyperHeuristic.activeBasinInference
def abi(self, sample):
    t = pt(); r = _abi(self, sample); A["inf_cpu"] += pt() - t; last["pred"] = r; return r
_p32 = historyHH.HistoryHH.psg3to2
def p32(psg3):
    r = _p32(psg3); last["vmap"] = r[0]; last["n2"] = int(r[1].n.sum()); last["s"] = int(r[1].s); return r
historyHH.HistoryHH.psg3to2 = staticmethod(p32)
HyperHeuristic.activeBasinInference = abi

def gens(): return (random.getstate(), np.random.get_state(), alg.rand.getstate())
def set_gens(g): random.setstate(g[0]); np.random.set_state(g[1]); alg.rand.setstate(g[2])

def legal_mask(self):
    cost = self.history.get_cost(len(self.history) - 1)
    legal = np.ones((cost.size, self.adapter.n_moves), dtype=bool)
    e = self.history[-1].e
    legal[e[:, 0], e[:, 2]] = False
    legal[e[cost[e[:, 0]] <= cost[e[:, 1]], 1], :] = False
    return cost, legal

def try_all(self, node, shift=False):
    """Keys after each of the 19 moves on stored solution `node` of the active basin, each from
    the generator state the solver's own move will start from (shift: from another state, to see
    how much of a move's outcome is the draw)."""
    g = gens(); b = len(self.history) - 1; out = []
    if shift:
        set_gens(g); random.random(); np.random.rand(); self.rand.random(); g2 = gens()
    for m in range(self.adapter.n_moves):
        set_gens(g2 if shift else g)
        s = self.adapter.new_solution(self.rand)
        s = self.history.get_solution(b, node, s)
        _am(self.adapter, m, s)
        out.append(self.searchKey(s))
    set_gens(g)
    return out

def descend_from(self, node, sweeps=3):
    """The bar's descent (HyperHeuristic.descendRoot: first-improvement sweeps over the 19 moves in
    id order) from stored solution `node`, not stored. Returns (key, trials, steps)."""
    g = gens(); b = len(self.history) - 1
    cur = self.history.get_solution(b, node, self.adapter.new_solution(self.rand)); key = self.searchKey(cur)
    trials = steps = 0
    for _ in range(sweeps):
        improved = False
        for m in range(self.adapter.n_moves):
            tr = self.adapter.new_solution(self.rand); self.adapter.copy_into(tr, cur); self.adapter.set_rng(tr, self.rand)
            _am(self.adapter, m, tr); trials += 1; k = self.searchKey(tr)
            if k < key: cur, key, improved = tr, k, True; steps += 1
        if not improved: break
    set_gens(g)
    return (float(key), trials, steps)

def replay_never(self, stall=11, cap=96):
    """A 'never' basin (random untried move on the lowest-cost live solution, the solver's masks) from the
    active basin's root, uncharged and not stored. Stops after `stall` moves in a row without a new basin
    minimum (the solver jumps when no_update reaches 12) or at `cap` solutions. Returns (min key, moves)."""
    g = gens(); b = len(self.history) - 1
    rr = random.Random(hash((SEED, len(basins))) & 0xffffffff)
    root = self.history.get_solution(b, 0, self.adapter.new_solution(self.rand))
    sols = [root]; keys = [self.searchKey(root)]; tried = [set()]; dead = [False]
    bmin = keys[0]; fails = 0; moves = 0
    while fails < stall and len(sols) < cap:
        live = [i for i in range(len(sols)) if not dead[i] and len(tried[i]) < self.adapter.n_moves]
        if not live: break
        i = min(live, key=lambda j: keys[j])
        m = rr.choice([x for x in range(self.adapter.n_moves) if x not in tried[i]]); tried[i].add(m)
        s2 = self.adapter.new_solution(self.rand); self.adapter.copy_into(s2, sols[i]); self.adapter.set_rng(s2, rr)
        _am(self.adapter, m, s2); k = self.searchKey(s2); moves += 1
        sols.append(s2); keys.append(k); tried.append(set()); dead.append(k >= keys[i])
        if k < bmin: bmin = k; fails = 0
        else: fails += 1
    set_gens(g)
    return (float(bmin), moves)

ORACLE = ARM.get("oracle")
orng = random.Random(1000003 * SEED + 17)
def oracle_move(self):
    """The probe oracle at a network call site (see the arm keys). Returns (move tuple, probe record)."""
    cost, legal = legal_mask(self)
    live = np.flatnonzero(legal.any(axis=1))
    if live.size == 0: return (-1, -1, -1), None
    low = int(live[np.argmin(cost[live])]); bmin = float(cost.min())
    keys = try_all(self, low)
    pos = [m for m in range(self.adapter.n_moves) if legal[low, m] and keys[m] < bmin]
    rec = {"bsize": int(cost.size), "nlegal": int(legal[low].sum()), "npos": len(pos)}
    if pos:
        m = pos[orng.randrange(len(pos))]; rec["pkey"] = keys[m]
        la = sum(int(s_.n[0]) for s_ in self.history[:-1])
        return (la, la + low, int(m)), rec
    return None, rec

_pm = HyperHeuristic.predictMove
def predictMove(self, type="PSG3"):
    if PAT and R11["stall"] >= PAT: R11["sentinels"] += 1; return (-1, -1, -1)
    if ORACLE is not None:
        tp = pt(); r, orec = oracle_move(self); A["uncharged"] += pt() - tp
        fell = r is None
        if fell: r = _lnr(self)
        A["uncharged"] -= ORACLE.get("charge_ms", 0.0) / 1000.0
        site = ("start" if ctx["after_jump"] else "improve") if basins else "warm"; ctx["after_jump"] = False
        ctx["src"] = "oracle" if not fell else "ofall"; ctx["node_low"] = True
        A["calls"] += 1
        if basins: basins[-1]["calls"] += 1
        if orec is not None:
            orec["site"] = site; orec["fell"] = fell; calls.append(orec)
            if not fell: ctx["pending"] = orec
        return r
    if "sites" in ARM:
        site0 = ("start" if ctx["after_jump"] else "improve") if basins else "warm"
        if site0 not in ARM["sites"]:
            r0 = lowestNodeRandomMove(self)
            if site0 == "improve" and SCM: A["uncharged"] -= SCM / 1000.0; A["ctl_charged"] = A.get("ctl_charged", 0) + 1
            return r0
    t = pt(); r = _pm(self, type); dt = pt() - t
    A["call_cpu"] += dt; A["calls"] += 1
    if ARM.get("netfree"): A["uncharged"] += dt
    site = ("start" if ctx["after_jump"] else "improve") if basins else "warm"; ctx["after_jump"] = False; ctx["src"] = "net"
    if RP is not None and site == "improve":
        A["uncharged"] += dt - RP["ms"] / 1000.0; A["rp_calls"] = A.get("rp_calls", 0) + 1; A["rp_cpu"] = A.get("rp_cpu", 0.0) + dt
        if RP.get("top3") and r[0] != -1: r = top3(self, r)
    if basins: basins[-1]["calls"] += 1
    if WALK and r[0] != -1:
        tw = pt()
        psg3 = self.history.sample(); la = int(psg3.n[:-1].sum()); (vmap, psg2) = self.history.psg3to2(psg3); pred = _abi(self, psg2)
        Nn = int(psg3.n.sum())
        npred = np.zeros(Nn, dtype=pred.dtype); npred[vmap] = pred[: psg2.n.sum()]
        ep = np.zeros((Nn, psg3.s), dtype=pred.dtype); ep[vmap] = pred[psg2.n.sum():].reshape(-1, psg2.s)
        cost, legal = legal_mask(self)
        cond = npred[la:, None] * ep[la:] * legal
        # a pick from the rescue path (all masked scores zero) is not stored: its scores are random
        ctx["rows"] = (len(self.history), ep[la:].copy()) if cond.size and cond.max() > 0 else None
        A["uncharged"] += pt() - tw
    if r[0] != -1:
        tl = pt(); cost, legal = legal_mask(self); live = np.flatnonzero(legal.any(axis=1))
        ctx["node_low"] = bool(live.size and int(r[1] - r[0]) == int(live[np.argmin(cost[live])])); A["uncharged"] += pt() - tl
    if ARM.get("probe") and r[0] != -1:
        tp = pt(); ctx["where"] = "probe"
        (la, node, move) = r; node = int(node - la)
        cost, legal = legal_mask(self)
        live = np.flatnonzero(legal.any(axis=1))
        low = int(live[np.argmin(cost[live])]) if live.size else -1
        rec = {"site": site, "iter": self.iter, "cpu": round(charged(), 4), "bsize": int(cost.size), "basin": len(basins),
               "node": node, "move": int(move), "low": low, "pkey": float(cost[node]), "lkey": float(cost[low]) if low >= 0 else None,
               "bmin": float(cost.min()), "inc": run_best[0], "ms": round(1000 * dt, 3),
               "legal_node": legal[node].astype(int).tolist(), "legal_low": legal[low].astype(int).tolist() if low >= 0 else None}
        rec["keys_node"] = try_all(self, node)
        if ARM.get("scores"):
            # the move scores the call used (recomputed from the same input: the network is deterministic)
            psg3 = self.history.sample(); (vmap, psg2) = self.history.psg3to2(psg3); pred = _abi(self, psg2)
            ep = np.zeros(shape=(psg3.n.sum(), psg3.s), dtype=pred.dtype); ep[vmap] = (pred[psg2.n.sum():].reshape(-1, psg2.s))[:]
            rec["scores_node"] = [float(x) for x in ep[la + node]]
            if low >= 0: rec["scores_low"] = [float(x) for x in ep[la + low]]
        rec["keys_low"] = (rec["keys_node"] if low == node else try_all(self, low)) if low >= 0 else None
        if len(calls) % 4 == 0: rec["keys_node2"] = try_all(self, node, shift=True)
        if site == "start":
            (rec["desc_key"], rec["desc_trials"], rec["desc_steps"]) = descend_from(self, 0)
            if ARM.get("replay"): (rec["never_key"], rec["never_moves"]) = replay_never(self)
        calls.append(rec); ctx["pending"] = rec
        ctx["where"] = "solver"; d = pt() - tp; A["probe_cpu"] += d; A["uncharged"] += d
    return r
HyperHeuristic.predictMove = predictMove

def top3(self, r):
    """Move on the network's node drawn from its three highest-scoring legal moves (0.5/0.3/0.2), from the last
    call's scores. Rescue-path picks (all masked scores zero) are kept."""
    (la, node, move) = r; vm = last.get("vmap"); pred = last.get("pred")
    if vm is None or pred is None: return r
    j = np.flatnonzero(np.asarray(vm) == node)
    if j.size == 0: return r
    n2 = last["n2"]; row = np.asarray(pred[n2:]).reshape(n2, last["s"])[int(j[0])]
    cost, legal = legal_mask(self); lg = legal[int(node - la)]
    sc = np.where(lg, row, 0.0)
    if sc[move] <= 0: return r
    order = [int(m) for m in np.argsort(-sc, kind="stable") if sc[m] > 0][:3]
    w = [0.5, 0.3, 0.2][: len(order)]; x = trng.random() * sum(w); acc = 0.0; pick = order[-1]
    for m, wi in zip(order, w):
        acc += wi
        if x < acc: pick = m; break
    A["top3"] = A.get("top3", 0) + 1; A["top3_changed"] = A.get("top3_changed", 0) + int(pick != int(move))
    return (la, node, pick)

WALK = ARM.get("walk")          # "net" | "inv" | "prior"
PRIOR = ARM.get("prior", {}).get(PT)
def walk_move(self):
    """0014: the lowest live node as today; its highest-scored legal untried move from the last call's stored row
    (inv: lowest-scored; prior: first legal move in a fixed per-problem order). Falls back to the random move."""
    cost, legal = legal_mask(self)
    live = np.flatnonzero(legal.any(axis=1))
    if live.size == 0: return (-1, -1, -1)
    L = int(live[np.argmin(cost[live])]); la = sum(int(s.n[0]) for s in self.history[:-1])
    if WALK == "prior":
        mv = next(m for m in PRIOR if legal[L, m])
    else:
        st = ctx.get("rows")
        if st is None or st[0] != len(self.history) or L >= st[1].shape[0]:
            if basins: basins[-1]["walk_fb"] += 1
            return _lnr(self)
        row = np.where(legal[L], st[1][L] if WALK == "net" else -st[1][L], -np.inf)
        mv = int(np.argmax(row))
    if basins: basins[-1]["walk"] += 1
    return (la, la + L, int(mv))
_lnr = HyperHeuristic.lowestNodeRandomMove
def lowestNodeRandomMove(self):
    if PAT and R11["stall"] >= PAT: R11["sentinels"] += 1; return (-1, -1, -1)
    t = pt(); r = walk_move(self) if WALK else _lnr(self); A["nocall_cpu"] += pt() - t; A["nocalls"] += 1
    ctx["after_jump"] = False; ctx["src"] = "nocall"; ctx["node_low"] = True
    if basins: basins[-1]["nocalls"] += 1
    return r
HyperHeuristic.lowestNodeRandomMove = lowestNodeRandomMove
def predictMoveLow(self, type="PSG2"):
    """The network's move head on the lowest-cost live node of the active basin (node head unused);
    the same inference, masks and rescue path as predictMove."""
    psg3 = self.history.sample(); la = psg3.n[:-1].sum()
    (vmap, psg2) = self.history.psg3to2(psg3)
    pred = self.activeBasinInference(psg2)
    ep = np.zeros(shape=(psg3.n.sum(), psg3.s), dtype=pred.dtype)
    ep[vmap] = (pred[psg2.n.sum():].reshape(-1, psg2.s))[:]
    cost, legal = legal_mask(self)
    live = np.flatnonzero(legal.any(axis=1))
    if live.size == 0: return (-1, -1, -1)
    low = int(live[np.argmin(cost[live])])
    row = np.where(legal[low], ep[la + low], -1.0)
    return (la, la + low, int(np.argmax(row)))

CAP_ARM = ARM.get("cap")
crng = random.Random(7919 * SEED + 1)
def cap_predict(self, type="PSG2"):
    from inferance import model_inference
    from datastructures import Sample
    h = self.history; k = CAP_ARM["k"]
    vmap, p2 = h.psg3to2(h.sample(1)); n2 = int(p2.n.sum())
    if n2 <= k: A["cap_small"] = A.get("cap_small", 0) + 1; return _pm_orig(self, type)
    cost, legal = legal_mask(self)
    par = -np.ones(n2, dtype=int); ch = [[] for _ in range(n2)]
    for (a, b, _) in p2.e: par[b] = a; ch[a].append(int(b))
    live2 = legal[vmap].any(axis=1)
    if not live2.any(): return _pm_orig(self, type)
    def nbrs(S):
        o = set()
        for x in S:
            o.update(ch[x])
            if par[x] >= 0: o.add(int(par[x]))
        return o - set(S)
    c2 = p2.u[:, 0]
    mode = CAP_ARM.get("mode", "tree")
    if mode in ("tree", "ctx"):
        L = int(np.flatnonzero(live2)[np.argmin(c2[live2])]); S = [L]; x = L
        while len(S) < k and par[x] >= 0: x = int(par[x]); S.append(x)
        while len(S) < k:
            nb = list(nbrs(S))
            if not nb: break
            lv = [y for y in nb if live2[y]]; S.append(min(lv if lv else nb, key=lambda y: c2[y]))
    else:
        S = [int(crng.choice(list(np.flatnonzero(live2))))]
        while len(S) < k:
            nb = sorted(nbrs(S))
            if not nb: break
            S.append(crng.choice(nb))
    nodes = sorted(S); ix = {x: i for i, x in enumerate(nodes)}
    if mode == "ctx":      # full-context scores, pick restricted to the tree set (separates input from pick set)
        t = pt(); o = model_inference([p2], self.model, device_ids=[-1])[0]; A["inf_cpu"] += pt() - t
        J = np.zeros(legal.shape); J[vmap] = o[:n2, None] * o[n2:].reshape(n2, p2.s)
        sel = np.zeros(legal.shape[0], dtype=bool); sel[vmap[nodes]] = True; J[~sel] = 0.; J *= legal
        if J.max() <= 0: A["cap_pass"] = A.get("cap_pass", 0) + 1; return _pm_orig(self, type)
        A["capped"] = A.get("capped", 0) + 1
        a, m = np.unravel_index(np.argmax(J), J.shape); la = sum(int(s_.n[0]) for s_ in h[:-1])
        return (la, la + int(a), int(m))
    keep = [j for j in range(p2.e.shape[0]) if int(p2.e[j, 0]) in ix and int(p2.e[j, 1]) in ix]
    e = p2.e[keep].copy(); e[:, 0] = [ix[int(x)] for x in e[:, 0]]; e[:, 1] = [ix[int(x)] for x in e[:, 1]]
    l = int(np.asarray(p2.l).reshape(-1)[0]); vd = p2.v_dim
    smp = Sample(n=np.array([len(nodes)], dtype=p2.n.dtype), m=np.array([e.shape[0]], dtype=p2.m.dtype), l=np.array([l]), s=p2.s,
                 u_dim=p2.u_dim, v_dim=vd, u=p2.u[nodes].copy(), v=p2.v.reshape(n2, l, vd)[nodes].reshape(-1, vd).copy(), e=e,
                 i_ptr=None, n_arr=None, g_dst=None, m_bst=None, t=None)
    t = pt(); o = model_inference([smp], self.model, device_ids=[-1])[0]; A["inf_cpu"] += pt() - t
    kk = len(nodes); rows = vmap[nodes]
    J = np.zeros(legal.shape); J[rows] = o[:kk, None] * o[kk:].reshape(kk, p2.s); J *= legal
    if J.max() <= 0: A["cap_pass"] = A.get("cap_pass", 0) + 1; return _pm_orig(self, type)
    A["capped"] = A.get("capped", 0) + 1
    a, m = np.unravel_index(np.argmax(J), J.shape)
    la = sum(int(s_.n[0]) for s_ in h[:-1])
    return (la, la + int(a), int(m))
if CAP_ARM:
    _pm_orig = _pm
    _pm = lambda self, type="PSG3": cap_predict(self, type)
if ARM.get("lownode"):
    _pm_orig = _pm
    _pm = lambda self, type="PSG3": predictMoveLow(self, type)
if ARM.get("never"):
    HyperHeuristic.predictMove = lambda self, type="PSG3": lowestNodeRandomMove(self)

# count the solver's own moves per basin (apply_move from the move branch)
_am2 = PV.VRPAdapter.apply_move
def am2(self, move_id, solution):
    if ctx["where"] == "solver" and basins: basins[-1]["moves"] += 1
    return _am2(self, move_id, solution)
PV.VRPAdapter.apply_move = am2

FORK = ARM.get("fork")
forks = []; nbeam = [0]
from beamHH import partial_beam_search_vrp, list_routes as _lr
def cand_beam(B, pa, t, n_routes, uniform):
    """constrained_partial_beam_search_vrp (beamHH.py) with the number of mutated routes and the route density as
    parameters. Returns (distance, t_new, routes_mutable, customers in them, flip density of the chosen routes)."""
    t = t[: 0 if not (t != B.depot).sum() else 2 + np.arange(t.size, dtype=t.dtype)[(t != B.depot)].max()]
    mask_dag = np.concatenate((np.zeros(shape=(1,), dtype=bool), (t[:-1] == B.depot) & (t[1:] == B.depot)), axis=0)
    dag_indx = np.empty(shape=(B.nNodes,), dtype=t.dtype)
    dag_indx[t] = np.cumsum(mask_dag, dtype=t.dtype)[:]; dag_indx[B.depot] = mask_dag.sum()
    ex = np.arange(B.nNodes, dtype=t.dtype)[(np.arange(B.nNodes, dtype=t.dtype) != B.depot)]
    pdag = np.zeros(shape=(1 + dag_indx.max(), 1 + dag_indx.max()), dtype=np.float64)
    a = np.zeros(shape=pa.shape, dtype=bool); a[t[:-1], t[1:]] = True
    np.add.at(pdag, (np.repeat(dag_indx[np.newaxis, ex], B.nNodes - 1, axis=0), np.repeat(dag_indx[ex, np.newaxis], B.nNodes - 1, axis=1)),
              np.abs(a[ex, :][:, ex].astype(pa.dtype) - pa[ex, :][:, ex]))
    rs = np.zeros(shape=(1 + dag_indx.max(),), dtype=np.int64); np.add.at(rs, (dag_indx[t])[t != B.depot], 1.)
    p = (pdag.sum(axis=1) - np.diag(pdag)) / (rs * (rs.sum() - rs)); p *= 1. / p.sum()
    pu = np.full(rs.size, 1.0 / rs.size)
    k = min(n_routes, rs.size)
    rm = np.random.choice(np.arange(rs.size, dtype=t.dtype), size=k, replace=False, p=pu if uniform else p)
    tn = partial_beam_search_vrp(rm, B.beam_width, B.depot, B.nNodes, B.capacity, B.times_matrix, B.demands, B.time_windows, B.service_times, t, pa)
    info = (int(rs[rm].sum()), float(p[rm].sum()))
    if not tn.size: return (float("inf"), None) + info
    d = B.times_matrix[tn[:, :-1], tn[:, 1:]].sum(axis=1); i = int(np.argmin(d))
    return (float(d[i]), tn[i]) + info

def replay_from(self, sol, stall=11, cap=96):
    """The round-6 'never' replay from a given landing (uncharged, not stored). Returns (min key, min solution, moves)."""
    rr = random.Random(hash((SEED, nbeam[0])) & 0xffffffff)
    sols = [sol]; keys = [self.searchKey(sol)]; tried = [set()]; dead = [False]; bi = 0; fails = 0; moves = 0
    while fails < stall and len(sols) < cap:
        live = [i for i in range(len(sols)) if not dead[i] and len(tried[i]) < self.adapter.n_moves]
        if not live: break
        i = min(live, key=lambda j: keys[j])
        m = rr.choice([x for x in range(self.adapter.n_moves) if x not in tried[i]]); tried[i].add(m)
        s2 = self.adapter.new_solution(self.rand); self.adapter.copy_into(s2, sols[i]); self.adapter.set_rng(s2, rr)
        _am(self.adapter, m, s2); k = self.searchKey(s2); moves += 1
        sols.append(s2); keys.append(k); tried.append(set()); dead.append(k >= keys[i])
        if k < keys[bi]: bi = len(sols) - 1; fails = 0
        else: fails += 1
    return keys[bi], sols[bi], moves

_pb = PV.VRPHeatmapModule.predictBeam
def predictBeam_fork(self, history, t):
    nbeam[0] += 1
    loop = BUDGET - (t_start[0] or 0.0); late = t_start[0] is not None and charged() - t_start[0] > FORK.get("late", 0.5) * loop
    if not (late and nbeam[0] % FORK.get("every", 1) == 0):
        return _pb(self, history, t)
    tu = pt(); g = gens(); ctx["where"] = "probe"
    from inferance import E2E_heatmap_function
    th0 = pt()
    active = self.beamReadsActiveBasin(); data = history.sample(1 if active else None)
    (_, heatmaps) = E2E_heatmap_function(data, model=self.E2E_model, device_ids=[self.device_id])
    sol_id = np.argmin(history.get_cost(len(history) - 1))
    pa = heatmaps([int(data.n[:-1].sum() + sol_id)])[0].reshape(history.NUMBER_NODES, history.NUMBER_NODES)
    del heatmaps, data
    hm_ms = 1000 * (pt() - th0)
    inc_h = canon_t(alg.bestRoute); inc = run_best[0]
    rec = {"nbeam": nbeam[0], "frac": round((charged() - t_start[0]) / loop, 4), "inc": inc, "hm_ms": hm_ms, "cands": {}}
    specs = [("c3_%d" % j, 3, False, j) for j in range(4)] + [("c2", 2, False, 10)] + [("u3_%d" % j, 3, True, 20 + j) for j in range(4)]
    for name, nr, uni, j in specs:
        set_gens(g)
        if j: np.random.seed((1000003 * SEED + 7919 * nbeam[0] + j) & 0xffffffff)
        tb = pt(); (d, tn, ncust, dens) = cand_beam(self.beam, pa, t, nr, uni); bms = 1000 * (pt() - tb)
        c = {"dist": d, "ncust": ncust, "dens": dens, "beam_ms": bms, "feas": tn is not None}
        if tn is not None:
            sol = alg.adapter.decode(tn, alg.adapter.new_solution(alg.rand)); k = alg.searchKey(sol)
            hl = canon_sol(sol)
            mk, ms_, mv = replay_from(alg, sol)
            hm = canon_sol(ms_)
            c.update({"key": float(k), "min": float(mk), "moves": mv, "nb": bool(min(k, mk) < inc - 1e-9),
                      "ret": hm == inc_h, "min_rep": hm in seen["min"], "land_rep": hl in seen["land"] or hl in seen["min"]})
        rec["cands"][name] = c
    set_gens(g); ctx["where"] = "solver"
    A["uncharged"] += pt() - tu
    r = _pb(self, history, t)
    if r is not None:
        rec["solver_key"] = float(alg.searchKey(r))
    forks.append(rec)
    return r
if FORK: PV.VRPHeatmapModule.predictBeam = predictBeam_fork

MIN4 = ARM.get("min4"); m4 = {"jumps": 0, "fell": 0, "pick_first": 0, "extra_beam_s": 0.0}
def predictBeam_min4(self, history, t):
    nbeam[0] += 1
    t0 = pt(); g = gens(); ctx["where"] = "probe"
    from inferance import E2E_heatmap_function
    active = self.beamReadsActiveBasin(); data = history.sample(1 if active else None)
    (_, heatmaps) = E2E_heatmap_function(data, model=self.E2E_model, device_ids=[self.device_id])
    sol_id = np.argmin(history.get_cost(len(history) - 1))
    pa = heatmaps([int(data.n[:-1].sum() + sol_id)])[0].reshape(history.NUMBER_NODES, history.NUMBER_NODES)
    del heatmaps, data
    th = pt() - t0; tb0 = 0.0; tbx = 0.0; best = None
    for j in range(MIN4.get("k", 4)):
        set_gens(g)
        if j: np.random.seed((1000003 * SEED + 7919 * nbeam[0] + j) & 0xffffffff)
        tb = pt(); (d, tn, ncust, dens) = cand_beam(self.beam, pa, t, 3, False); dt = pt() - tb
        if j == 0: tb0 = dt
        else: tbx += dt
        if tn is None: continue
        sol = alg.adapter.decode(tn, alg.adapter.new_solution(alg.rand))
        mk, _, _ = replay_from(alg, sol)
        if best is None or mk < best[0]: best = (mk, j, tn)
    set_gens(g); np.random.random()          # move the beam generator on, as one beam draw would
    ctx["where"] = "solver"; m4["jumps"] += 1; m4["extra_beam_s"] += tbx
    T = pt() - t0
    unch = T - th - tb0 - (tbx if MIN4.get("beams_charged") else 0.0)
    A["uncharged"] += unch - MIN4.get("charge_ms", 0.0) / 1000.0
    if best is None:
        m4["fell"] += 1; return None
    m4["pick_first"] += int(best[1] == 0)
    self.beam.solution.routes = list_routes_(best[2]); self.beam.solution.updateSolution()
    return self.beam.solution
from beamHH import list_routes as list_routes_
if MIN4: PV.VRPHeatmapModule.predictBeam = predictBeam_min4

def predictBeam_rand(self, history, t):
    """Round 11: beam without the heat map (uniform route choice, flat map); "eq" computes the row anyway."""
    if RAND == "eq":
        from inferance import E2E_heatmap_function
        active = self.beamReadsActiveBasin(); data = history.sample(1 if active else None)
        (_, heatmaps) = E2E_heatmap_function(data, model=self.E2E_model, device_ids=[self.device_id])
        sol_id = np.argmin(history.get_cost(len(history) - 1))
        heatmaps([int(data.n[:-1].sum() + sol_id)]); del heatmaps, data
    pa = np.full((history.NUMBER_NODES, history.NUMBER_NODES), 0.5)
    R11["rand_beams"] += 1
    (d, tn, _, _) = cand_beam(self.beam, pa, t, 3, True)
    if tn is None: R11["rand_fail"] += 1; return None
    self.beam.solution.routes = list_routes_(tn); self.beam.solution.updateSolution()
    return self.beam.solution
if RAND: PV.VRPHeatmapModule.predictBeam = predictBeam_rand

class Tr(HyperHeuristic):
    def stoppingCriteriaMet(self):
        if CAP: return self.iter >= CAP
        return charged() >= BUDGET

alg = Tr(inst, problem_type=PT, model=model, modelE2E=model_e2e, device_id=-1, verbose=False)
for k_, v_ in ARM.get("opts", {}).items():
    tgt = alg if hasattr(alg, k_) else alg.module
    assert hasattr(tgt, k_), k_
    setattr(tgt, k_, v_)
alg.setDelta(0.025); alg.setTimeLimit(float("inf")); alg.setIterLimit(sys.maxsize); alg.setSeed(SEED); alg.setOutput(False)
_ip = HyperHeuristic.intialPhase
t_start = [None]
def ip(self, cur):
    r = _ip(self, cur); t_start[0] = charged(); return r
HyperHeuristic.intialPhase = ip
alg.solve(verbose=False)
if basins: basins[-1]["end_cpu"] = round(charged(), 4)
best = alg.adapter.decode(alg.bestRoute, alg.adapter.new_solution(alg.rand))
rec = {"inst": INST, "type": PT, "seed": SEED, "budget": BUDGET, "arm": ARM, "iters": alg.iter,
       "best_key": float(alg.bestValue), "cost": float(alg.adapter.cost(best)), "feasible": bool(alg.adapter.is_feasible(best)),
       "cpu_total": pt(), "charged": charged(), "t_loop": t_start[0], "acct": A,
       "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10),
       "B": bstate if BB is not None else None, "r11": R11,
       "decisions": decisions if CAP else None, "forks": forks, "min4": m4, "imp": imp, "basins": basins, "calls": calls}
json.dump(rec, open(OUT + ".tmp", "w")); os.replace(OUT + ".tmp", OUT)   # atomic: a killed run leaves no output
print(os.path.basename(OUT), alg.iter, len(basins), round(rec["cost"], 2), rec["feasible"])
