"""Job shop entry for the problem registry (training/registry.py).

Corpus records hold rollout graphs (training/core/rollout.py): a search on the
instance with uniform random node and move choice, the core's stagnation and
basin rules, and the kick jump; states are basin prefixes sampled from it, and a
few solutions of each state are labelled by applying every move, then one descent
sweep over the adapter's descent moves.

Instances come from training/jssp/instances.py. Only the train and heldout seed
ranges may be used here; dev and milestone instances are refused, and so is any
instance equal to a benchmark file.
"""
import random
import time

import numpy as np

from training.core import corpus, rollout
from training.jssp import instances
from training.jssp.adapter import JSSPCorpusAdapter, to_payload
from problems.jssp.adapter import JSSPAdapter
from problems.jssp.jump import JSSPKickModule

PROBLEMS = ("jssp",)
STAGNATION = 12   # the core's stagnation threshold
BASIN_CAP = 96    # the core's basin size cap
GENERATOR_SPLITS = ("train", "heldout")

# Same layers as on routing: the per-element feature embedding and the move table
ADAPTER_PREFIXES = {"moves": ("cyclic_embedding.", "graph_embedding."),
                    "jump": ("cyclic_embedding.", "graph_embedding.")}


def adapter(problem : str) -> JSSPCorpusAdapter :
    return JSSPCorpusAdapter(problem)


def add_gen_args(p) -> None :
    p.add_argument("--n", type=int, default=15, help="jobs")
    p.add_argument("--m", type=int, default=15, help="machines")
    p.add_argument("--run-moves", type=int, default=400, help="moves of the search that states are sampled from")
    p.add_argument("--states", type=int, default=8, help="states labelled per instance")
    p.add_argument("--expand", type=int, default=3, help="solutions labelled per state")


def instance_name(problem : str, a, seed : int) -> str :
    return f"gen_{a.n}x{a.m}_s{seed}"


def search(ad : JSSPAdapter, run_moves : int, rng : random.Random) :
    """Uniform random search with the core's rules (core/HyperHeuristic.py): keys are
    search keys; the stagnation count resets when the current basin's minimum improves;
    a jump landing can become the best solution. Returns the basins, each a list of
    (solution, parent, move) in creation order, the source tag of each basin, and the
    best solution."""
    jump = JSSPKickModule(ad)
    start = ad.new_solution(rng) ; ad.initial_solution(start)
    basins = [[(start, -1, ad.n_moves)]] ; sources = ["warm_start"]
    best = start.copy() ; best_key = basin_min = ad.search_key(start) ; since = 0
    for _ in range(run_moves) :
        if since >= STAGNATION or len(basins[-1]) >= BASIN_CAP :
            (sol, _) = jump.jump(None, best.sequence.ravel(), 0, len(basins), rng)
            basins.append([(sol, -1, ad.n_moves)]) ; sources.append("jump_landing") ; since = 0
            basin_min = ad.search_key(sol)
            if basin_min < best_key : best = sol.copy() ; best_key = basin_min
        basin = basins[-1]
        parent = rng.randrange(len(basin)) ; move = rng.randrange(ad.n_moves)
        sol = basin[parent][0].copy() ; ad.set_rng(sol, rng) ; ad.apply_move(move, sol)
        basin.append((sol, parent, move))
        key = ad.search_key(sol)
        if key < basin_min :
            basin_min = key ; since = 0
            if key < best_key : best = sol.copy() ; best_key = key
        else :
            since += 1
    return basins, sources, best


def make_record(a, cad : JSSPCorpusAdapter, seed : int, name : str, banned=frozenset()) -> corpus.InstanceRecord :
    split = instances.split_of(seed)
    if split not in GENERATOR_SPLITS :
        raise RuntimeError(f"seed {seed} is in the {split} split; training data uses {GENERATOR_SPLITS}")
    inst = instances.generate_taillard(a.n, a.m, seed)
    instances.check_not_benchmark(inst)
    h = instances.instance_hash(inst)
    if h in banned :
        raise RuntimeError(f"instance {name} matches a test instance")
    payload = to_payload(inst)
    ad = cad.instance(payload)
    rng = random.Random(seed) ; t0 = time.time()
    basins, sources, best = search(ad, a.run_moves, rng)
    ro = rollout.Rollout(ad)
    # States: basin prefixes, from basins with at least two solutions, at most one per basin
    candidates = [b for b in range(len(basins)) if len(basins[b]) >= 2]
    chosen = sorted(rng.sample(candidates, min(a.states, len(candidates))))
    graphs = [] ; position = 0 ; starts = np.cumsum([0] + [len(b) for b in basins])
    for b in chosen :
        basin = basins[b]
        keys = np.array([ro.key(s) for (s, _, _) in basin])
        upto = rng.randrange(2, len(basin) + 1)
        prefix = basin[:upto]
        incumbent = float(min(ro.key(s) for bb in basins[: b] for (s, _, _) in bb) if b else keys[:upto].min())
        incumbent = min(incumbent, float(keys[:upto].min()))
        st = rollout.State(source=sources[b], incumbent_key=incumbent, run_id=0, position=int(starts[b]) + upto,
                           parent=np.array([p for (_, p, _) in prefix]), move=np.array([mv for (_, _, mv) in prefix]),
                           solutions=[s for (s, _, _) in prefix])
        final_pos = int(np.argmin(keys))
        graphs.append(rollout.label_state(ro, st, rng, a.expand, float(keys[final_pos]), final_pos))
    refs = cad.encode(best)[None, :]
    meta = {"seed" : seed, "split" : split, "hash" : h, "best" : int(best.makespan), "lower" : int(inst.lower_bound),
            "descent" : rollout.descent_spec(ad), "generator" : rollout.GENERATOR_VERSION,
            "basins" : len(basins), "seconds" : round(time.time() - t0, 1)}
    print(f"{name}: {len(graphs)} states, best {best.makespan} (lower bound {inst.lower_bound}), {meta['seconds']} s", flush=True)
    return corpus.InstanceRecord(name, payload, refs, graphs, meta)


def model_dims(problem : str) -> dict :
    return {"ui_dim" : JSSPAdapter.UI_DIM, "up_dim" : JSSPAdapter.UP_DIM, "vi_dim" : JSSPAdapter.VI_DIM,
            "vp_dim" : JSSPAdapter.VP_DIM, "n_moves" : JSSPCorpusAdapter.n_moves}


def released(kind : str, problem : str) :
    return None   # no released job shop checkpoint
