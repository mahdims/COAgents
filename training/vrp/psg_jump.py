"""Search graphs and reference sets for the jump model (paper, appendix E).

ALNS runs (`ALNSLocal`, the algorithm of the warm start) from random starts, each
recorded as a chain the way `HyperHeuristic.intialPhase` records the warm start: one
node per ALNS iteration, linked to the previous one, edge type = the improvement
move index of that iteration.
"""
import contextlib
import io
import random
import typing

import numpy as np

from training.core.corpus import Graph
from training.vrp import common, psg_moves
from ALNSLocal import ALNSLocal            # noqa: E402
from historyHH import perturbSolution     # noqa: E402


def alns_chain(inst, start, iters: int, seed: int, ref_routes, problem: str, encode) -> Graph:
    alg = ALNSLocal(inst)
    alg.setSeed(seed)
    alg.setIterLimit(iters)
    alg.setTimeLimit(float("inf"))
    # ALNSLocal keeps a reference to the initial solution and copies every improvement into it,
    # so snapshot the start first; the chain root must be the solution inference actually embeds.
    start_copy = common.copy_solution(start, random.Random(seed))
    alg.setInitalSol(start)
    alg.setOutput(False)
    with contextlib.redirect_stdout(io.StringIO()):
        alg.solve()
    ref_arcs, ref_edges = common.arcs(ref_routes), common.edges(ref_routes)
    metric = 1 if common.default_metric(problem) == "undirected" else 0
    sols = [start_copy] + [list(item[3].values())[0] for item in alg.history]
    moves = [-1] + [int(item[2][2]) for item in alg.history]
    n = len(sols)
    return Graph("jump", np.arange(-1, n - 1), np.asarray(moves),
                 np.asarray([common.distances(s.routes, ref_arcs, ref_edges)[metric] for s in sols]),
                 np.full(n, common.N_MOVES), np.asarray([encode(s) for s in sols], dtype=np.int32))


def random_start(inst, rng: random.Random, np_rng: np.random.Generator):
    sol = common.Solution(inst)
    sol.setRandom(rng)
    sol.savingsMethod()
    if rng.random() < 0.5:
        # perturbSolution draws from the global NumPy generator; seed it from ours
        np.random.seed(int(np_rng.integers(2 ** 31)))
        perturbSolution(sol)
    return sol


def reference_set(inst, ref_routes, rng: random.Random, k_max: int, encode, problem: str, tries: int = 40) -> np.ndarray:
    """s* plus distinct near-optimal neighbours: solutions perturbed to the 0.1 % band
    that the improving walk brings back to within 0.1 % of s*."""
    ref = common.make_solution(inst, ref_routes, rng)
    ref_arcs = common.arcs(ref_routes, inst.depot)
    out, keys = [encode(ref)], {common.routes_key(ref_routes)}
    for _ in range(tries):
        if len(out) >= k_max:
            break
        start = psg_moves.perturb(ref, ref_arcs, 0.001, rng)
        if start is None:
            continue
        g = psg_moves.improve_graph(start, ref_routes, rng, rng.randrange(2 ** 31), problem, encode=encode)
        # lowest-cost node of the walk: the local optimum it ended in
        sol = min((common.make_solution(inst, _routes(c), rng) for c in g.solution), key=lambda s: s.getTotalCost())
        key = common.routes_key(sol.routes)
        if key not in keys and sol.isFeasible() and sol.getTotalCost() <= 1.001 * ref.getTotalCost():
            keys.add(key)
            out.append(encode(sol))
    return np.asarray(out, dtype=np.int32)


def instance_chains(inst, ref_routes, rng: random.Random, np_rng, runs: int, iters: int, encode,
                    problem: str) -> typing.List[Graph]:
    return [alns_chain(inst, random_start(inst, rng, np_rng), iters, rng.randrange(2 ** 31), ref_routes, problem, encode)
            for _ in range(runs)]


def _routes(code):
    from beamHH import list_routes  # noqa: E402
    return list_routes(np.asarray(code))
