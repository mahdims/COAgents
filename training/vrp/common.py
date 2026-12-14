"""Shared VRP helpers: loading instances, building solutions, distances to a reference."""
import os
import random
import sys
import typing

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for sub in ("core", "problems/vrp", "problems/vrp/heuristics", "model", ""):
    p = os.path.join(ROOT, sub)
    if p not in sys.path:
        sys.path.append(p)

from InstanceReader import InstanceReader  # noqa: E402
from VRPSolution import Solution            # noqa: E402

N_MOVES = 19          # local-search moves 0..18 (historyHH.applyHeuristics)
PENALTY_MOVES = 7     # moves 0..6 honour Solution.addPenalizedEdges
# Moves used to perturb: intra-route 2-opt (move 2) is left out because it can cycle
# forever when reference arcs are penalised (reversed arcs are not penalised).
PERTURB_MOVES = (0, 1, 3, 4, 5, 6)


def load_instance(path: str) -> InstanceReader:
    inst = InstanceReader(path)
    inst.setDistanceType(True)
    inst.read()
    inst.BuildPyVRPData()
    return inst


def make_solution(inst, routes: typing.Sequence[typing.Sequence[int]], rng: random.Random) -> Solution:
    sol = Solution(inst)
    sol.setRandom(rng)
    sol.routes = [list(r) for r in routes]
    sol.updateSolution()
    return sol


def copy_solution(sol: Solution, rng: random.Random) -> Solution:
    return make_solution(sol.param, [r for r in sol.routes if len(r) > 2], rng)


def arcs(routes: typing.Iterable[typing.Sequence[int]], depot: int = 0) -> typing.Set[typing.Tuple[int, int]]:
    """Directed arcs of a solution, depot-to-depot pairs excluded."""
    out = set()
    for r in routes:
        if len(r) <= 2:
            continue
        for a, b in zip(r[:-1], r[1:]):
            if a != depot or b != depot:
                out.add((int(a), int(b)))
    return out


def arc_distance(routes, ref_arcs: typing.Set[typing.Tuple[int, int]], depot: int = 0) -> int:
    """Number of reference arcs missing from the solution."""
    return len(ref_arcs - arcs(routes, depot))


def arc_matrix(routes, n_nodes: int, depot: int = 0) -> np.ndarray:
    """Arc matrix [n_nodes, n_nodes] in the encoding of HyperHeuristic.predictJump."""
    m = np.zeros((n_nodes, n_nodes), dtype=bool)
    for (a, b) in arcs(routes, depot):
        m[a, b] = True
    return m


def routes_key(routes) -> typing.Tuple:
    return tuple(sorted(tuple(int(x) for x in r) for r in routes if len(r) > 2))


def edges(routes, depot: int = 0) -> typing.Set[typing.Tuple[int, int]]:
    """Undirected edges (sorted pairs) of a solution, depot-to-depot pairs excluded."""
    return {(min(a, b), max(a, b)) for (a, b) in arcs(routes, depot)}


def distances(routes, ref_arcs, ref_edges, depot: int = 0) -> typing.Tuple[int, int]:
    """(directed, undirected) number of reference arcs / edges missing from the solution."""
    a = arcs(routes, depot)
    e = {(min(x, y), max(x, y)) for (x, y) in a}
    return len(ref_arcs - a), len(ref_edges - e)


def default_metric(problem: str) -> str:
    """CVRP routes can be reversed at no cost, so edges are compared undirected there."""
    return "undirected" if problem == "cvrp" else "directed"
