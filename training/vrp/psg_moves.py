"""Search graphs for the node and move selection model (paper, appendix E).

From a near-optimal reference s*: perturb to a controlled gap with a large penalty on
the arcs of s*, then grow an improving search graph back down with every move
evaluated at each expanded node.
"""
import random
import typing

import numpy as np

from training.core import sampling
from training.core.corpus import Graph
from training.vrp import common
from historyHH import applyHeuristics  # noqa: E402

GAPS = (0.001, 0.01, 0.02, 0.03, 0.04, 0.05, 0.10)
EPS = 1e-9


def gap_band(g: float) -> typing.Tuple[float, float]:
    """Accepted gap range for a target gap g: [g, max(2 g, g + 0.5 %)]."""
    return g, max(2.0 * g, g + 0.005)


def perturb(ref, ref_arcs, target_gap: float, rng: random.Random, max_steps: int = 200):
    """Penalise reference arcs one at a time and apply random penalty-aware moves
    until the true cost is at least (1 + target_gap) cost(s*). Returns the solution
    (feasible, unpenalised) or None if the band was missed."""
    lo, hi = gap_band(target_gap)
    c_ref = ref.getTotalCost()
    cur = common.copy_solution(ref, rng)
    pending = list(ref_arcs)
    rng.shuffle(pending)
    for _ in range(max_steps):
        if pending:
            cur.addPenalizedEdges(pending.pop())
        applyHeuristics(rng.randrange(common.PENALTY_MOVES), cur)
        plain = common.copy_solution(cur, rng)
        if not plain.isFeasible():
            continue
        g = plain.getTotalCost() / c_ref - 1.0
        if g >= lo:
            return plain if g <= hi else None
    return None


def best_move(out_dist: np.ndarray) -> np.ndarray:
    return sampling.best_from_outcomes(out_dist, common.N_MOVES)


def improve_graph(start, ref_routes, rng: random.Random, seed: int, problem: str,
                  max_nodes: int = 400, encode=None) -> Graph:
    """Improving search graph from `start`.

    Every node on the walk is expanded: all moves are applied (each with its own seed,
    derived from `seed`, the node and the move), and each improving, new result becomes
    a child with edge type = move. The walk continues from a random improving child until
    no move improves. Stored per node: directed and undirected distance to s*, and for
    expanded nodes the outcome of every move (distance if improving, else -1, and the
    cost change), so that label variants can be derived later.
    """
    ref_arcs, ref_edges = common.arcs(ref_routes), common.edges(ref_routes)
    nm = common.N_MOVES
    parent, move, codes = [-1], [-1], [encode(start)]
    d0 = common.distances(start.routes, ref_arcs, ref_edges)
    dist_d, dist_u, costs = [d0[0]], [d0[1]], [start.getTotalCost()]
    out_d, out_u, out_c = {}, {}, {}
    seen = {common.routes_key(start.routes)}
    cur_idx, cur = 0, start
    while len(parent) < max_nodes:
        children = []
        od = np.full(nm, -1, np.int32); ou = np.full(nm, -1, np.int32); oc = np.full(nm, np.nan, np.float32)
        for m in range(nm):
            child = common.copy_solution(cur, random.Random(hash((seed, cur_idx, m)) & 0x7FFFFFFF))
            applyHeuristics(m, child)
            oc[m] = child.getTotalCost() - cur.getTotalCost()
            if not child.isFeasible() or oc[m] >= -EPS:
                continue
            dd, du = common.distances(child.routes, ref_arcs, ref_edges)
            od[m], ou[m] = dd, du
            key = common.routes_key(child.routes)
            if key in seen:
                continue
            seen.add(key)
            parent.append(cur_idx); move.append(m); dist_d.append(dd); dist_u.append(du); costs.append(child.getTotalCost())
            codes.append(encode(child))
            children.append((len(parent) - 1, child))
        out_d[cur_idx], out_u[cur_idx], out_c[cur_idx] = od, ou, oc
        if not children:
            break
        cur_idx, cur = children[rng.randrange(len(children))]
    n = len(parent)
    full = lambda d, fill, dt: np.stack([d.get(i, np.full(nm, fill, dt)) for i in range(n)])
    extra = {"dist_directed": np.asarray(dist_d, np.int32), "dist_undirected": np.asarray(dist_u, np.int32),
             "out_dist_directed": full(out_d, -1, np.int32), "out_dist_undirected": full(out_u, -1, np.int32),
             "out_cost_delta": full(out_c, np.nan, np.float32), "cost": np.asarray(costs, np.float64),
             "expanded": np.asarray([i in out_d for i in range(n)])}
    metric = common.default_metric(problem)
    return Graph("moves", np.asarray(parent), np.asarray(move), extra["dist_" + metric],
                 best_move(extra["out_dist_" + metric]), np.asarray(codes, dtype=np.int32), extra)


def instance_graphs(inst, ref_routes, rng: random.Random, repeats: int, encode, problem: str,
                    gaps=GAPS) -> typing.Tuple[typing.List[Graph], typing.Dict[str, typing.Any]]:
    ref = common.make_solution(inst, ref_routes, rng)
    ref_arcs = common.arcs(ref_routes, inst.depot)
    graphs, stats = [], {"perturb_missed": 0, "gaps": []}
    for g in gaps:
        for _ in range(repeats):
            start = None
            for _try in range(30):
                start = perturb(ref, ref_arcs, g, rng)
                if start is not None:
                    break
                stats["perturb_missed"] += 1
            if start is None:
                continue
            stats["gaps"].append(round(start.getTotalCost() / ref.getTotalCost() - 1.0, 5))
            graphs.append(improve_graph(start, ref_routes, rng, rng.randrange(2 ** 31), problem, encode=encode))
    return graphs, stats
