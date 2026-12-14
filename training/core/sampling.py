"""Problem-agnostic sampling of training sub-graphs from corpus search graphs."""
import typing

import numpy as np

from training.core.corpus import Graph

# Sub-graph size ~ N(MU, SIGMA), as datastructures.PARAM_SUBGRAPH_SAMPLE_MU / SIGMA
SUBGRAPH_MU = 5.0
SUBGRAPH_SIGMA = 2.0
MAX_SUBGRAPHS = 32       # datastructures.VRP_MAX_SUBGRAPHS
MAX_SAMPLE_NODES = 1024  # datastructures.VRP_MAX_SAMPLE_SSIZE


def children_lists(graph: Graph) -> typing.List[typing.List[int]]:
    ch = [[] for _ in range(len(graph))]
    for i, p in enumerate(graph.parent):
        if p >= 0:
            ch[p].append(i)
    return ch


def subgraph_size(rng: np.random.Generator, lo: int = 2, hi: int = 24) -> int:
    return int(np.clip(round(rng.normal(SUBGRAPH_MU, SUBGRAPH_SIGMA)), lo, hi))


def grow_subgraph(children, start: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Connected set grown from `start` along child edges, in creation order."""
    chosen = [start]
    frontier = list(children[start])
    while len(chosen) < size and frontier:
        k = int(rng.integers(len(frontier)))
        node = frontier.pop(k)
        chosen.append(node)
        frontier.extend(children[node])
    return np.sort(np.asarray(chosen, dtype=np.int64))


def local_parents(graph: Graph, nodes: np.ndarray) -> np.ndarray:
    index = {int(n): i for i, n in enumerate(nodes)}
    return np.asarray([index.get(int(graph.parent[n]), -1) if i > 0 else -1 for i, n in enumerate(nodes)],
                      dtype=np.int64)


def labelled_subgraph(dist: np.ndarray, best_move: np.ndarray, children, rng: np.random.Generator, n_moves: int,
                      keep_node_ties: bool = True, tries: int = 20) -> typing.Optional[np.ndarray]:
    """A sub-graph with a usable label, or None.

    The closest nodes (smallest dist) are the positive nodes; at least one of them must
    carry a best-move label, since a block without a positive move makes the loss
    weights divide by zero. With keep_node_ties=False the closest node must be unique.
    """
    starts = np.flatnonzero(np.asarray([len(c) > 0 for c in children]))
    if starts.size == 0:
        return None
    for _ in range(tries):
        nodes = grow_subgraph(children, int(rng.choice(starts)), subgraph_size(rng), rng)
        if len(nodes) < 2:
            continue
        d = dist[nodes]
        pos = nodes[d == d.min()]
        if not keep_node_ties and pos.size > 1:
            continue
        if (best_move[pos] < n_moves).any():
            return nodes
    return None


def chain_segment(graph: Graph, rng: np.random.Generator) -> np.ndarray:
    """A run of consecutive solutions of a chain (jump data)."""
    n = len(graph)
    size = min(n, subgraph_size(rng, lo=2, hi=64))
    start = int(rng.integers(0, n - size + 1))
    return np.arange(start, start + size, dtype=np.int64)


def best_from_outcomes(out_dist: np.ndarray, n_moves: int) -> np.ndarray:
    """Best-move label per node from outcome distances [n, n_moves] (-1 = the move gives
    no improving result): the unique closest improving move, else n_moves (no label)."""
    big = np.iinfo(np.int64).max
    out_dist = np.asarray(out_dist, dtype=np.int64)
    m = np.where(out_dist >= 0, out_dist, big)
    mn = m.min(axis=1, keepdims=True)
    unique = ((m == mn).sum(axis=1) == 1) & (mn[:, 0] < big)
    return np.where(unique, m.argmin(axis=1), n_moves).astype(np.int32)
