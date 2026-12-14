"""Job shop jump modules (ProblemModule)."""
import typing

import numpy as np

from problems.base import ProblemModule
from problems.jssp.moves import n1_candidates


class JSSPKickModule(ProblemModule) :
    """Level-zero placeholder jump: perturb the best solution with random critical
    swaps, then descend. The SLIM and L2D proposers of section 5 replace it."""

    def __init__(self, adapter : "JSSPAdapter", swaps : int = 12) -> None :
        self.adapter = adapter ; self.swaps = swaps

    def jump(self, history, best_code, iteration : int, n_jumps : int, rng) :
        sol = self.adapter.decode(best_code, self.adapter.new_solution())
        for _ in range(self.swaps) :
            pairs = n1_candidates(sol.critical_blocks())
            if not pairs : break
            (machine, rank) = pairs[rng.randrange(len(pairs))]
            sol.swap(machine, rank)
        return (sol, "jump")


def order_distance(a : np.ndarray, b : np.ndarray) -> float :
    """Share of same-machine job pairs that two schedules order differently (0 to 1)."""
    (m, n) = a.shape
    if n < 2 : return 0.
    pos_a = np.empty((m, n), dtype=np.int64) ; pos_b = np.empty((m, n), dtype=np.int64)
    rows = np.arange(m)[:, None]
    pos_a[rows, a] = np.arange(n) ; pos_b[rows, b] = np.arange(n)
    before_a = pos_a[:, :, None] < pos_a[:, None, :] ; before_b = pos_b[:, :, None] < pos_b[:, None, :]
    return float((before_a != before_b).sum()) / float(m * n * (n - 1))


class SLIMJumpModule(ProblemModule) :
    """Level 0 jump of design section 5: the frozen SLIM network proposes k
    schedules, and the most diverse one close to the best proposal is kept.

    Anchored proposals keep the best solution's schedule up to a random time
    (all operations that start before it) and let SLIM sample the rest. The
    first jump samples whole schedules. Diversity is the order distance to the
    best solution of each basin in the history (or to the best solution alone
    when there is no history).
    """

    def __init__(self, adapter : "JSSPAdapter", k : int = 16, tolerance : float = 0.05,
                 anchor_range : typing.Tuple[ float, float ] = (0.2, 0.8)) -> None :
        from problems.jssp.slim import SLIMGenerator
        self.adapter = adapter ; self.k = k ; self.tolerance = tolerance ; self.anchor_range = anchor_range
        self.generator = SLIMGenerator(adapter.instance)

    def _references(self, history, best_code) -> typing.List[ np.ndarray ] :
        shape = (self.adapter.instance.m, self.adapter.instance.n)
        refs = [np.asarray(best_code).reshape(shape)]
        for b in range(len(history) if history is not None else 0) :
            refs.append(np.asarray(history[b].t[int(np.argmin(history.get_cost(b)))]).reshape(shape))
        return refs

    def jump(self, history, best_code, iteration : int, n_jumps : int, rng) :
        from problems.jssp.slim import dispatch_order
        import torch
        best = self.adapter.decode(best_code, self.adapter.new_solution())
        prefix = ()
        if n_jumps > 0 :
            cut = rng.uniform(*self.anchor_range) * best.makespan
            order = dispatch_order(best)
            prefix = order[: int((best.head < cut).sum())]
        sequences = self.generator.generate(self.k, prefix=prefix, generator=torch.Generator().manual_seed(rng.getrandbits(62)))
        candidates = []
        for seq in sequences :
            sol = self.adapter.new_solution() ; sol.sequence[:] = seq
            if sol.evaluate() : candidates.append(sol)
        lowest = min(c.makespan for c in candidates)
        close = [c for c in candidates if c.makespan <= lowest * (1. + self.tolerance)]
        refs = self._references(history, best_code)
        chosen = max(close, key=lambda c : (sum(order_distance(c.sequence, r) for r in refs), -c.makespan))
        return (chosen, "jump")
