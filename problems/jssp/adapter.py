"""Job shop adapter and a trivial jump module, for running the core on a
non-routing problem (E2 in docs/ideas/jssp-integration-design.md).

Elements are operations (n * m per solution). The stored code is the machine
sequences, flattened. Features follow section 4.2 of the design, in a reduced
first form.
"""
import math
import typing

import numpy as np

from datastructures import Sample
from problems.base import ProblemAdapter, ProblemModule
from problems.jssp.instance import JSSPInstance
from problems.jssp.schedule import Schedule, giffler_thompson_mwkr
from problems.jssp.moves import MOVES, n1_candidates


class JSSPAdapter(ProblemAdapter) :
    UI_DIM = 8
    UP_DIM = 8
    VI_DIM = 8
    VP_DIM = 16

    def __init__(self, instance : JSSPInstance) -> None :
        self.instance    = instance
        self.n_moves     = len(MOVES)
        (self.ui_dim, self.up_dim, self.vi_dim, self.vp_dim) = (self.UI_DIM, self.UP_DIM, self.VI_DIM, self.VP_DIM)
        self.n_elements  = instance.n * instance.m
        self.code_length = instance.n * instance.m
        self._rng = None

    # Solutions
    def new_solution(self, rng = None) -> Schedule :
        if rng is not None : self._rng = rng
        return Schedule(self.instance)

    def set_rng(self, solution : Schedule, rng) -> None :
        self._rng = rng

    def copy_into(self, target : Schedule, source : Schedule) -> None :
        target.copy_from(source)

    def initial_solution(self, solution : Schedule) -> None :
        solution.sequence[:] = giffler_thompson_mwkr(self.instance)
        if not solution.evaluate() :
            raise RuntimeError("dispatching rule produced a cyclic schedule")

    def warm_start(self, current : Schedule, seed : int, iterations : int) :
        # A short chain of moves from current, drawn with a generator seeded from seed
        import random
        rng = random.Random(seed)
        chain = [] ; work = current.copy() ; best = current.copy()
        for _ in range(iterations) :
            move_id = rng.randrange(self.n_moves)
            MOVES[move_id](work, rng)
            chain.append((move_id, work.copy()))
            if work.makespan < best.makespan : best = work.copy()
        return (best, chain)

    def apply_move(self, move_id : int, solution : Schedule) -> None :
        if solution.makespan is None : solution.evaluate()
        MOVES[move_id](solution, self._rng)

    def cost(self, solution : Schedule) -> float :
        return float(solution.makespan)

    def is_feasible(self, solution : Schedule) -> bool :
        trial = solution.copy()
        ok = trial.evaluate()
        jobs_ok = all(sorted(row.tolist()) == list(range(self.instance.n)) for row in solution.sequence)
        return ok and jobs_ok

    def search_key(self, solution : Schedule) -> float :
        # Makespan, with the share of critical operations as a tie-break inside a plateau
        return float(solution.makespan) + 0.5 * float(solution.critical_flags().mean())

    def embed(self, solution : Schedule) -> Sample :
        inst = self.instance ; (n, m) = (inst.n, inst.m) ; N = n * m
        p = inst.times.ravel().astype(np.float32)
        mk = float(solution.makespan)
        critical = solution.critical_flags()
        block_start = np.zeros(N, dtype=np.float32) ; block_end = np.zeros(N, dtype=np.float32)
        for block in solution.critical_blocks() :
            if len(block) < 2 : continue
            (i0, r0) = block[0] ; (i1, r1) = block[-1]
            block_start[solution._op_of[i0, r0]] = 1. ; block_end[solution._op_of[i1, r1]] = 1.
        # Global features; u[0, 0] is the search key
        u = np.zeros((1, self.ui_dim + self.up_dim), dtype=np.float32)
        u[0, 0] = self.search_key(solution)
        u[0, 1] = float(n)
        u[0, 2] = float(m)
        u[0, 3] = mk / float(inst.lower_bound)
        u[0, 4 : 7] = 0.  # neighbourhood statistics, filled within the graph as on VRP
        u[0, 7] = 1.
        u[0, self.ui_dim :] = 1.
        # Per-operation features
        v = np.zeros((N, self.vi_dim + self.vp_dim), dtype=np.float32)
        v[:, 0] = p / float(p.max())
        v[:, 1] = (np.arange(N) % m) / float(max(m - 1, 1))
        v[:, 2] = solution.head / mk
        v[:, 3] = solution.tail / mk
        v[:, 4] = (mk - solution.head - solution.tail - p) / mk
        v[:, 5] = critical
        v[:, 6] = block_start
        v[:, 7] = block_end
        # Positional part: sinusoidal codes of the start time and of the rank on the machine
        rank = np.empty(N, dtype=np.float32)
        rank[solution._op_of.ravel()] = np.tile(np.arange(n, dtype=np.float32), m)
        half = self.vp_dim // 2 ; freq = np.exp(-math.log(1e4) * np.arange(half // 2) / max(half // 2, 1)).astype(np.float32)
        for (col, x) in ((0, solution.head / mk * 100.), (half, rank)) :
            angles = np.outer(x, freq)
            v[:, self.vi_dim + col : self.vi_dim + col + half // 2] = np.sin(angles)
            v[:, self.vi_dim + col + half // 2 : self.vi_dim + col + half] = np.cos(angles)
        return Sample(n=np.ones(shape=(1,), dtype=np.int64),
                      m=np.zeros(shape=(1,), dtype=np.int64),
                      s=self.n_moves,
                      l=N,
                      u_dim=self.ui_dim + self.up_dim,
                      v_dim=self.vi_dim + self.vp_dim,
                      u=u, v=v,
                      e=np.zeros(shape=(0, 3), dtype=np.int64),
                      i_ptr=None, n_arr=None, g_dst=None, m_bst=None,
                      t=solution.sequence.ravel().astype(np.int32).copy())

    def decode(self, code, solution : Schedule, item_id : typing.Optional[ int ] = None) -> Schedule :
        solution.sequence[:] = np.asarray(code, dtype=np.int32).reshape(self.instance.m, self.instance.n)
        if not solution.evaluate() :
            raise ValueError("stored code decodes to a cyclic schedule")
        return solution


class JSSPKickModule(ProblemModule) :
    """Level-zero placeholder jump: perturb the best solution with random critical
    swaps, then descend. The SLIM and L2D proposers of section 5 replace it."""

    def __init__(self, adapter : JSSPAdapter, swaps : int = 12) -> None :
        self.adapter = adapter ; self.swaps = swaps

    def jump(self, history, best_code, iteration : int, n_jumps : int, rng) :
        sol = self.adapter.decode(best_code, self.adapter.new_solution())
        for _ in range(self.swaps) :
            pairs = n1_candidates(sol.critical_blocks())
            if not pairs : break
            (machine, rank) = pairs[rng.randrange(len(pairs))]
            sol.swap(machine, rank)
        return (sol, "jump")
