"""Diagnostic move choices for the stage-0 headroom check H0(a) (docs/ideas/shared-modules-plan.md, 3.3).

Inside a basin the solver normally asks the move network for (solution, move). These policies
replace that choice, for measurement only:

    random_best   a random untried move on the best solution of the active basin (the plan's
                  control arm and M0's random-pick arm)
    oracle_sweep  among the K lowest-key solutions of the active basin and their untried moves,
                  the pair with the lowest key after the move plus one first-improvement sweep
    oracle_full   the same, with the move followed by sweeps until none improves

The oracles' lookahead uses training/core/rollout.py, so a move runs with the seed of
(solution code, move id) both in the lookahead and when the solver applies it. Their CPU time
can be left off the solver's clock ("free") or charged.
"""
import random
import time
import typing

import numpy as np

from training.core import rollout

POLICIES = ("network", "random_best", "oracle_sweep", "oracle_full")


class StallPolicy:
    def __init__(self, adapter, name: str, candidates: int = 4, free: bool = False):
        assert name in POLICIES, name
        self.name, self.k, self.free = name, int(candidates), bool(free)
        self.ro = rollout.Rollout(adapter)
        self.tried: typing.Set[typing.Tuple[int, int]] = set()
        self.free_seconds = 0.0          # lookahead time to take off the solver's clock
        self.lookahead_seconds = 0.0
        self.decisions = 0

    def new_basin(self) -> None:
        self.tried = set()

    def _depth(self, sol, sweeps: int) -> float:
        key = self.ro.key(sol)
        cur = sol
        for _ in range(sweeps):
            end, k = self.ro.descend(cur)
            if cur is not sol:
                self.ro.release(cur)
            if not k < key:
                self.ro.release(end)
                break
            cur, key = end, k
        if cur is not sol:
            self.ro.release(cur)
        return key

    def choose(self, get_solution: typing.Callable[[int], typing.Any], keys: np.ndarray, rng: random.Random
               ) -> typing.Optional[typing.Tuple[int, int, int]]:
        """(basin index, move, seed) or None when every candidate pair has been tried.
        get_solution(i) returns the basin's solution i (decoded on demand)."""
        n_moves = self.ro.n_moves
        order = np.argsort(keys, kind="stable")
        self.decisions += 1
        if self.name == "random_best":
            for i in order:
                untried = [m for m in range(n_moves) if (int(i), m) not in self.tried]
                if untried:
                    m = rng.choice(untried)
                    return int(i), m, None
            return None
        t0 = time.time()               # the solver's clock is wall time
        sweeps = 1 if self.name == "oracle_sweep" else 10 ** 6
        best = None
        for i in order[: self.k]:
            sol = get_solution(int(i))
            code = self.ro.code(sol)
            for m in range(n_moves):
                if (int(i), m) in self.tried:
                    continue
                seed = rollout.move_seed(code, m)
                after = self.ro.copy(sol)
                self.ro.apply(after, m, seed)
                k = self._depth(after, sweeps)
                self.ro.release(after)
                if best is None or k < best[0]:
                    best = (k, int(i), m, seed)
        dt = time.time() - t0
        self.lookahead_seconds += dt
        if self.free:
            self.free_seconds += dt
        return None if best is None else best[1:]
