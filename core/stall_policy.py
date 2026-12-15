"""Diagnostic move choices for the stage-0 headroom check H0(a) (docs/ideas/shared-modules-plan.md, 3.3).

H0(a) is set in the M3 regime: sweeps descend, and a decision is taken only where a sweep has
stalled. Here every chosen move is followed by one first-improvement sweep (sweep_chain), the
same in every arm, so the arms differ only in the choice of (solution, move):

    random_best   a random untried move on the best solution of the active basin (the plan's
                  control arm and M0's random-pick arm)
    oracle_sweep  among the K lowest-key solutions of the active basin and their untried moves,
                  the pair with the lowest key after the move plus one sweep
    oracle_full   the same, with the move followed by sweeps until none improves (the
                  longer-horizon oracle)
    learned       among the same candidates, the pair with the highest score of a scorer
                  (the solver's move network on the active basin: node x move), card M6a

With gate, an oracle acts only where its best pair is predicted to beat the basin's best key,
and otherwise leaves the basin at once.

Moves run with the seed of (solution code, move id), in the lookahead and in the solver alike
(training/core/rollout.py), so the oracle's prediction is what the solver gets. Lookahead
results are cached per (basin index, move) for the basin's life. Their wall time can be left
off the solver's clock ("free") or charged.
"""
import random
import time
import typing

import numpy as np

from training.core import rollout

POLICIES = ("network", "random_best", "oracle_sweep", "oracle_full", "learned")


class StallPolicy:
    def __init__(self, adapter, name: str, candidates: int = 4, free: bool = False, gate: bool = False):
        assert name in POLICIES, name
        self.name, self.k, self.free = name, int(candidates), bool(free)
        # gate (oracles): act only when the predicted key beats the basin's best; otherwise
        # return None, so the solver leaves the basin at once (separates move choice from leave timing)
        self.gate = bool(gate)
        self.gated = 0
        # realistic stand-ins for a learned head (free oracles): seconds charged per decision
        # (a forward pass), and a uniform pick among the top_k pairs by lookahead key
        self.charge = 0.0
        self.top_k = 1
        self.scorer = None               # learned: callable() -> [basin size, n_moves] scores
        self.snapshot = None             # optional callable(keys) called before each decision
        self.ro = rollout.Rollout(adapter)
        self.tried: typing.Set[typing.Tuple[int, int]] = set()
        self.cache: typing.Dict[typing.Tuple[int, int], typing.Tuple[float, float]] = {}
        self.free_seconds = 0.0          # lookahead time to take off the solver's clock
        self.lookahead_seconds = 0.0
        self.decisions = 0
        self.predicted = None            # (key after move, key after lookahead) of the last choice
        self.mismatches = 0              # solver's key after the move differs from the lookahead's
        self.hits = 0                    # sweep after the move reached the predicted key or better

    def new_basin(self) -> None:
        self.tried = set()
        self.cache = {}

    # ---- moves and sweeps, seeded as in the rollout labels ---------------------
    def apply(self, sol, move: int) -> None:
        """Apply move to sol in place with its rollout seed (code of sol before the move)."""
        self.ro.apply(sol, move, rollout.move_seed(self.ro.code(sol), move))

    def sweep_chain(self, sol) -> typing.List[typing.Tuple[int, typing.Any, float]]:
        """One first-improvement sweep from sol, as rollout.Rollout.descend. Returns the kept
        steps (move, solution, key); the solutions are new objects owned by the caller."""
        steps = []
        cur, cur_key = sol, self.ro.key(sol)
        cur_code = self.ro.code(cur)
        for m in self.ro.descent:
            trial = self.ro.copy(cur)
            self.ro.apply(trial, m, rollout.move_seed(cur_code, m))
            k = self.ro.key(trial)
            if k < cur_key:
                steps.append((m, trial, k))
                cur, cur_key, cur_code = trial, k, self.ro.code(trial)
            else:
                self.ro.release(trial)
        return steps

    def _depth(self, sol, sweeps: int) -> float:
        key = self.ro.key(sol)
        cur = sol
        for _ in range(sweeps):
            end, k = self.ro.descend(cur)
            if cur is not sol:
                self.ro.release(cur)
            if not k < key:
                self.ro.release(end)
                return key
            cur, key = end, k
        if cur is not sol:
            self.ro.release(cur)
        return key

    def _look(self, i: int, sol, code, m: int, sweeps: int) -> typing.Tuple[float, float]:
        if (i, m) not in self.cache:
            after = self.ro.copy(sol)
            self.ro.apply(after, m, rollout.move_seed(code, m))
            k_move = self.ro.key(after)
            self.cache[(i, m)] = (k_move, self._depth(after, sweeps))
            self.ro.release(after)
        return self.cache[(i, m)]

    def choose(self, get_solution: typing.Callable[[int], typing.Any], keys: np.ndarray, rng: random.Random
               ) -> typing.Optional[typing.Tuple[int, int]]:
        """(basin index, move), or None when every candidate pair has been tried.
        get_solution(i) returns the basin's solution i (decoded on demand)."""
        n_moves = self.ro.n_moves
        order = np.argsort(keys, kind="stable")
        self.decisions += 1
        self.predicted = None
        if self.snapshot is not None:
            self.snapshot(keys)
        if self.name == "learned":
            scores = np.asarray(self.scorer(), dtype=np.float64)
            best = None
            for i in order[: self.k]:
                for m in range(n_moves):
                    if (int(i), m) not in self.tried and (best is None or scores[i, m] > best[0]):
                        best = (scores[i, m], int(i), m)
            return None if best is None else best[1:]
        if self.name == "random_best":
            for i in order:
                untried = [m for m in range(n_moves) if (int(i), m) not in self.tried]
                if untried:
                    return int(i), rng.choice(untried)
            return None
        state = np.random.get_state()   # the lookahead reseeds the global generator many times
        t0 = time.time()                # the solver's clock is wall time
        sweeps = 1 if self.name == "oracle_sweep" else 10 ** 6
        best = None
        scored = []
        for i in order[: self.k]:
            i = int(i)
            if all((i, m) in self.tried for m in range(n_moves)):
                continue
            (sol, code) = (None, None)
            for m in range(n_moves):
                if (i, m) in self.tried:
                    continue
                if (i, m) not in self.cache and sol is None:
                    sol = get_solution(i)
                    code = self.ro.code(sol)
                (k_move, k_look) = self._look(i, sol, code, m, sweeps)
                scored.append((k_look, k_move, i, m))
                if best is None or k_look < best[0]:
                    best = (k_look, k_move, i, m)
        dt = time.time() - t0
        np.random.set_state(state)
        self.lookahead_seconds += dt
        if self.free:
            self.free_seconds += dt - self.charge   # may go negative: the charge is paid even on cache hits
        if self.top_k > 1 and scored:
            scored.sort(key=lambda x: x[0])
            best = scored[rng.randrange(min(self.top_k, len(scored)))]
        if best is None:
            return None
        if self.gate and not best[0] < float(np.min(keys)):
            self.gated += 1
            return None
        self.predicted = (best[1], best[0])
        return best[2], best[3]

    def check(self, key_after_move: float, key_after_sweep: float) -> None:
        """Record whether the solver reproduced the lookahead (oracles only)."""
        if self.predicted is None:
            return
        if key_after_move != self.predicted[0]:
            self.mismatches += 1
        if key_after_sweep <= self.predicted[1]:
            self.hits += 1
