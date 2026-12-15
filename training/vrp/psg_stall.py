"""Routing states at stalls of the stall-regime solver (plan cards M6a and M8, CVRP experiment).

The solver runs as the H0(a) one-sweep oracle arm (descend3 after jumps, decisions only at
stalls, lookahead kept off the clock), so the states are those a good branch-value head would
meet. Before a sampled decision the active basin is copied; after the run each copy is labelled
with training/core/rollout.py (key after move + one sweep), source "sweep_end", on the K
lowest-key solutions the oracle compares, with label rule "stall" (best of all changed moves).
"""
import contextlib
import io
import random
import typing

import numpy as np

from training.core import rollout


def connect(parent: np.ndarray, nodes: typing.Sequence[int]) -> typing.Set[int]:
    """The nodes (what the oracle compares) plus the tree paths joining them through their common
    ancestor, so training sub-graphs inside the labelled set stay connected."""
    def up(i):
        out = [i]
        while parent[out[-1]] >= 0:
            out.append(int(parent[out[-1]]))
        return out
    paths = [up(i) for i in nodes]
    common = set(paths[0]).intersection(*map(set, paths[1:]))
    top = next(i for i in paths[0] if i in common)      # deepest common ancestor
    out = set()
    for p in paths:
        out.update(p[: p.index(top) + 1])
    return out


def stall_states(inst, problem: str, seed: int, model, model_e2e, seconds: float, per_run: int = 8,
                 every: int = 6, expand: int = 3, candidates: int = 4) -> typing.List[typing.Any]:
    from HyperHeuristic import HyperHeuristic
    from training.vrp.rollout_adapter import RolloutVRPAdapter

    ad = RolloutVRPAdapter(inst, problem)
    alg = HyperHeuristic(inst, problem_type=problem, model=model, modelE2E=model_e2e, device_id=-1,
                         verbose=False, adapter=ad)
    alg.setTimeLimit(seconds) ; alg.setIterLimit(10 ** 9) ; alg.setSeed(seed) ; alg.setOutput(False)
    alg.descendRootSweeps = 3
    alg.stallPolicy, alg.stallFree, alg.stallCandidates = "oracle_sweep", True, candidates
    alg.stallWallLimit = 30 * seconds
    rng = random.Random(seed)
    taken: typing.List[typing.Tuple[float, int, np.ndarray, np.ndarray, list]] = []
    count = [0]

    def snapshot(keys):
        count[0] += 1
        if count[0] % every or len(taken) >= 4 * per_run:
            return
        h = alg.history
        b = len(h) - 1
        n = int(h[b].n[0])
        parent = np.full(n, -1, np.int64)
        move = np.full(n, ad.n_moves, np.int64)
        e = np.asarray(h[b].e)
        if e.size:
            parent[e[:, 1]] = e[:, 0]
            move[e[:, 1]] = e[:, 2]
        sols = [h.get_solution(b, i, ad.new_solution(random.Random(seed))) for i in range(n)]
        taken.append((float(alg.bestValue), int(alg.iter), parent, move, sols))

    alg.stallSnapshot = snapshot
    with contextlib.redirect_stdout(io.StringIO()):
        alg.solve(verbose=False)
    if len(taken) > per_run:
        taken = [taken[i] for i in sorted(rng.sample(range(len(taken)), per_run))]
    ro = rollout.Rollout(ad)
    graphs = []
    for run_pos, (incumbent, position, parent, move, sols) in enumerate(taken):
        st = rollout.State("sweep_end", incumbent, 0, position, parent, move, sols)
        keys = np.array([ro.key(x) for x in sols])
        cand = connect(parent, [int(i) for i in np.argsort(keys, kind="stable")[:candidates]])
        graphs.append(rollout.label_state(ro, st, rng, chosen=cand, label_rule="stall"))
    return graphs
