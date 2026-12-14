"""Routing states for rollout labels that do not depend on the bar solver (plan card M8's
comparison corpus): basins grown from reference-perturbed solutions and from the warm start.

A basin is grown the way the solver descends: from its root, each move of the descent order is
tried in turn and an improving result becomes the next solution of the basin. The state is a
random prefix of that basin; the leave label uses the whole basin.
"""
import random
import typing

import numpy as np

from training.core import rollout
from training.vrp import common, psg_moves

GAPS = (0.001, 0.01, 0.05)
TRIES = 30


def sweep_basin(ro: rollout.Rollout, root, max_len: int = 40, sweeps: int = 3):
    """Root, then each improving move result in descent order, for up to `sweeps` sweeps."""
    sols, parent, move = [ro.copy(root)], [-1], [ro.n_moves]
    keys = [ro.key(root)]
    for _ in range(sweeps):
        improved = False
        for m in ro.descent:
            cur = sols[-1]
            trial = ro.copy(cur)
            ro.apply(trial, m, rollout.move_seed(ro.code(cur), m))
            k = ro.key(trial)
            if k < keys[-1]:
                sols.append(trial); parent.append(len(sols) - 2); move.append(m); keys.append(k)
                improved = True
                if len(sols) >= max_len:
                    return sols, np.array(parent), np.array(move), np.array(keys)
            else:
                ro.release(trial)
        if not improved:
            break
    return sols, np.array(parent), np.array(move), np.array(keys)


def prefix_state(ro, rng: random.Random, source: str, run_id: int, sols, parent, move, keys, expand: int):
    n = int(rng.randint(2, len(sols))) if len(sols) >= 2 else 1
    st = rollout.State(source, float(keys[:n].min()), run_id, n - 1, parent[:n], move[:n], sols[:n])
    return rollout.label_state(ro, st, rng, expand=expand, basin_final_min=float(keys.min()),
                               final_min_position=int(np.argmin(keys)))


def instance_states(inst, ro: rollout.Rollout, ref_routes, rng: random.Random, seed: int,
                    per_gap: int = 2, warm_starts: int = 2, warm_iters: int = 32, expand: int = 3):
    graphs, run_id = [], 0
    ref = common.make_solution(inst, ref_routes, rng)
    ref_arcs = common.arcs(ref_routes)
    for g in GAPS:
        for _ in range(per_gap):
            start = None
            for _ in range(TRIES):          # perturbation lands in the gap band only part of the time
                start = psg_moves.perturb(ref, ref_arcs, g, rng)
                if start is not None:
                    break
            if start is None:
                continue
            graphs.append(prefix_state(ro, rng, "perturbed_reference", run_id, *sweep_basin(ro, start), expand))
            run_id += 1
    ad = ro.adapter
    for w in range(warm_starts):
        cur = ad.new_solution(random.Random(seed + w))
        ad.initial_solution(cur)
        best, chain = ad.warm_start(cur, (seed * 7919 + w) % (2 ** 31), warm_iters)
        sols = [s for _, s in chain] or [best]
        keys = np.array([ro.key(s) for s in sols])
        parent = np.arange(-1, len(sols) - 1)
        move = np.array([ro.n_moves] + [int(m) for m, _ in chain[1:]]) if chain else np.array([ro.n_moves])
        graphs.append(prefix_state(ro, rng, "warm_start", run_id, sols, parent, move, keys, expand))
        run_id += 1
    return graphs
