"""Checks of the rollout-label generator (training/core/rollout.py) on the job shop adapter:
reproducible labels, float keys kept through a corpus shard, and the move task's label view.
Run from the repository root:

    python tests/test_rollout.py
"""
import os
import random
import sys
import tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [REPO, os.path.join(REPO, "core"), os.path.join(REPO, "model")]

import numpy as np

from problems.jssp.instance import generate_taillard
from problems.jssp.adapter import JSSPAdapter
from training.core import corpus, rollout, tasks


def basin(ad, steps, seed):
    rng = random.Random(seed)
    s = ad.new_solution(rng)
    ad.initial_solution(s)
    sols, parent, move = [s], [-1], [ad.n_moves]
    for _ in range(steps):
        t = ad.new_solution(rng)
        ad.copy_into(t, sols[-1])
        m = rng.randrange(ad.n_moves)
        ad.apply_move(m, t)
        sols.append(t); parent.append(len(sols) - 2); move.append(m)
    keys = [rollout.Rollout(ad).key(x) for x in sols]
    return rollout.State("sweep_end", min(keys), 0, steps, np.array(parent), np.array(move), sols)


def main():
    ad = JSSPAdapter(generate_taillard(10, 5, 7))
    st = basin(ad, 8, 1)
    g1 = rollout.label_state(rollout.Rollout(ad), st, random.Random(3), expand=3)
    g2 = rollout.label_state(rollout.Rollout(ad), st, random.Random(3), expand=3)
    for k in g1.extra:
        if k != "price":
            a, b = g1.extra[k], g2.extra[k]
            assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), k
    ex = g1.extra["expanded"]
    # connected expansion: the newest, the best-key solution and ancestors
    assert 2 <= ex.sum() <= 4 and ex[-1] and ex[int(np.argmin(g1.dist))]
    assert ex[g1.parent[-1]]          # the newest and its parent form a labelled block
    assert np.isnan(g1.extra["key_after_move"][~ex]).all() and np.isnan(g1.extra["key_after_sweep"][~ex]).all()
    assert (g1.best_move[~ex] == ad.n_moves).all()
    # a move label is a changed move that beats the sweep alone
    for i in np.flatnonzero(g1.best_move < ad.n_moves):
        m = g1.best_move[i]
        assert g1.extra["changed"][i, m] and g1.extra["key_after_descent"][i, m] < g1.extra["key_after_sweep"][i]

    # float keys survive a shard (job shop keys carry a fractional tie-break)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s.h5")
        corpus.write_shard(path, [corpus.InstanceRecord("x", b"x", np.zeros((1, 1), np.int32), [g1], {})], {})
        r = corpus.read_shard(path)[0].graphs[0]
    assert r.kind == "rollout" and r.dist.dtype == np.float64 and np.array_equal(r.dist, g1.dist)
    assert sorted(r.extra) == sorted(g1.extra)

    # label view: one positive rank 0 among expanded nodes, carrying the best move
    rank, best = tasks.rollout_view(r, ad.n_moves)
    assert rank.dtype == np.int64 and (rank[~ex] == rank.max()).all()
    if (best < ad.n_moves).any():
        pos = np.flatnonzero(rank == 0)
        assert ex[pos].all() and (best[pos] < ad.n_moves).all()
    print("rollout: ok")


if __name__ == "__main__":
    main()
