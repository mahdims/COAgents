"""Checks for the 2D bin packing tools (problems/binpacking).

Run from the repository root: python tests/test_binpacking.py

- every lower bound is at most the optimum over bottom-left-fill solutions,
  found by brute force on small random instances of every class shape;
- every constructive solution is a valid layout and re-decodes to itself;
- the decoder fills holes: an item goes into a gap below the current top.
"""
import functools
import itertools
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from problems.binpacking.instance import BPPInstance, generate_class
from problems.binpacking.bounds import lower_bound
from problems.binpacking.constructive import multistart
from problems.binpacking.decoder import check_layout, decode_bin, redecode


def partitions(items) :
    if not items :
        yield []
        return
    (first, rest) = (items[0], items[1:])
    for p in partitions(rest) :
        for i in range(len(p)) :
            yield p[:i] + [[first] + p[i]] + p[i + 1:]
        yield [[first]] + p


def blf_optimum(inst) -> int :
    """Fewest bins over all partitions and orders, with bottom-left fill (>= the true optimum)."""
    @functools.lru_cache(maxsize=None)
    def fits(block) :
        return any(decode_bin(inst, list(o))[0] for o in itertools.permutations(block))
    best = inst.n
    for p in partitions(list(range(inst.n))) :
        if len(p) < best and all(fits(tuple(sorted(b))) for b in p) : best = len(p)
    return best


def test_bounds_brute_force() :
    rng = np.random.default_rng(1)
    shapes = [(10, 10, 10), (35, 40, 40), (100, 100, 100)]
    checked = tight = 0
    for trial in range(300) :
        n = int(rng.integers(3, 8))
        if trial % 2 == 0 :
            inst = generate_class(int(rng.integers(1, 11)), n, 1000 + trial)
        else :
            (side, W, H) = shapes[trial % 3]
            inst = BPPInstance(rng.integers(side // 3, side + 1, n), rng.integers(side // 3, side + 1, n), W, H)
        (lb, who, vals) = lower_bound(inst)
        opt = blf_optimum(inst)
        assert lb <= opt , (inst.w, inst.h, inst.W, inst.H, vals, opt)
        checked += 1 ; tight += lb == opt
    print(f"bounds: {checked} instances, bound equals the brute-force optimum on {tight}")


def test_constructive_valid() :
    for cls in range(1, 11) :
        inst = generate_class(cls, 200, 7 + cls)
        r = multistart(inst, 30, seed=cls)
        check_layout(inst, r["best"].bin_of, r["best"].xs, r["best"].ys)
        assert redecode(inst, r["best"])
        assert lower_bound(inst)[0] <= r["bins"]
    print("constructive: valid and re-decodable on all classes")


def test_fills_holes() :
    # 10 x 10 bin: a 6 x 4 at the floor, a 4 x 10 beside it, a 6 x 2 on top of the first
    # leaves a 6 x 4 hole at y = 6 below nothing; a 6 x 4 item must land at (0, 6)
    inst = BPPInstance([6, 4, 6, 6], [4, 10, 2, 4], 10, 10)
    (ok, xs, ys) = decode_bin(inst, [0, 1, 2, 3])
    assert ok and (xs[3], ys[3]) == (0, 6) , (xs, ys)
    # 3 x 8 at (0,0), 3 x 2 at (3,0), 7 x 3 at (3,2): a 3 x 5 cannot go to (6,0)
    # (it would cut the 7 x 3), so it lands on top of the 7 x 3 at (3,5)
    inst = BPPInstance([3, 3, 7, 3], [8, 2, 3, 5], 10, 10)
    (ok, xs, ys) = decode_bin(inst, [0, 1, 2, 3])
    assert ok and (xs[2], ys[2], xs[3], ys[3]) == (3, 2, 3, 5) , (xs, ys)
    print("decoder: fills holes, lowest then leftmost")


def test_moves_keep_feasibility() :
    import random
    from problems.binpacking.adapter import BinPackingAdapter
    for (cls, n) in ((3, 100), (5, 200), (7, 100), (10, 100)) :
        for key in ("sqfill", "minfill") :
            ad = BinPackingAdapter(generate_class(cls, n, 99 + cls), key)
            sol = ad.initial_solution() ; rng = random.Random(cls)
            for step in range(60) :
                k0 = ad.search_key(sol)
                if step % 15 == 14 : sol = ad.kick(sol, rng)
                else :
                    ad.apply_move(step % ad.n_moves, sol, rng)
                    assert ad.search_key(sol) <= k0 + 1e-12 , "a move made the key worse"
                assert ad.is_feasible(sol)
    print("moves: feasible after every move and kick; no move worsens the key")


if __name__ == "__main__" :
    test_moves_keep_feasibility()
    test_fills_holes()
    test_constructive_valid()
    test_bounds_brute_force()
