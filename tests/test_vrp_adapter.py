"""Checks of the VRP problem adapter. Run from the repository root:

    python tests/test_vrp_adapter.py

Search-trajectory equivalence with main is checked separately with
scripts/profiling/compare_trajectory.py (see docs/ideas/problem-adapter.md).
"""
import os
import random
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [REPO, os.path.join(REPO, "core"), os.path.join(REPO, "problems", "vrp"), os.path.join(REPO, "problems", "vrp", "heuristics"), os.path.join(REPO, "model")]

import numpy as np

from InstanceReader import InstanceReader
from historyHH import embed_sample, applyHeuristics
from problems.base import ProblemAdapter
from problems.vrp import VRPAdapter


def load(problem_type) :
    data_dir = "dataset/MVMoE_data" if problem_type == "vrptw" else "dataset/NeuOpt_50"
    inst = InstanceReader(os.path.join(REPO, data_dir, "instance_0.txt"))
    inst.setDistanceType(True) ; inst.read() ; inst.BuildPyVRPData()
    return inst


def check(problem_type) :
    inst = load(problem_type)
    adapter = VRPAdapter(inst, problem_type)
    assert isinstance(adapter, ProblemAdapter)
    rng = random.Random(0)

    sol = adapter.new_solution(rng)
    adapter.initial_solution(sol)
    assert adapter.is_feasible(sol)

    # embed is the old embed_sample, and the code it stores decodes to the same solution
    sample = adapter.embed(sol)
    old = embed_sample(sol, problem_type=problem_type)
    assert np.array_equal(sample.u, old.u) and np.array_equal(sample.v, old.v) and np.array_equal(sample.t, old.t)
    assert sample.s == adapter.n_moves and sample.l == adapter.n_elements and sample.t.size == adapter.code_length
    assert sample.u.dtype == np.float32 and sample.u[0, 0] == np.float32(adapter.cost(sol))
    back = adapter.decode(sample.t, adapter.new_solution(rng))
    assert np.array_equal(adapter.embed(back).t, sample.t) and adapter.cost(back) == adapter.cost(sol)

    # apply_move is the old applyHeuristics, move by move
    for move in range(adapter.n_moves) :
        (a, b) = (adapter.new_solution(random.Random(1)), adapter.new_solution(random.Random(1)))
        adapter.copy_into(a, sol) ; adapter.copy_into(b, sol)
        adapter.set_rng(a, random.Random(1)) ; adapter.set_rng(b, random.Random(1))
        adapter.apply_move(move, a) ; applyHeuristics(move, b)
        assert np.array_equal(adapter.embed(a).t, embed_sample(b, problem_type=problem_type).t), f"move {move} differs"
    # The networks build and load their checkpoints with the adapter's sizes
    from inferance import build_load_model, build_load_E2E_model
    for (build, folder) in ((build_load_model, "checkpoints"), (build_load_E2E_model, "checkpointsE2E")) :
        net = build(f"/{problem_type}/{folder}/", sizes=adapter)
        assert (net.ui_dim, net.up_dim, net.vi_dim, net.vp_dim, net.nedge_type) == \
               (adapter.ui_dim, adapter.up_dim, adapter.vi_dim, adapter.vp_dim, adapter.n_moves)
    print(f"{problem_type}: ok")


if __name__ == "__main__" :
    check("cvrp")
    check("vrptw")
