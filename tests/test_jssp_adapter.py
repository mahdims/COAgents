"""Checks of the job shop adapter, and a run of the search core on it with
untrained networks sized by the adapter. Run from the repository root:

    python tests/test_jssp_adapter.py
"""
import os
import random
import sys
import tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [REPO, os.path.join(REPO, "heuristics"), os.path.join(REPO, "model")]

import numpy as np
import torch as th

from problems.base import ProblemAdapter
from problems.jssp.instance import JSSPInstance, generate_taillard, read_taillard, read_orlib
from problems.jssp.schedule import Schedule
from problems.jssp.moves import MOVES, n1_candidates
from problems.jssp.adapter import JSSPAdapter, JSSPKickModule

# ft06 (Fisher and Thompson 1963), optimum 55, in OR-Library format
FT06 = """6 6
2 1 0 3 1 6 3 7 5 3 4 6
1 8 2 5 4 10 5 10 0 10 3 4
2 5 3 4 5 8 0 9 1 1 4 7
1 5 0 5 2 5 3 3 4 8 5 9
2 9 1 3 4 5 5 4 0 3 3 1
1 3 3 3 5 9 0 10 4 4 2 1
"""


def brute_force_makespan(instance : JSSPInstance, sequence : np.ndarray) -> int :
    # Simulate: repeatedly start any operation whose job and machine predecessors are done
    (n, m) = (instance.n, instance.m)
    next_op = [0] * n ; next_rank = [0] * m ; job_done = [0] * n ; mach_done = [0] * m ; scheduled = 0
    while scheduled < n * m :
        progress = False
        for i in range(m) :
            if next_rank[i] == n : continue
            j = int(sequence[i][next_rank[i]])
            if next_op[j] < m and instance.machines[j, next_op[j]] == i :
                end = max(job_done[j], mach_done[i]) + int(instance.times[j, next_op[j]])
                job_done[j] = mach_done[i] = end ; next_op[j] += 1 ; next_rank[i] += 1 ; scheduled += 1 ; progress = True
        assert progress , "cyclic sequence"
    return max(job_done)


def check_instances() :
    with tempfile.TemporaryDirectory() as d :
        path = os.path.join(d, "ft06.txt")
        with open(path, "w") as f : f.write(FT06)
        ft06 = read_orlib(path)
        assert (ft06.n, ft06.m) == (6, 6) and ft06.lower_bound <= 55
        # The same instance written in Taillard format reads back identically
        tpath = os.path.join(d, "ft06_ta.txt")
        with open(tpath, "w") as f :
            f.write("6 6\n" + "\n".join(" ".join(map(str, r)) for r in ft06.times) + "\n"
                    + "\n".join(" ".join(str(x + 1) for x in r) for r in ft06.machines) + "\n")
        ta = read_taillard(tpath)
        assert (ta.times == ft06.times).all() and (ta.machines == ft06.machines).all()
    return ft06


def check_moves(seed : int, n : int, m : int) :
    # Every move keeps the schedule acyclic, never worsens a descent, and the
    # makespan agrees with a direct simulation
    inst = generate_taillard(n, m, seed)
    adapter = JSSPAdapter(inst) ; rng = random.Random(seed)
    sol = adapter.new_solution(rng) ; adapter.initial_solution(sol)
    assert brute_force_makespan(inst, sol.sequence) == sol.makespan
    for step in range(12) :
        move_id = step % adapter.n_moves ; before = sol.makespan
        adapter.apply_move(move_id, sol)
        assert adapter.is_feasible(sol)
        assert brute_force_makespan(inst, sol.sequence) == sol.makespan
        if MOVES[move_id].__name__.endswith("descent") : assert sol.makespan <= before
        assert sol.makespan >= inst.lower_bound


def check_adapter(instance : JSSPInstance) :
    adapter = JSSPAdapter(instance)
    assert isinstance(adapter, ProblemAdapter)
    rng = random.Random(0)
    sol = adapter.new_solution(rng) ; adapter.initial_solution(sol)
    sample = adapter.embed(sol)
    assert sample.l == adapter.n_elements and sample.t.size == adapter.code_length
    assert sample.u.shape == (1, adapter.ui_dim + adapter.up_dim) and sample.v.shape == (adapter.n_elements, adapter.vi_dim + adapter.vp_dim)
    assert np.isfinite(sample.v).all() and np.isfinite(sample.u).all()
    back = adapter.decode(sample.t, adapter.new_solution())
    assert (back.sequence == sol.sequence).all() and back.makespan == sol.makespan
    (best, chain) = adapter.warm_start(sol.copy(), seed=1, iterations=4)
    assert len(chain) == 4 and best.makespan <= sol.makespan


def run_core(instance : JSSPInstance, iterations : int = 60) :
    # The search loop on job shop, with randomly initialised networks built for the adapter's sizes
    import inferance
    from HyperHeuristic import HyperHeuristic
    adapter = JSSPAdapter(instance)
    th.manual_seed(0)
    real_loader = inferance.load_model_weight
    inferance.load_model_weight = lambda *a, **k : 0  # no checkpoint for job shop yet
    try :
        model = inferance.deploy_model(inferance.build_load_model("/none/", sizes=adapter), device_id=-1)
    finally :
        inferance.load_model_weight = real_loader
    E2E = inferance.deploy_model(inferance.build_load_E2E_model("/" + os.path.relpath(tempfile.mkdtemp(), inferance.BASEDIR) + "/", sizes=adapter), device_id=-1)
    alg = HyperHeuristic(instance, model=model, modelE2E=E2E, problem_type="jssp", device_id=-1, verbose=False,
                         adapter=adapter, module=JSSPKickModule(adapter))
    alg.setDelta(0.025) ; alg.setTimeLimit(120.) ; alg.setIterLimit(iterations) ; alg.setSeed(0) ; alg.setOutput(False)
    alg.solve(verbose=False)
    assert adapter.is_feasible(alg.best)
    return (alg.iter, adapter.cost(alg.best))


if __name__ == "__main__" :
    ft06 = check_instances()
    for (seed, n, m) in ((0, 6, 6), (1, 10, 5), (2, 8, 8)) :
        check_moves(seed, n, m)
    check_adapter(ft06)
    print("jssp adapter: ok")
    (iters, makespan) = run_core(ft06)
    print(f"core on ft06: {iters} iterations, makespan {makespan:.0f} (optimum 55)")
