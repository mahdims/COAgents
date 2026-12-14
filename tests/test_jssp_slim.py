"""Checks of the frozen SLIM generator and the SLIM jump. Run from the repository root:

    python tests/test_jssp_slim.py

The port was compared once with the authors' code on identical instances
(ta01, ta21, ta41): same features, same greedy machine orders and makespans.
The greedy makespans below are those of the port on this repository's
Taillard files, as a regression check.
"""
import os
import random
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [REPO, os.path.join(REPO, "core"), os.path.join(REPO, "problems", "vrp"), os.path.join(REPO, "problems", "vrp", "heuristics"), os.path.join(REPO, "model")]

import numpy as np
import torch

from problems.jssp.instance import read_orlib, generate_taillard
from problems.jssp.schedule import Schedule
from problems.jssp.adapter import JSSPAdapter
from problems.jssp.slim import SLIMGenerator, dispatch_order, load_slim
from problems.jssp.jump import SLIMJumpModule, order_distance

GREEDY = {"ta01" : 1476, "ta21" : 1957}


def taillard(name) :
    return read_orlib(os.path.join(REPO, "dataset", "jssp", "taillard", name + ".txt"))


def check_generator(networks) :
    for (name, makespan) in GREEDY.items() :
        inst = taillard(name) ; gen = SLIMGenerator(inst, networks)
        greedy = Schedule(inst, gen.generate(1, greedy=True)[0])
        if not greedy.evaluate() : raise AssertionError("greedy schedule is cyclic")
        assert greedy.makespan == makespan , (name, greedy.makespan)
        # Replaying the full dispatching order rebuilds the schedule
        replay = gen.generate(2, prefix=dispatch_order(greedy))
        assert (replay == greedy.sequence).all()
        # Samples are valid schedules
        for seq in gen.generate(8, generator=torch.Generator().manual_seed(0)) :
            sample = Schedule(inst, seq)
            assert sample.evaluate() and all(sorted(r.tolist()) == list(range(inst.n)) for r in sample.sequence)


def check_prefix_orders(networks) :
    # The anchored prefix fixes the start of every machine's order
    inst = taillard("ta01") ; gen = SLIMGenerator(inst, networks)
    base = Schedule(inst, gen.generate(1, greedy=True)[0]) ; base.evaluate()
    prefix = dispatch_order(base)[: 100]
    ops = np.lexsort((np.arange(inst.n * inst.m) // inst.m, base.head))[: 100]
    for i in range(inst.m) :
        first = [int(o // inst.m) for o in ops if inst.mach[o] == i]
        for seq in gen.generate(4, prefix=prefix, generator=torch.Generator().manual_seed(1)) :
            assert seq[i][: len(first)].tolist() == first


def check_zero_duration(networks) :
    # A zero-duration operation starts with its machine successor; the dispatch
    # order must still put the machine predecessor first (times [[1, 2], [0, 1]],
    # both machines ordering job 1 before job 0: makespan 3)
    from problems.jssp.instance import JSSPInstance
    inst = JSSPInstance([[1, 2], [0, 1]], [[0, 1], [0, 1]])
    sol = Schedule(inst, [[1, 0], [1, 0]])
    if not sol.evaluate() : raise AssertionError("cyclic")
    assert sol.makespan == 3
    replay = SLIMGenerator(inst, networks).generate(1, prefix=dispatch_order(sol))[0]
    assert (replay == sol.sequence).all()
    again = Schedule(inst, replay) ; again.evaluate()
    assert again.makespan == 3


def check_jump(networks) :
    inst = generate_taillard(8, 6, 3) ; adapter = JSSPAdapter(inst) ; rng = random.Random(0)
    sol = adapter.new_solution(rng) ; adapter.initial_solution(sol)
    module = SLIMJumpModule(adapter, k=8)
    for n_jumps in (0, 1, 3) :
        (jumped, kind) = module.jump(None, sol.sequence.ravel(), 50, n_jumps, rng)
        assert kind == "jump" and adapter.is_feasible(jumped)


def check_core(iterations : int = 40) :
    # The search loop on job shop with the SLIM jump
    import tempfile
    import inferance
    from HyperHeuristic import HyperHeuristic
    inst = generate_taillard(6, 5, 2) ; adapter = JSSPAdapter(inst)
    torch.manual_seed(0)
    real_loader = inferance.load_model_weight
    inferance.load_model_weight = lambda *a, **k : 0
    try :
        model = inferance.deploy_model(inferance.build_load_model("/none/", sizes=adapter), device_id=-1)
    finally :
        inferance.load_model_weight = real_loader
    E2E = inferance.deploy_model(inferance.build_load_E2E_model("/" + os.path.relpath(tempfile.mkdtemp(), inferance.BASEDIR) + "/", sizes=adapter), device_id=-1)
    alg = HyperHeuristic(inst, model=model, modelE2E=E2E, problem_type="jssp", device_id=-1, verbose=False,
                         adapter=adapter, module=SLIMJumpModule(adapter, k=8))
    alg.setDelta(0.025) ; alg.setTimeLimit(120.) ; alg.setIterLimit(iterations) ; alg.setSeed(0) ; alg.setOutput(False)
    alg.solve(verbose=False)
    assert adapter.is_feasible(alg.best)
    return adapter.cost(alg.best)


if __name__ == "__main__" :
    networks = load_slim()
    check_generator(networks)
    check_prefix_orders(networks)
    check_zero_duration(networks)
    check_jump(networks)
    print("slim: ok")
    print(f"core with SLIM jump: makespan {check_core():.0f}")
