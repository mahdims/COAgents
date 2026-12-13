"""Adapter for CVRP and VRPTW: thin wrappers around the existing routing code.

Behaviour-preserving by construction: every method calls the code the core used
to call directly, in the same order, with the same random generators.
"""
import typing

from datastructures import PARAM_NEDGES_TYPE, PARAM_UI_DIM, PARAM_UP_DIM, PARAM_VI_DIM, PARAM_VP_DIM
from historyHH import embed_sample, applyHeuristics
from beamHH import list_routes
from ALNSLocal import ALNSLocal
from VRPSolution import Solution

from problems.base import ProblemAdapter


class VRPAdapter(ProblemAdapter) :
    WARM_START_RETRIES = 3
    WARM_START_ITERATIONS = 8

    def __init__(self, instance, problem_type : str) -> None :
        assert problem_type in ("cvrp", "vrptw"), f"Unknown routing problem {problem_type}"
        self.instance     = instance
        self.problem_type = problem_type
        self.n_moves      = PARAM_NEDGES_TYPE
        self.ui_dim       = PARAM_UI_DIM
        self.up_dim       = PARAM_UP_DIM
        self.vi_dim       = PARAM_VI_DIM
        self.vp_dim       = PARAM_VP_DIM
        self.n_elements   = instance.nNodes
        self.code_length  = instance.nNodes - 1 + 2 * instance.nVehicles

    def new_solution(self, rng = None) -> Solution :
        sol = Solution(self.instance)
        if rng is not None :
            sol.setRandom(rng)
        return sol

    def set_rng(self, solution : Solution, rng) -> None :
        solution.setRandom(rng)

    def copy_into(self, target : Solution, source : Solution) -> None :
        target.copySolution(source)

    def initial_solution(self, solution : Solution) -> None :
        solution.savingsMethod()

    def warm_start(self, current : Solution, seed : int) :
        # The runs below share and mutate current: ALNS.setInitalSol keeps a
        # reference to it, it does not copy. Kept as is, to keep trajectories.
        best_algorithm = None ; best_value = None
        for startid in range(self.WARM_START_RETRIES) :
            algorithm = ALNSLocal(self.instance)
            algorithm.setSeed(seed ^ ((startid * 982451653) % 2**32))
            algorithm.setIterLimit(self.WARM_START_ITERATIONS)
            algorithm.setInitalSol(current)
            algorithm.setOutput(False)
            algorithm.solve()
            if best_algorithm is None or best_value > algorithm.best.getTotalCost() :
                best_value = algorithm.best.getTotalCost()
                best_algorithm = algorithm
            del algorithm
        current.copySolution(best_algorithm.best)
        chain = [ (h[2], list(sol.values())[0]) for (_, _, h, sol) in best_algorithm.history ]
        return (best_algorithm.best, chain)

    def apply_move(self, move_id : int, solution : Solution) -> None :
        applyHeuristics(move_id, solution)

    def cost(self, solution : Solution) -> float :
        return solution.getTotalCost()

    def is_feasible(self, solution : Solution) -> bool :
        return solution.isFeasible()

    def embed(self, solution : Solution) :
        return embed_sample(solution, problem_type=self.problem_type)

    def decode(self, code, solution : Solution, item_id : typing.Optional[ int ] = None) -> Solution :
        solution.routes = list_routes(code)
        solution.updateSolution()
        if item_id is not None :
            solution.Id = f"{item_id}"
        return solution
