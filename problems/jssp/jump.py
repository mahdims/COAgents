"""Job shop jump modules (ProblemModule)."""
from problems.base import ProblemModule
from problems.jssp.moves import n1_candidates


class JSSPKickModule(ProblemModule) :
    """Level-zero placeholder jump: perturb the best solution with random critical
    swaps, then descend. The SLIM and L2D proposers of section 5 replace it."""

    def __init__(self, adapter : "JSSPAdapter", swaps : int = 12) -> None :
        self.adapter = adapter ; self.swaps = swaps

    def jump(self, history, best_code, iteration : int, n_jumps : int, rng) :
        sol = self.adapter.decode(best_code, self.adapter.new_solution())
        for _ in range(self.swaps) :
            pairs = n1_candidates(sol.critical_blocks())
            if not pairs : break
            (machine, rank) = pairs[rng.randrange(len(pairs))]
            sol.swap(machine, rank)
        return (sol, "jump")
