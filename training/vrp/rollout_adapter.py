"""Routing adapter for the rollout generator: problems.vrp.VRPAdapter plus the cheap optional
reads rollout.py uses (search_key, code), so labelling does not embed every trial solution."""
from training.vrp import common  # noqa: F401  (sys.path for the routing modules)
from problems.vrp import VRPAdapter
from training.vrp.adapter import VRPAdapter as CorpusAdapter


class RolloutVRPAdapter(VRPAdapter):
    def search_key(self, solution) -> float:
        # embed_sample writes float(getTotalCost()) to u[0, 0] as float32
        import numpy as np
        return float(np.float32(solution.getTotalCost()))

    def code(self, solution):
        return CorpusAdapter.encode(solution)
