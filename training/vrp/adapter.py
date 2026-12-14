"""VRP problem module for the training core.

Turns corpus records into model inputs with the inference code itself
(`embed_sample`, `HistoryHH.update`), so features match what the agents see in a
search.
"""
import functools
import os
import random
import tempfile
import typing

import numpy as np

from training.vrp import common  # sets sys.path for the inference modules
from datastructures import Sample, PARAM_NEDGES_TYPE           # noqa: E402
from historyHH import HistoryHH, embed_sample                  # noqa: E402
from beamHH import list_routes                                 # noqa: E402


class VRPAdapter:
    n_moves = PARAM_NEDGES_TYPE

    def __init__(self, problem: str):
        assert problem in ("cvrp", "vrptw")
        self.problem = problem

    # ---- instances -------------------------------------------------------
    @functools.lru_cache(maxsize=64)
    def instance(self, payload: bytes):
        fd, path = tempfile.mkstemp(suffix=".txt")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(payload)
            return common.load_instance(path)
        finally:
            os.remove(path)

    # ---- solution encoding (the `t` vector of embed_sample) ---------------
    @staticmethod
    def encode(sol) -> np.ndarray:
        return np.asarray(_encode_routes(sol), dtype=np.int32)

    def decode(self, inst, code: np.ndarray, rng: random.Random):
        return common.make_solution(inst, list_routes(np.asarray(code)), rng)

    # ---- model inputs ----------------------------------------------------
    def block(self, inst, codes: np.ndarray, parent: np.ndarray, move: np.ndarray) -> Sample:
        """One search-graph block, replayed through HistoryHH in creation order.

        parent[i] is the index (within this block) of node i's parent, -1 for the root.
        """
        rng = random.Random(0)
        hist = HistoryHH(verbose=False)
        hist._init_constants(NUMBER_NODES=inst.nNodes, NUMBER_VEHICLES=inst.nVehicles)
        for i in range(len(codes)):
            emb = embed_sample(self.decode(inst, codes[i], rng), problem_type=self.problem)
            if i == 0:
                assert parent[0] < 0
                hist.update(-1, PARAM_NEDGES_TYPE, emb)
            else:
                assert 0 <= parent[i] < i, "nodes must come after their parent"
                hist.update(int(parent[i]), int(move[i]), emb)
        return hist[0]

    @staticmethod
    def concat(blocks: typing.Sequence[Sample]) -> Sample:
        """Concatenate blocks into one sample (same layout as HistoryHH.sample)."""
        hist = HistoryHH(verbose=False)
        # sample() reads the routing sizes set here (the move count; the code length is not used)
        hist._init_constants(NUMBER_NODES=int(blocks[0].l))
        hist.extend(blocks)
        return hist.sample()

    def decisions(self, inst, code: np.ndarray) -> np.ndarray:
        """Decision matrix [l, l] (arcs) of one solution, the jump target encoding."""
        return common.arc_matrix(list_routes(np.asarray(code)), inst.nNodes, inst.depot)


def _encode_routes(sol) -> typing.List[int]:
    n_veh = sol.param.nVehicles
    routes = [r for r in sol.routes if len(r) > 2]
    out = [x for r in routes for x in r]
    return out + [sol.param.depot] * 2 * (n_veh - len(routes))
