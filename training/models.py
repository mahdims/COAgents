"""Model construction with the released hyper-parameters (model/inferance.py)."""
import os

from training.vrp import common  # noqa: F401  (puts model/ on sys.path)
from datastructures import PARAM_UI_DIM, PARAM_UP_DIM, PARAM_VI_DIM, PARAM_VP_DIM, PARAM_NEDGES_TYPE  # noqa: E402
from model import (PARAM_U_DIM, PARAM_V_DIM, PARAM_EZ_DIM, PARAM_GGCN0_Z_DIM, PARAM_GGCN0_DROP,  # noqa: E402
                   PARAM_TRANS0_NHEAD, PARAM_TRANS0_Z_DIM, PARAM_TRANS0_DROP, PARAM_LOSS_Z_DIM,
                   PARAM_DACT_NHEAD, PARAM_DACT_HIDDEN, HeuristicNet)
from layerE2E import E2ENet  # noqa: E402
from training.core import checkpoint

RELEASED = {("moves", "vrptw"): "model/vrptw/checkpoints", ("moves", "cvrp"): "model/cvrp/checkpoints",
            ("jump", "vrptw"): "model/vrptw/checkpointsE2E", ("jump", "cvrp"): "model/cvrp/checkpointsE2E"}


def build(kind: str):
    if kind == "moves":
        return HeuristicNet(PARAM_UI_DIM, PARAM_UP_DIM, PARAM_U_DIM, PARAM_VI_DIM, PARAM_VP_DIM, PARAM_V_DIM,
                            PARAM_NEDGES_TYPE, PARAM_EZ_DIM, PARAM_GGCN0_Z_DIM, PARAM_GGCN0_DROP,
                            PARAM_TRANS0_NHEAD, PARAM_TRANS0_Z_DIM, PARAM_TRANS0_DROP, PARAM_LOSS_Z_DIM, True, True)
    if kind == "jump":
        return E2ENet(PARAM_UI_DIM, PARAM_UP_DIM, PARAM_U_DIM, PARAM_VI_DIM, PARAM_VP_DIM, PARAM_V_DIM,
                      PARAM_NEDGES_TYPE, PARAM_EZ_DIM, PARAM_GGCN0_Z_DIM, PARAM_GGCN0_DROP,
                      PARAM_TRANS0_NHEAD, PARAM_TRANS0_Z_DIM, PARAM_TRANS0_DROP, PARAM_DACT_NHEAD,
                      PARAM_DACT_HIDDEN, PARAM_LOSS_Z_DIM, True, True, 1)
    raise ValueError(kind)


def released_checkpoint(kind: str, problem: str) -> str:
    return checkpoint.latest(os.path.join(common.ROOT, RELEASED[(kind, problem)]))
