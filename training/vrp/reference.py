"""Near-optimal reference solutions from HGS (PyVRP)."""
import typing

from pyvrp import solve
from pyvrp.stop import MaxRuntime


def hgs_routes(inst, seconds: float, seed: int) -> typing.Tuple[typing.List[typing.List[int]], float]:
    """HGS on the instance's PyVRP data. Returns routes (with depot 0 at both ends) and cost."""
    res = solve(inst.pyVRPData, stop=MaxRuntime(seconds), seed=seed, display=False)
    best = res.best
    routes = [[0] + [int(v) for v in r.visits()] + [0] for r in best.routes()]
    return routes, float(best.distance()) / 100000.0
