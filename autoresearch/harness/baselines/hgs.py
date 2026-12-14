"""PyVRP HGS under the run contract. Stops on its own CPU clock just before the limit and
writes its final solution (PyVRP exposes no incumbent callback, so the anytime curve is
one point)."""
import time

from _common import parse_args, read_instance, write_incumbent

MARGIN = 0.5   # seconds kept for writing the answer


class CpuLimit:
    def __init__(self, limit):
        self.limit = limit

    def __call__(self, best_cost) -> bool:
        return time.process_time() >= self.limit


def main():
    a = parse_args(__doc__)
    from pyvrp import solve
    inst = read_instance(a.instance)
    inst.BuildPyVRPData()
    res = solve(inst.pyVRPData, stop=CpuLimit(a.time_limit - MARGIN), seed=a.seed, display=False)
    write_incumbent(a.out, [[int(v) for v in r.visits()] for r in res.best.routes()])


if __name__ == "__main__":
    main()
