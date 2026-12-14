"""The repository's ALNS (ALNSPlus) under the run contract. Writes every new best; runs
until killed."""
import sys

from _common import parse_args, read_instance, write_incumbent


def main():
    a = parse_args(__doc__)
    import random
    import numpy as np
    random.seed(a.seed)        # ALNSPlus also draws from the module-level generators
    np.random.seed(a.seed)
    from ALNSPlus import ALNSPlus
    out = a.out

    class Incumbent(ALNSPlus):
        @property
        def bestValue(self):
            return self._best_value

        @bestValue.setter
        def bestValue(self, v):
            self._best_value = v
            if v != float("inf"):
                write_incumbent(out, self.best.getRoutes())

    inst = read_instance(a.instance)
    alg = Incumbent(inst)
    alg.setDelta(0.025)
    alg.setTimeLimit(float("inf"))
    alg.setIterLimit(sys.maxsize)
    alg.setSeed(a.seed)
    alg.setOutput(False)
    alg.solve()


if __name__ == "__main__":
    main()
