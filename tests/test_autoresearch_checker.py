"""The harness checker reproduces the bundled reference costs and rejects broken solutions."""
import json
import os
import random
import unittest

from autoresearch.harness import checker, stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "dataset")


class CheckerTest(unittest.TestCase):
    def sample(self, folder, k=10):
        best = json.load(open(os.path.join(DATA, folder, "BestObj.json")))
        names = random.Random(0).sample(sorted(best), k)
        for nm in names:
            sol = os.path.join(DATA, folder, f"{nm}.sol")
            if os.path.exists(sol):
                yield checker.parse(os.path.join(DATA, folder, f"{nm}.txt")), checker.read_sol(sol), best[nm]["cost"]

    def test_reproduces_bundled_costs(self):
        for folder in ("MVMoE_data", "MVMoE_data_50", "NeuOpt_100", "NeuOpt_50"):
            for inst, routes, ref in self.sample(folder):
                v = checker.check(inst, routes)
                self.assertTrue(v.feasible, (folder, inst.name, v.errors))
                self.assertAlmostEqual(v.cost, ref, delta=1e-5 * ref)

    def test_rejects_broken(self):
        inst, routes, _ = next(self.sample("MVMoE_data_50", 1))
        broken = {
            "missing": [routes[0][1:]] + routes[1:],
            "duplicate": [routes[0] + [routes[1][0]]] + routes[1:],
            "bad id": [routes[0] + [inst.n + 1]] + routes[1:],
            "overload": [sum(routes, [])],
            "late": [list(reversed(r)) for r in routes],
        }
        for name, r in broken.items():
            self.assertFalse(checker.check(inst, r).feasible, name)

    def test_primal_integral(self):
        curve = [{"t": 1.0, "cost": 110.0, "feasible": True}, {"t": 2.0, "cost": 100.0, "feasible": True}]
        # 100 pp for 1 s, 10 pp for 1 s, 0 pp for 2 s, over T = 4
        self.assertAlmostEqual(stats.primal_integral_pp(curve, 100.0, 4.0), 27.5)


if __name__ == "__main__":
    unittest.main()
