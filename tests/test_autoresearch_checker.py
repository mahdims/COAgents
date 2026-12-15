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

    def test_memory_allowance_and_keep_rule(self):
        from autoresearch.harness import batch
        assert batch.memory_allowance() == 1.05
        assert abs(batch.memory_allowance(0.30) - 1.30) < 1e-12
        gain = {"n": 100, "mean": -1.0, "lo": -1.3, "hi": -0.7, "by_stratum":
                {"cvrp50": -1.0, "cvrp100": -1.0, "vrptw50": -1.0, "vrptw100": -1.0}}
        arm = {"failures": 0, "violations": 0}
        def decide(ratio, trade=None):
            comp = {"gap": gain, "pi": gain, "memory": {"ratio": ratio, "allowed": batch.memory_allowance(trade)}}
            return batch.decide(comp, arm, "gap", True, "T3mac")
        assert decide(1.04).startswith("keep")
        assert decide(1.06).startswith("reject: peak memory")
        assert decide(1.29, 0.30).startswith("keep")
        assert decide(1.31, 0.30).startswith("reject: peak memory")

    def test_new_children_are_not_escapes(self):
        # The tree must come from the same snapshot as the scan: a child started after
        # any cached table was taken is still inside the solver's tree.
        import subprocess
        import sys
        import time
        from autoresearch.harness import run as runmod
        home = "/nonexistent/ar-test-home"
        t0 = time.time()
        runmod._tree(__import__("psutil").Process(os.getpid()))   # warm the shared cache
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"],
                                 env=dict(os.environ, HOME=home))
        try:
            time.sleep(0.3)
            self.assertEqual([p.pid for p in runmod._escaped(t0, home, os.getpid())], [])
            self.assertEqual([p.pid for p in runmod._escaped(t0, home, None)], [child.pid])
        finally:
            child.kill()
            child.wait()

    def test_kill_checks_process_identity(self):
        import subprocess
        import sys
        from autoresearch.harness import run as runmod
        if not runmod.LINUX:
            self.skipTest("reads /proc")
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
        try:
            p = runmod.LinuxProc(child.pid)
            p.start = b"0"   # as if the pid now belonged to another process
            with self.assertRaises(ProcessLookupError):
                p.kill()
            self.assertIsNone(child.poll())
            runmod.LinuxProc(child.pid).kill()
            child.wait(timeout=5)
        finally:
            if child.poll() is None:
                child.kill()

    def test_protected_weights(self):
        from autoresearch.harness import batch
        self.assertTrue(batch.PROTECTED_RE.match("problems/jssp/weights/move.pt"))
        self.assertFalse(batch.PROTECTED_RE.match("problems/jssp/adapter.py"))

    def test_simplicity_rule(self):
        from autoresearch.harness import batch
        arm = {"failures": 0, "violations": 0}
        def comp(mean, lo, hi):
            m = {"n": 100, "mean": mean, "lo": lo, "hi": hi, "by_stratum":
                 {"cvrp50": mean, "cvrp100": mean, "vrptw50": mean, "vrptw100": mean}}
            return {"gap": m, "pi": m, "memory": {"ratio": 1.0, "allowed": 1.05}}
        d = lambda c, lines: batch.decide(c, arm, "gap", True, "T3mac", (), lines)
        self.assertTrue(d(comp(-1.0, -1.3, -0.7), 200).startswith("keep"))       # big gain, any size
        self.assertTrue(d(comp(-0.3, -0.5, -0.1), 200).startswith("hold: small gain"))
        self.assertTrue(d(comp(-0.3, -0.5, -0.1), 10).startswith("keep"))        # small gain, small diff
        self.assertTrue(d(comp(+0.05, -0.1, +0.12), -40).startswith("keep: simplification"))
        self.assertTrue(d(comp(+0.1, -0.1, +0.3), -40).startswith("reject"))    # simpler but worse
        cvrp_only = comp(+0.05, -0.1, +0.12)
        for m in ("gap", "pi"):
            cvrp_only[m] = dict(cvrp_only[m], by_stratum={"cvrp50": 0.05, "cvrp100": 0.05})
        self.assertTrue(d(cvrp_only, -40).startswith("inconclusive"))           # coverage first

if __name__ == "__main__":
    unittest.main()
