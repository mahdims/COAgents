"""Self-made reference: PyVRP HGS for a fixed CPU time; cost evaluated by COAgents' Solution."""
import os, sys, time, json
REPO, INST, LIM, OUT = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
sys.path[:0] = [REPO, os.path.join(REPO, "core"), os.path.join(REPO, "problems", "vrp"), os.path.join(REPO, "problems", "vrp", "heuristics"), os.path.join(REPO, "model")]
from InstanceReader import InstanceReader
from VRPSolution import Solution
from pyvrp import solve
inst = InstanceReader(os.path.abspath(INST)); inst.setDistanceType(True); inst.read(); inst.BuildPyVRPData()
res = solve(inst.pyVRPData, stop=lambda c: time.process_time() >= LIM, seed=1, display=False)
s = Solution(inst); s.routes = [[0] + [int(v) for v in r.visits()] + [0] for r in res.best.routes()]; s.updateSolution()
json.dump({"inst": INST, "cost": s.getTotalCost(), "feas": s.isFeasible()}, open(OUT, "w")); print(INST, s.getTotalCost(), s.isFeasible())
