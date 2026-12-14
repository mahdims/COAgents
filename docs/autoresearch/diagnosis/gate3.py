"""Mechanism gate for 0003: move outcome shares, feasibility breaks, warm-start cost."""
import sys, os, time, json
REPO, INST, PT, B, FLAG = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5] == "1"
sys.path[:0] = [REPO, os.path.join(REPO, "core"), os.path.join(REPO, "problems", "vrp"), os.path.join(REPO, "problems", "vrp", "heuristics"), os.path.join(REPO, "model")]
import random, numpy as np, torch as th
th.set_num_threads(1); random.seed(1); np.random.seed(1); th.manual_seed(1)
from VRPSolution import Solution
if FLAG: Solution.pyvrpLoadPenaltyScaled = True
import historyHH, problems.vrp as V
from HyperHeuristic import HyperHeuristic
from InstanceReader import InstanceReader
from inferance import build_load_model, build_load_E2E_model, deploy_model
st = {"down": 0, "equal": 0, "worse": 0, "f2i": 0, "calls": 0}
orig = historyHH.HistoryHH.update
def upd(self, vertex, heuristic, sample):
    orig(self, vertex, heuristic, sample)
    if vertex < 0 or heuristic >= self.N_MOVES: return
    c = self.get_cost(len(self) - 1)
    st["down" if c[-1] < c[vertex] - 1e-9 else "equal" if abs(c[-1] - c[vertex]) <= 1e-9 else "worse"] += 1
historyHH.HistoryHH.update = upd
_ah = V.applyHeuristics
def ah(mv, sol):
    f0 = sol.isFeasible(); _ah(mv, sol); st["calls"] += 1; st["f2i"] += int(f0 and not sol.isFeasible())
V.applyHeuristics = ah
_ws = V.VRPAdapter.warm_start
def ws(self, *a, **k):
    r = _ws(self, *a, **k); st["warm_cost"] = float(r[0].getTotalCost()); st["warm_feasible"] = bool(r[0].isFeasible()); return r
V.VRPAdapter.warm_start = ws
m = deploy_model(build_load_model(path_checkpoint=f"/{PT}/checkpoints/"), device_id=-1)
e = deploy_model(build_load_E2E_model(path_checkpoint=f"/{PT}/checkpointsE2E/"), device_id=-1)
inst = InstanceReader(os.path.abspath(INST)); inst.setDistanceType(True); inst.read(); inst.BuildPyVRPData()
class T(HyperHeuristic):
    def stoppingCriteriaMet(self): return time.process_time() >= B
a = T(inst, problem_type=PT, model=m, modelE2E=e, device_id=-1, verbose=False)
a.setDelta(0.025); a.setTimeLimit(float("inf")); a.setIterLimit(sys.maxsize); a.setSeed(1); a.setOutput(False); a.solve(verbose=False)
st["best"] = float(a.bestValue); st["iters"] = a.iter; st["constFeas"] = a.best.constFeas
print(json.dumps({"inst": os.path.basename(os.path.dirname(INST)) + "/" + os.path.basename(INST), "flag": FLAG, **st}))
