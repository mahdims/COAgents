import sys, os, json, time
REPO, INST, PT, B = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
sys.path[:0] = [REPO, os.path.join(REPO, "core"), os.path.join(REPO, "problems", "vrp"), os.path.join(REPO, "problems", "vrp", "heuristics"), os.path.join(REPO, "model")]
import random, numpy as np, torch as th
th.set_num_threads(1); random.seed(1); np.random.seed(1); th.manual_seed(1)
import historyHH
from HyperHeuristic import HyperHeuristic
from InstanceReader import InstanceReader
from inferance import build_load_model, build_load_E2E_model, deploy_model
stat = {"down": 0, "up": 0, "jump": 0}
orig = historyHH.HistoryHH.update
def upd(self, vertex, heuristic, sample):
    orig(self, vertex, heuristic, sample)
    if heuristic >= self.N_MOVES or vertex < 0: stat["jump"] += 1; return
    c = self.get_cost(len(self) - 1)
    stat["down" if c[-1] < c[vertex] else "up"] += 1
historyHH.HistoryHH.update = upd
import problems.vrp as V
_ah = V.applyHeuristics
feas = {}; cause = {}
def ah(mv, sol):
    f0 = sol.isFeasible(); _ah(mv, sol); f1 = sol.isFeasible()
    k = (mv, f0, f1); feas[k] = feas.get(k, 0) + 1
    if f0 and not f1:
        nr = len(sol.getRoutes()); nv = sol.param.getNVehicles()
        bad = [i for i, f in enumerate(sol.feasibleRoutes) if not f]
        cap = sol.param.getCapacity() if hasattr(sol.param, 'getCapacity') else None
        key = ('fleet' if nr > nv else 'route', 'load>cap' if any(sol.routesLoads[i] > sol.param.getCapacity() + 1e-9 for i in bad) else 'other', mv)
        cause[key] = cause.get(key, 0) + 1
V.applyHeuristics = ah
m = deploy_model(build_load_model(path_checkpoint=f"/{PT}/checkpoints/"), device_id=-1)
e = deploy_model(build_load_E2E_model(path_checkpoint=f"/{PT}/checkpointsE2E/"), device_id=-1)
inst = InstanceReader(os.path.abspath(INST)); inst.setDistanceType(True); inst.read(); inst.BuildPyVRPData()
class T(HyperHeuristic):
    def stoppingCriteriaMet(self): return time.process_time() >= B
a = T(inst, problem_type=PT, model=m, modelE2E=e, device_id=-1, verbose=False)
a.setDelta(0.025); a.setTimeLimit(float("inf")); a.setIterLimit(sys.maxsize); a.setSeed(1); a.setOutput(False); a.solve(verbose=False)
print(os.path.basename(os.path.dirname(INST)), stat, sorted((k,v) for k,v in feas.items() if k[1]!=k[2]), sum(feas.values()), cause)
