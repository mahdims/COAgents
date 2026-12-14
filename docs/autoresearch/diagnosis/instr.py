import sys, os, json, time
REPO, INST, PT, B, OUT = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
sys.path[:0] = [REPO, os.path.join(REPO, "core"), os.path.join(REPO, "problems", "vrp"), os.path.join(REPO, "problems", "vrp", "heuristics"), os.path.join(REPO, "model")]
import random, numpy as np, torch as th
th.set_num_threads(1); random.seed(1); np.random.seed(1); th.manual_seed(1)
import historyHH
import problems.vrp as V
from HyperHeuristic import HyperHeuristic
from InstanceReader import InstanceReader
from inferance import build_load_model, build_load_E2E_model, deploy_model
moves = {"down": 0, "equal": 0, "worse": 0}
basins = []   # per basin: kind, start cost, best-at-start, min cost, iters, iters to within 0.5% of best-at-start
st = {"best": None, "kind": "warm"}
_jump = V.VRPHeatmapModule.jump
def jump(self, *a, **k):
    sol, kind = _jump(self, *a, **k)
    if kind == "jump": kind = "simple" if a[3] < self.SIMPLE_JUMPS else "hellinger"
    st["kind"] = kind
    from VRPSolution import Solution
    s2 = Solution(self.instance); s2.copySolution(sol); s2.setRandom(random.Random(7)); t0 = time.process_time(); calls = 0
    while True:
        c0 = s2.getTotalCost()
        for mv in range(19):
            V.applyHeuristics(mv, s2); calls += 1
        if s2.getTotalCost() >= c0 - 1e-9: break
    st["polish"] = (float(s2.getTotalCost()), time.process_time() - t0, calls, bool(s2.isFeasible()), bool(sol.isFeasible()))
    return sol, kind
V.VRPHeatmapModule.jump = jump
orig = historyHH.HistoryHH.update
def upd(self, vertex, heuristic, sample):
    orig(self, vertex, heuristic, sample)
    c = self.get_cost(len(self) - 1)
    if vertex < 0:
        basins.append({"kind": st["kind"], "start": float(c[0]), "ref": st["best"], "min": float(c[0]), "n": 0, "t_rec": None, "new_best": 0, "polish": st.get("polish")})
        return
    b = basins[-1]; b["n"] += 1
    if c[-1] < c[vertex] - 1e-9: moves["down"] += 1
    elif abs(c[-1] - c[vertex]) <= 1e-9: moves["equal"] += 1
    else: moves["worse"] += 1
    b["min"] = min(b["min"], float(c[-1]))
    if b["ref"] is not None and b["t_rec"] is None and c[-1] <= b["ref"] * 1.005: b["t_rec"] = b["n"]
historyHH.HistoryHH.update = upd
m = deploy_model(build_load_model(path_checkpoint=f"/{PT}/checkpoints/"), device_id=-1)
e = deploy_model(build_load_E2E_model(path_checkpoint=f"/{PT}/checkpointsE2E/"), device_id=-1)
inst = InstanceReader(os.path.abspath(INST)); inst.setDistanceType(True); inst.read(); inst.BuildPyVRPData()
class T(HyperHeuristic):
    def stoppingCriteriaMet(self):
        if hasattr(self, "bestValue"):
            if st["best"] is not None and self.bestValue < st["best"] - 1e-9 and basins: basins[-1]["new_best"] += 1
            st["best"] = float(self.bestValue)
        return time.process_time() >= B
a = T(inst, problem_type=PT, model=m, modelE2E=e, device_id=-1, verbose=False)
a.setDelta(0.025); a.setTimeLimit(float("inf")); a.setIterLimit(sys.maxsize); a.setSeed(1); a.setOutput(False); a.solve(verbose=False)
json.dump({"moves": moves, "basins": basins, "best": float(a.bestValue)}, open(OUT, "w"))
