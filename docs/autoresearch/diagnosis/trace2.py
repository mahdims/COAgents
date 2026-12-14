"""CPU-time trace of one COAgents run (diagnosis only).

python trace_run.py <checkout> <instance.txt> <cvrp|vrptw> <seed> <cpu_budget_s> <out.json> [active]
Records process CPU time at: start, after imports, after model load, after warm start,
every iteration (kind, K = solutions in history, best cost), and per-phase CPU time.
"""
import os, sys, time, json
T0 = time.process_time()
REPO, INST, PT, SEED, BUDGET, OUT = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
sys.path[:0] = [REPO, os.path.join(REPO, "core"), os.path.join(REPO, "problems", "vrp"), os.path.join(REPO, "problems", "vrp", "heuristics"), os.path.join(REPO, "model")]
import random
import numpy as np
import torch as th
th.set_num_threads(1)
random.seed(SEED); np.random.seed(SEED); th.manual_seed(SEED)
import HyperHeuristic as HHmod
from HyperHeuristic import HyperHeuristic
import problems.vrp as V
from InstanceReader import InstanceReader
from inferance import build_load_model, build_load_E2E_model, deploy_model
pt = time.process_time
rec = {"t_startup": T0, "t_import": pt() - T0}

phase = {}
def timed(name, fn):
    def w(*a, **k):
        t = pt(); r = fn(*a, **k)
        p = phase.setdefault(name, [0.0, 0]); p[0] += pt() - t; p[1] += 1
        return r
    return w
HHmod.model_inference = timed("move_net", HHmod.model_inference)
V.E2E_heatmap_function = timed("jump_net_prep", V.E2E_heatmap_function)
V.applyHeuristics = timed("heuristics", V.applyHeuristics)
V.embed_sample = timed("embed", V.embed_sample)
V.VRPHeatmapModule.jump = timed("jump_total", V.VRPHeatmapModule.jump)
HyperHeuristic.predictMove = timed("predictMove_total", HyperHeuristic.predictMove)
V.VRPAdapter.warm_start = timed("warm_start", V.VRPAdapter.warm_start)

t = pt()
model = deploy_model(build_load_model(path_checkpoint=f"/{PT}/checkpoints/"), device_id=-1)
model_e2e = deploy_model(build_load_E2E_model(path_checkpoint=f"/{PT}/checkpointsE2E/"), device_id=-1)
rec["t_models"] = pt() - t
inst = InstanceReader(os.path.abspath(INST)); inst.setDistanceType(True); inst.read(); inst.BuildPyVRPData()

events = []
class Tr(HyperHeuristic):
    def stoppingCriteriaMet(self):
        now = pt()
        if not hasattr(self, "_t_loop"):
            self._t_loop = now
        K = int(sum(s.n[0] if hasattr(s.n, "__len__") else s.n for s in self.history))
        events.append((round(now, 3), self.iter, float(self.bestValue), K, len(self.history), int(self.history[-1].n[0]) if hasattr(self.history[-1].n, "__len__") else int(self.history[-1].n)))
        return now >= BUDGET

alg = Tr(inst, problem_type=PT, model=model, modelE2E=model_e2e, device_id=-1, verbose=False)
if len(sys.argv) > 7 and sys.argv[7] == "active": alg.moveInputActiveOnly = True
alg.setDelta(0.025); alg.setTimeLimit(float("inf")); alg.setIterLimit(sys.maxsize); alg.setSeed(SEED); alg.setOutput(False)
alg.solve(verbose=False)
rec.update({"t_loop_start": alg._t_loop, "t_end": pt() - T0, "iters": alg.iter, "best": float(alg.bestValue),
            "phase": phase, "events": events, "inst": INST, "type": PT, "seed": SEED})
json.dump(rec, open(OUT, "w"))
print(OUT, rec["t_import"], rec["t_models"], rec["t_loop_start"], rec["iters"], rec["best"])
