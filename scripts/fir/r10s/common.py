"""Shared pieces of the round-10 student scripts: training-generator instances, a solver built as the tracer
builds it, and the improve-site capture (active-basin sample, legal mask, teacher scores)."""
import os, sys, tempfile
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
for p in ("core", "problems/vrp", "problems/vrp/heuristics", "model", ""):
    sys.path.append(os.path.join(REPO, p))

STRATA = [("cvrp", 50), ("cvrp", 100), ("vrptw", 50), ("vrptw", 100)]
SEED_BASE = 29000000          # training generator; below the harness's 30000000
HELD_OUT_K = 50000            # k >= this: held-out instances (gates only); k < this: training data


def instance_seed(stratum: int, k: int) -> int:
    return SEED_BASE + stratum * 100000 + k


def make_instance(stratum: int, k: int, tmpdir: str) -> str:
    """Write the training-generator instance (stratum, k) to tmpdir; returns its path."""
    from training.vrp import instances as gen
    problem, n = STRATA[stratum]; seed = instance_seed(stratum, k)
    inst = gen.generate(problem, n, seed, f"{problem}{n}_{seed}")
    path = os.path.join(tmpdir, f"{problem}{n}_{seed}.txt")
    gen.write(inst._replace(name="instance"), path)
    return path


def build(path: str, pt: str, seed: int, opts=None):
    import random
    import torch as th
    th.set_num_threads(1)
    random.seed(seed); np.random.seed(seed); th.manual_seed(seed)
    from HyperHeuristic import HyperHeuristic
    from InstanceReader import InstanceReader
    from inferance import build_load_model, build_load_E2E_model, deploy_model
    model = deploy_model(build_load_model(path_checkpoint=f"/{pt}/checkpoints/"), device_id=-1)
    model_e2e = deploy_model(build_load_E2E_model(path_checkpoint=f"/{pt}/checkpointsE2E/"), device_id=-1)
    ins = InstanceReader(os.path.abspath(path)); ins.setDistanceType(True); ins.read(); ins.BuildPyVRPData()
    return HyperHeuristic, ins, model, model_e2e


def active_part(sample, out):
    """The active basin's sample and the network output rows for it, as activeBasinInference builds them."""
    from datastructures import Sample
    N = int(sample.n.sum()); S = sample.s; b = len(sample.n) - 1
    n0 = int(sample.n[:b].sum()); m0 = int(sample.m[:b].sum()); l = int(np.asarray(sample.l).reshape(-1)[0])
    e = sample.e[m0:].copy(); e[:, :2] -= n0
    active = Sample(n=sample.n[b:].copy(), m=sample.m[b:].copy(), l=np.array([l]), s=S, u_dim=sample.u_dim, v_dim=sample.v_dim,
                    u=sample.u[n0:].copy(), v=sample.v[n0 * l:].copy(), e=e, i_ptr=None, n_arr=None, g_dst=None, m_bst=None, t=None)
    na = N - n0
    return active, out[n0:N].astype(np.float64), out[N + n0 * S:].reshape(na, S).astype(np.float64)


def legal_rows(alg, vmap):
    """predictMove's masks (tried edges, uphill children) on the active basin, for the psg2 rows of the active
    basin (vmap from psg3to2, psg3 indices); row order = the active sample's rows."""
    cost = alg.history.get_cost(len(alg.history) - 1)
    legal = np.ones((cost.size, alg.adapter.n_moves), dtype=bool)
    e = alg.history[-1].e
    legal[e[:, 0], e[:, 2]] = False
    legal[e[cost[e[:, 0]] <= cost[e[:, 1]], 1], :] = False
    la = sum(int(s.n[0]) for s in alg.history[:-1])
    vm = np.asarray(vmap); vm = vm[vm >= la] - la
    return legal[vm], la, vm


def teacher_scores(p_node, p_move, legal, eps=1e-9):
    """Pair scores log p_i + log p_ij on legal pairs (-inf elsewhere) and the teacher's pick (argmax of
    p_i p_ij over legal pairs), or None if every legal product is 0 (predictMove's rescue path)."""
    prod = p_node[:, None] * p_move * legal
    if prod.max() <= 0: return None, None
    s = np.where(legal, np.log(p_node[:, None] + eps) + np.log(p_move + eps), -np.inf)
    return s, np.unravel_index(int(np.argmax(prod)), prod.shape)
