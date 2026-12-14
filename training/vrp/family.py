"""Routing (CVRP, VRPTW) entry for the problem registry."""
import os
import time

from training.core import checkpoint, corpus
from training.vrp import common, instances, psg_jump, psg_moves, reference
from training.vrp.adapter import VRPAdapter
from datastructures import PARAM_UI_DIM, PARAM_UP_DIM, PARAM_VI_DIM, PARAM_VP_DIM, PARAM_NEDGES_TYPE  # noqa: E402

PROBLEMS = ("cvrp", "vrptw")

RELEASED = {("moves", "vrptw"): "model/vrptw/checkpoints", ("moves", "cvrp"): "model/cvrp/checkpoints",
            ("jump", "vrptw"): "model/vrptw/checkpointsE2E", ("jump", "cvrp"): "model/cvrp/checkpointsE2E"}

# Input layers that read the problem's raw features and move ids (plan section 5.2):
# the cyclic positional embedding and the graph embedding (global/element projection and move table).
ADAPTER_PREFIXES = {"moves": ("cyclic_embedding.", "graph_embedding."),
                    "jump": ("cyclic_embedding.", "graph_embedding.")}


def adapter(problem: str) -> VRPAdapter:
    return VRPAdapter(problem)


def add_gen_args(p) -> None:
    p.add_argument("--n", type=int, default=100, help="customers")
    p.add_argument("--hgs-seconds", type=float, default=30.0)
    p.add_argument("--repeats", type=int, default=3, help="perturb-and-improve graphs per gap")
    p.add_argument("--alns-runs", type=int, default=8)
    p.add_argument("--alns-iters", type=int, default=64)
    p.add_argument("--k-refs", type=int, default=4, help="references per instance for the jump target (training uses K=1 unless asked)")
    p.add_argument("--kinds", default="moves,jump")


def instance_name(problem: str, a, seed: int) -> str:
    return f"{problem}{a.n}_{seed}"


def make_record(a, ad: VRPAdapter, seed: int, name: str, banned=frozenset()) -> corpus.InstanceRecord:
    import random
    import numpy as np
    inst_np = instances.generate(a.problem, a.n, seed, name)
    h = instances.coordinate_hash(inst_np.xy, inst_np.demand)
    if h in banned:
        raise RuntimeError(f"instance {name} matches a test instance")
    payload = instances.to_text(inst_np).encode()
    inst = ad.instance(payload)
    rng, np_rng = random.Random(seed), np.random.default_rng(seed)
    ti = time.time()
    kinds = set(a.kinds.split(","))
    ref_routes, ref_cost = reference.hgs_routes(inst, a.hgs_seconds, seed % (2 ** 31))
    graphs, meta = [], {"seed": seed, "hash": h, "ref_cost": ref_cost, "hgs_seconds": a.hgs_seconds}
    if "moves" in kinds:
        g, stats = psg_moves.instance_graphs(inst, ref_routes, rng, a.repeats, ad.encode, a.problem)
        graphs += g
        meta.update(stats)
    refs = psg_jump.reference_set(inst, ref_routes, rng, a.k_refs if "jump" in kinds else 1, ad.encode, a.problem)
    if "jump" in kinds:
        graphs += psg_jump.instance_chains(inst, ref_routes, rng, np_rng, a.alns_runs, a.alns_iters, ad.encode, a.problem)
    meta["seconds"] = round(time.time() - ti, 1)
    print(f"{name}: {len(graphs)} graphs, {sum(len(g) for g in graphs)} nodes, {len(refs)} refs, "
          f"{meta['seconds']} s", flush=True)
    return corpus.InstanceRecord(name, payload, refs, graphs, meta)


def model_dims(problem: str) -> dict:
    return {"ui_dim": PARAM_UI_DIM, "up_dim": PARAM_UP_DIM, "vi_dim": PARAM_VI_DIM,
            "vp_dim": PARAM_VP_DIM, "n_moves": PARAM_NEDGES_TYPE}


def released(kind: str, problem: str):
    rel = RELEASED.get((kind, problem))
    return checkpoint.latest(os.path.join(common.ROOT, rel)) if rel else None
