"""Memory probes for the two networks and the jump step.

Sub-commands (run from the repo root with the project Python):

  trace   Run one real solve and log, for every network call, the number of
          basins B, the solutions per basin and the total S. Optionally saves
          the history sample of every jump for the `check` command.
  peak    One forward pass on a synthetic history of a given size (S, N, B) in
          this process; prints the peak RSS added on top of the loaded models.
  sweep   Runs `peak` in a fresh process for a grid of sizes and variants.
  check   On samples saved by `trace`: compare the stock jump inference with
          the row-restricted and chunked versions (max abs difference, same
          chosen heat-map, same decoded routes).

Variants of `peak`:
  moves            stock node/move model call
  jump             stock jump model call (all S heat-maps returned)
  jump_row         backbone on all S, DACT encoder and decoder on one solution
  jump_chunk       backbone on all S, DACT encoder and decoder in chunks with a
                   running Hellinger argmax (only the winning heat-map is kept)
  hellinger        stock Hellinger selection on S random heat-maps (host RAM)
  hellinger_mm     the same selection written as two matrix products

Examples:
  python scripts/profiling/memory_probe.py trace --iters 600 --out trace.jsonl --save_jumps jumps/
  python scripts/profiling/memory_probe.py sweep --variants jump jump_row --S 200 700 --N 101 201
  python scripts/profiling/memory_probe.py check --samples jumps/
"""
import argparse
import glob
import json
import os
import pickle
import random
import resource
import subprocess
import sys
import time
from os import path

REPO = path.abspath(path.join(path.dirname(__file__), "..", ".."))
sys.path[:0] = [REPO, path.join(REPO, "heuristics"), path.join(REPO, "model")]

VARIANTS = ("moves", "jump", "jump_row", "jump_chunk", "hellinger", "hellinger_mm")


def rss_mb() :
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


# ---------------------------------------------------------------------------
# Row-restricted jump inference
# ---------------------------------------------------------------------------
def jump_backbone(model, batch) :
    """Run the part of E2ENet that mixes solutions (GGCN + block transformer).

    Returns the initial node embedding and the per-layer transformer outputs,
    each shaped [S, l, v_dim]. The DACT encoder and the decoder only read these
    per solution, so they can be applied to any subset of rows afterwards.
    """
    import torch as th
    l = int(batch.l[0].item()) ; S = int(batch.n.sum().item())
    sc_indx = th.arange(S, dtype=th.long, device=batch.n.device).repeat_interleave(l, 0)
    vf = model.cyclic_embedding.forward_fe(batch.v[:, : model.vi_dim])
    v = th.cat((vf, batch.v[:, model.vi_dim :]), dim=1)
    (u, ez) = model.graph_embedding.forward(batch.u[:, : model.ui_dim], batch.u[:, model.ui_dim :], batch.e)
    layers = []
    u_ = u ; v_ = v
    for (ggcnn, trans) in zip(model.ggcnns, model.transs) :
        (u_, v_) = ggcnn.forward(batch.n, l, u_, v_, ez, batch.e, sc_indx)
        v_ = trans.forward(batch.n, l, u_, v_)
        layers.append(v_.view(S, l, -1))
    return v.view(S, l, -1), layers


def jump_rows(model, v0, layers, rows) :
    """Heat-map logits [len(rows), l*l] for the given solution indices."""
    import torch as th
    l = v0.shape[1]
    n = th.tensor([len(rows)], dtype=th.long, device=v0.device)
    lt = th.tensor([l], dtype=th.long, device=v0.device)
    _v = v0[rows].reshape(-1, v0.shape[-1])
    for (dact, v_layer) in zip(model.dacts, layers) :
        _v = dact.forward(n, lt, v_layer[rows].reshape(-1, v0.shape[-1]), _v)
    return model.decoder.forward(n, lt, layers[-1][rows].reshape(-1, v0.shape[-1]), _v)


def to_device(sample, device) :
    import torch as th
    from datastructures import Sample
    return Sample(n=th.from_numpy(sample.n).to(device), m=th.from_numpy(sample.m).to(device),
                  l=th.from_numpy(sample.l).to(device), s=sample.s, u_dim=sample.u_dim, v_dim=sample.v_dim,
                  u=th.from_numpy(sample.u.copy()).to(device), v=th.from_numpy(sample.v.copy()).to(device),
                  e=th.from_numpy(sample.e.copy()).to(device), i_ptr=None, n_arr=None, g_dst=None, m_bst=None, t=None)


def jump_one_row(model, sample, row, device) :
    """Heat-map of one solution, shape [l*l]. Same result as the stock call, row `row`."""
    import torch as th
    with th.no_grad() :
        (v0, layers) = jump_backbone(model, to_device(sample, device))
        return th.sigmoid(jump_rows(model, v0, layers, [row]))[0].cpu().numpy()


def hellinger_weights(references) :
    """Reference adjacency matrices [B, l*l] (bool) -> the arrays the stock selector uses."""
    import numpy as np
    ref = references.astype(np.uint8)
    norm = np.sqrt(np.sum(ref, axis=1, dtype=np.float32))
    norm = np.clip(norm[:, None] * norm[None, :], 1e-8, None)
    w_k = 1. / (1.e-8 + ((ref @ ref.T) / norm).sum(axis=1))
    # The stock code applies `~` to the uint8 array, which gives 254 / 255, not 0 / 1.
    return ref, ~ref, w_k


def hellinger_stock(predictions, references) :
    import numpy as np
    (ref, nref, w_k) = hellinger_weights(references)
    term_ones  = ((1. - np.sqrt(     predictions[:, np.newaxis, :])) * ( ref[np.newaxis, :, :])).sum(axis=-1)
    term_zeros = ((1. - np.sqrt(1. - predictions[:, np.newaxis, :])) * (nref[np.newaxis, :, :])).sum(axis=-1)
    return np.dot(np.sqrt(term_ones + term_zeros), w_k)


def hellinger_matmul(predictions, references) :
    import numpy as np
    (ref, nref, w_k) = hellinger_weights(references)
    term_ones  = (1. - np.sqrt(     predictions)) @ ref.T.astype(np.float32)
    term_zeros = (1. - np.sqrt(1. - predictions)) @ nref.T.astype(np.float32)
    return np.dot(np.sqrt(term_ones + term_zeros), w_k)


def jump_chunked_hellinger(model, sample, references, device, chunk=16) :
    """Most distant heat-map under the stock Hellinger rule, without holding S heat-maps.

    Returns (index of the chosen solution, its heat-map [l*l], distances [S]).
    """
    import numpy as np
    import torch as th
    (ref, nref, w_k) = hellinger_weights(references)
    ref_t  = th.from_numpy(ref.T.astype(np.float32)).to(device)
    nref_t = th.from_numpy(nref.T.astype(np.float32)).to(device)
    w_t    = th.from_numpy(w_k.astype(np.float32)).to(device)
    best = (-1.0, -1, None) ; dists = []
    with th.no_grad() :
        (v0, layers) = jump_backbone(model, to_device(sample, device))
        S = v0.shape[0]
        for start in range(0, S, chunk) :
            rows = list(range(start, min(S, start + chunk)))
            p = th.sigmoid(jump_rows(model, v0, layers, rows))
            d = th.sqrt((1. - th.sqrt(p)) @ ref_t + (1. - th.sqrt(1. - p)) @ nref_t) @ w_t
            dists.append(d.cpu().numpy())
            k = int(th.argmax(d).item())
            if float(d[k]) > best[0] :
                best = (float(d[k]), start + k, p[k].cpu().numpy())
    return best[1], best[2], np.concatenate(dists)


# ---------------------------------------------------------------------------
# Synthetic history
# ---------------------------------------------------------------------------
def synthetic_sample(S, N, B, seed=0) :
    """A history with B basins and S solutions of N nodes: B-1 chains and one active tree."""
    import numpy as np
    from datastructures import Sample, PARAM_UI_DIM, PARAM_UP_DIM, PARAM_VI_DIM, PARAM_VP_DIM, PARAM_NEDGES_TYPE
    rng = np.random.default_rng(seed)
    B = max(1, min(B, S))
    active = min(96, S - (B - 1))
    rest = S - active
    n = np.array([rest // (B - 1) + (1 if i < rest % (B - 1) else 0) for i in range(B - 1)] + [active] if B > 1 else [S], dtype=np.int64)
    edges = [] ; off = 0
    for (b, nb) in enumerate(n) :
        for i in range(1, nb) :
            parent = i - 1 if b < len(n) - 1 else int(rng.integers(0, i))
            edges.append((off + parent, off + i, int(rng.integers(0, PARAM_NEDGES_TYPE))))
        off += nb
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 3)
    return Sample(n=n, m=np.maximum(n - 1, 0), s=PARAM_NEDGES_TYPE, l=np.array([N]),
                  u_dim=PARAM_UI_DIM + PARAM_UP_DIM, v_dim=PARAM_VI_DIM + PARAM_VP_DIM,
                  u=rng.random((S, PARAM_UI_DIM + PARAM_UP_DIM), dtype=np.float32),
                  v=rng.random((S * N, PARAM_VI_DIM + PARAM_VP_DIM), dtype=np.float32),
                  e=e, i_ptr=None, n_arr=None, g_dst=None, m_bst=None, t=None)


def synthetic_references(B, N, seed=0) :
    """B random tours over N nodes as boolean adjacency matrices [B, N*N]."""
    import numpy as np
    rng = np.random.default_rng(seed)
    ref = np.zeros((B, N, N), dtype=bool)
    for b in range(B) :
        perm = rng.permutation(N)
        ref[b, perm, np.roll(perm, -1)] = True
    return ref.reshape(B, -1)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def load_models(problem_type, device_kind) :
    os.environ["COAGENTS_DEVICE"] = device_kind
    from inferance import build_load_model, build_load_E2E_model, deploy_model, resolve_device
    gpu_id = -1 if device_kind == "cpu" else 0
    model    = deploy_model(build_load_model(path_checkpoint=f"/{problem_type}/checkpoints/"), device_id=gpu_id)
    modelE2E = deploy_model(build_load_E2E_model(path_checkpoint=f"/{problem_type}/checkpointsE2E/"), device_id=gpu_id)
    return model.eval(), modelE2E.eval(), resolve_device(gpu_id), gpu_id


def cmd_peak(args) :
    import numpy as np
    import torch as th
    if args.threads > 0 :
        th.set_num_threads(args.threads)
    from inferance import model_inference, E2E_model_inference
    (model, modelE2E, device, gpu_id) = load_models(args.problem_type, args.device)
    sample = synthetic_sample(args.S, args.N, args.B)
    refs = synthetic_references(args.B, args.N)
    # Warm up on a tiny history so lazy allocations do not count as the peak.
    tiny = synthetic_sample(4, 11, 2)
    model_inference([tiny,], model, device_ids=[gpu_id,])
    E2E_model_inference([tiny,], modelE2E, device_ids=[gpu_id,])
    preds = None
    if args.variant.startswith("hellinger") :
        preds = np.random.default_rng(1).random((args.S, args.N * args.N), dtype=np.float32)

    def dev_peak() :
        if device.type == "cuda" : return th.cuda.max_memory_allocated() / 2**20
        if device.type == "mps"  : return th.mps.driver_allocated_memory() / 2**20
        return 0.0
    if device.type == "cuda" : th.cuda.reset_peak_memory_stats()
    base = rss_mb() ; base_dev = dev_peak()
    t0 = time.perf_counter()
    if   args.variant == "moves"        : model_inference([sample,], model, device_ids=[gpu_id,])
    elif args.variant == "jump"         : E2E_model_inference([sample,], modelE2E, device_ids=[gpu_id,])
    elif args.variant == "jump_row"     : jump_one_row(modelE2E, sample, args.S - 1, device)
    elif args.variant == "jump_chunk"   : jump_chunked_hellinger(modelE2E, sample, refs, device, chunk=args.chunk)
    elif args.variant == "hellinger"    : hellinger_stock(preds, refs)
    elif args.variant == "hellinger_mm" : hellinger_matmul(preds, refs)
    if device.type == "mps" : th.mps.synchronize()
    rec = {"variant": args.variant, "S": args.S, "N": args.N, "B": args.B, "device": device.type,
           "threads": th.get_num_threads(), "seconds": round(time.perf_counter() - t0, 3),
           "peak_rss_added_mb": round(rss_mb() - base, 1), "base_rss_mb": round(base, 1),
           "peak_device_added_mb": round(dev_peak() - base_dev, 1)}
    print("PEAK " + json.dumps(rec))


def cmd_sweep(args) :
    for variant in args.variants :
        for N in args.N :
            for S in args.S :
                cmd = [sys.executable, path.abspath(__file__), "peak", "--variant", variant, "--S", str(S), "--N", str(N),
                       "--B", str(args.B), "--device", args.device, "--threads", str(args.threads),
                       "--chunk", str(args.chunk), "-t", args.problem_type]
                out = subprocess.run(cmd, capture_output=True, text=True)
                line = [x for x in out.stdout.splitlines() if x.startswith("PEAK ")]
                if not line :
                    print(f"FAILED {variant} S={S} N={N}: {out.stderr.strip().splitlines()[-1:]}", flush=True)
                    continue
                print(line[0], flush=True)
                if args.out :
                    with open(args.out, "a") as f :
                        f.write(line[0][5:] + "\n")


def cmd_trace(args) :
    import numpy as np
    import torch as th
    import HyperHeuristic as HHmod
    from HyperHeuristic import HyperHeuristic
    from InstanceReader import InstanceReader
    random.seed(args.seed) ; np.random.seed(args.seed) ; th.manual_seed(args.seed)
    if args.threads > 0 :
        th.set_num_threads(args.threads)
    (model, modelE2E, device, gpu_id) = load_models(args.problem_type, args.device)
    records = [] ; jump_no = [0]

    def traced(kind, fn) :
        def wrapper(samples, *a, **k) :
            s = samples[0]
            t0 = time.perf_counter()
            r = fn(samples, *a, **k)
            records.append({"call": kind, "iter": alg.iter, "B": int(len(s.n)), "S": int(s.n.sum()),
                            "active": int(s.n[-1]), "basins": [int(x) for x in s.n],
                            "seconds": round(time.perf_counter() - t0, 4), "rss_mb": round(rss_mb(), 1)})
            if kind == "jump" and args.save_jumps :
                os.makedirs(args.save_jumps, exist_ok=True)
                state = {"sample": s, "data_dir": args.data_dir, "instance": args.instance,
                         "costs": [alg.history.get_cost(i) for i in range(len(alg.history))],
                         "t": [h.t for h in alg.history], "nodes": alg.history.NUMBER_NODES}
                with open(path.join(args.save_jumps, f"jump_{jump_no[0]:03d}.pkl"), "wb") as f :
                    pickle.dump(state, f)
                jump_no[0] += 1
            return r
        return wrapper

    HHmod.model_inference = traced("moves", HHmod.model_inference)
    e2e = HHmod.E2E_model_inference
    jump_traced = traced("jump", lambda samples, **k : e2e(test_samples=samples, **k))
    HHmod.E2E_model_inference = lambda test_samples, **k : jump_traced(test_samples, **k)

    data_dir = path.join(REPO, args.data_dir) if not path.isabs(args.data_dir) else args.data_dir
    inst = InstanceReader(path.join(data_dir, f"{args.instance}.txt"))
    inst.setDistanceType(True) ; inst.read() ; inst.BuildPyVRPData()
    alg = HyperHeuristic(inst, problem_type=args.problem_type, model=model, modelE2E=modelE2E, device_id=gpu_id, verbose=False)
    alg.setDelta(0.025) ; alg.setTimeLimit(args.time_limit) ; alg.setIterLimit(args.iters)
    alg.setSeed(args.seed) ; alg.setOutput(False)
    t0 = time.perf_counter()
    alg.solve(verbose=False)
    S = [r["S"] for r in records] ; jumps = [r for r in records if r["call"] == "jump"]
    old = [n for r in records[-1:] for n in r["basins"][:-1]]
    summary = {"instance": args.instance, "data_dir": args.data_dir, "iters": alg.iter, "calls": len(records),
               "jump_calls": len(jumps), "solve_s": round(time.perf_counter() - t0, 1),
               "S_max": max(S), "S_mean": round(float(np.mean(S)), 1), "S_last": S[-1], "B_last": records[-1]["B"],
               "purged_len_mean": round(float(np.mean(old)), 1) if old else None,
               "purged_len_max": max(old) if old else None,
               "S_at_jumps_max": max([r["S"] for r in jumps]) if jumps else None,
               "peak_rss_mb": round(rss_mb(), 1), "cost": round(alg.best.getTotalCost(), 4)}
    print("TRACE " + json.dumps(summary))
    if args.out :
        os.makedirs(path.dirname(path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "a") as f :
            f.write(json.dumps({"summary": summary}) + "\n")
            for r in records :
                f.write(json.dumps(r) + "\n")


def cmd_check(args) :
    import numpy as np
    import torch as th
    from inferance import E2E_model_inference, construct_routes_from_predictions, get_instance_settings
    from InstanceReader import InstanceReader
    (_, modelE2E, device, gpu_id) = load_models(args.problem_type, args.device)
    decoders = {}

    def decoder_for(data_dir, instance) :
        """Greedy route decoder for one instance; read once per (data_dir, instance)."""
        if (data_dir, instance) not in decoders :
            full_dir = path.join(REPO, data_dir) if not path.isabs(data_dir) else data_dir
            inst = InstanceReader(path.join(full_dir, f"{instance}.txt"))
            inst.setDistanceType(True) ; inst.read() ; inst.BuildPyVRPData()
            (DEM, SRV, TW, DIST, CAP, _) = get_instance_settings(inst)
            decoders[(data_dir, instance)] = lambda p, N : construct_routes_from_predictions(p.reshape(N, N), DEM, TW, SRV, DIST, CAP)
        return decoders[(data_dir, instance)]

    for fname in sorted(glob.glob(path.join(args.samples, "jump_*.pkl"))) :
        with open(fname, "rb") as f :
            st = pickle.load(f)
        (sample, N) = (st["sample"], st["nodes"])
        # The instance recorded by `trace` wins; -d / -i are only a fallback for old samples.
        decode = decoder_for(args.data_dir or st.get("data_dir", "dataset/MVMoE_data"),
                             args.instance or st.get("instance", "instance_0"))
        local_area = int(sample.n[:-1].sum())
        full = E2E_model_inference(test_samples=[sample,], model=modelE2E, device_ids=[gpu_id,])
        # Simple / beam selector: the best solution of the active basin.
        row = local_area + int(np.argmin(st["costs"][-1]))
        one = jump_one_row(modelE2E, sample, row, device)
        # Hellinger selector over every heat-map.
        refs = np.zeros((len(st["t"]), N, N), dtype=bool)
        for (i, (t, c)) in enumerate(zip(st["t"], st["costs"])) :
            tt = t[int(np.argmin(c)), :] ; a = tt[:-1] ; b = tt[1:] ; mask = (a != tt[0]) | (b != tt[0])
            refs[i, a[mask], b[mask]] = True
        refs = refs.reshape(len(st["t"]), -1)
        d_stock = hellinger_stock(full, refs)
        d_mm = hellinger_matmul(full, refs)
        (k, heat, d_chunk) = jump_chunked_hellinger(modelE2E, sample, refs, device, chunk=args.chunk)
        k_stock = int(np.argmax(d_stock))
        # What the stock rule responds to: compare with a boolean NOT of the references
        # and with the total mass of each heat-map.
        (ref, _, w_k) = hellinger_weights(refs)
        d_bool = np.dot(np.sqrt(((1. - np.sqrt(full)) @ ref.T.astype(np.float32))
                                + ((1. - np.sqrt(1. - full)) @ (1 - ref).T.astype(np.float32))), w_k)
        mass = (1. - np.sqrt(1. - full)).sum(axis=1)
        rec = {"file": path.basename(fname), "S": int(sample.n.sum()), "B": int(len(sample.n)),
               "row_maxdiff": float(np.abs(one - full[row]).max()),
               "row_same_routes": decode(one, N) == decode(full[row], N),
               "hellinger_matmul_relerr": float(np.abs(d_mm - d_stock).max() / np.abs(d_stock).max()),
               "hellinger_matmul_same_pick": int(np.argmax(d_mm)) == k_stock,
               "stock_pick_in_active_basin": k_stock >= local_area,
               "stock_pick_is_max_mass": k_stock == int(np.argmax(mass)),
               "boolean_not_same_pick": k_stock == int(np.argmax(d_bool)),
               "chunk_same_pick": k == k_stock,
               "chunk_maxdiff": float(np.abs(heat - full[k]).max()),
               "chunk_same_routes": decode(heat, N) == decode(full[k_stock], N)}
        print("CHECK " + json.dumps(rec), flush=True)
        if args.out :
            with open(args.out, "a") as f :
                f.write(json.dumps(rec) + "\n")


def main() :
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q) :
        q.add_argument("-t", "--problem_type", default="vrptw", choices=["vrptw", "cvrp"])
        q.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
        q.add_argument("--threads", type=int, default=4, help="torch CPU threads (0 = torch default)")
        q.add_argument("--chunk", type=int, default=16, help="solutions per chunk in jump_chunk")
        q.add_argument("--out", default="", help="append JSON records to this .jsonl file")

    q = sub.add_parser("peak") ; common(q)
    q.add_argument("--variant", required=True, choices=VARIANTS)
    q.add_argument("--S", type=int, default=700) ; q.add_argument("--N", type=int, default=101)
    q.add_argument("--B", type=int, default=32)

    q = sub.add_parser("sweep") ; common(q)
    q.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    q.add_argument("--S", type=int, nargs="+", default=[200, 700])
    q.add_argument("--N", type=int, nargs="+", default=[101])
    q.add_argument("--B", type=int, default=32)

    q = sub.add_parser("trace") ; common(q)
    q.add_argument("-d", "--data_dir", default="dataset/MVMoE_data")
    q.add_argument("-i", "--instance", default="instance_0")
    q = sub.add_parser("check") ; common(q)
    q.add_argument("-d", "--data_dir", default="", help="override the data set stored in the samples")
    q.add_argument("-i", "--instance", default="", help="override the instance stored in the samples")
    q = sub.choices["trace"]
    q.add_argument("--iters", type=int, default=600) ; q.add_argument("--time_limit", type=float, default=3600.0)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--save_jumps", default="", help="directory for pickled jump-time history samples")
    sub.choices["check"].add_argument("--samples", required=True, help="directory written by trace --save_jumps")

    args = p.parse_args()
    {"peak": cmd_peak, "sweep": cmd_sweep, "trace": cmd_trace, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__" :
    main()
