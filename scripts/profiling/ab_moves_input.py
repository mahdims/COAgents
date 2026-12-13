"""A/B test: does restricting what the moves model sees change solution quality?

The moves model is called on the whole search history every iteration, although
only its predictions for the active basin are used. Feeding it the active basin
alone is much cheaper, but it is not output-identical with the released weights:
`simple_normalized_aggregation` in model/layerMaskedBlockTransformer.py pools the
per-customer rows with `arange(N).repeat(l)` while the rows are ordered solution by
solution (`repeat_interleave` order), so the pooled vector of one solution mixes rows
of all solutions in the sample, including other basins.

Variants (same instances, same seeds, fixed iteration budget, no early stop):
    stock         unmodified
    active        moves model sees only the active basin, pooling as released
    fixed         full history, pooling index changed to repeat_interleave
    fixed_active  both
A `+jcache` suffix on any variant also caches the jump network per basin: its output
for a basin does not depend on the other basins, so heat-maps of purged historical
basins are computed once and only new or changed basins are run (e.g. `active+jcache`).

Usage (repo root):
    python scripts/profiling/ab_moves_input.py -n 16 --procs 8 --out ab_moves.json
Slurm arrays: `--task i --ntasks n` runs every n-th (instance, seed, variant) job,
`--seeds 2` runs each instance with several seeds, `--device cuda` runs on the GPU.
Every job gets a fresh process, so variant patches never leak between jobs.
A variant name ending in `_rep` (e.g. `stock_rep`) runs exactly like its base and is used
for repeat-run (A/A) determinism checks. Each result carries `traj`, the best cost found
so far each time it improves, as [solutions stored, seconds since start, best cost].
"""
import argparse, json, os, sys, time
import multiprocessing as mp

VARIANTS = ("stock", "active", "fixed", "fixed_active")


def worker(job):
    k, seed_id, variant, a = job
    seed = a.seed + 1000003 * seed_id + k
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import numpy as np, torch as th
    th.set_num_threads(a.threads)
    import random
    random.seed(seed)
    import profile_inference as P
    P.DEVICE = th.device(a.device)
    import check_block_independence as Cb
    import layerMaskedBlockTransformer as L
    HHmod, INF = P.HHmod, P.INF

    if variant.startswith("fixed"):
        def aggregation(n, l, z_nheads, z):
            z = th.nn.functional.normalize(z.view(z.size(0), z_nheads, -1), p=2, dim=-1, eps=1e-12).view(z.size(0), -1)
            idx = th.arange(n.sum(), dtype=th.long, device=z.device).repeat_interleave(l)
            return th.zeros(n.sum(), z.shape[-1], dtype=z.dtype, device=z.device).index_add(0, idx, z, alpha=1. / float(l))
        L.simple_normalized_aggregation = aggregation

    if variant.endswith("_rep"):
        variant = variant[:-len("_rep")]
        rep = True
    else:
        rep = False
    P.install_timers()
    traj, best, t_start = [], [float("inf")], [None]
    upd = P.HISTmod.HistoryHH.update
    def update_logged(self, vertex, heuristic, sample):
        if t_start[0] is None: t_start[0] = time.perf_counter()
        c = float(sample.u[0, 0])
        if c < best[0]:
            best[0] = c
            traj.append((len(traj_calls), round(time.perf_counter() - t_start[0], 3), c))
        traj_calls.append(1)
        return upd(self, vertex, heuristic, sample)
    traj_calls = []
    P.HISTmod.HistoryHH.update = update_logged
    if variant.endswith("+jcache"):
        variant_base = variant[:-len("+jcache")]
        full_jump = HHmod.E2E_model_inference
        cache = {}
        def cached_jump(test_samples, model, device_ids=None):
            s = test_samples[0]
            outs, live = [], set()
            for b in range(len(s.n)):
                sb, n0, n1 = Cb.block(s, b)
                key = (sb.u.tobytes(), sb.v.tobytes(), sb.e.tobytes())
                live.add(key)
                if key not in cache:
                    cache[key] = full_jump([sb], model)
                outs.append(cache[key])
            for key in list(cache):
                if key not in live: del cache[key]
            return np.concatenate(outs, axis=0)
        HHmod.E2E_model_inference = cached_jump
    else:
        variant_base = variant
    if variant_base.endswith("active"):
        full_inference = HHmod.model_inference
        def active_inference(batches, model, device_ids=None):
            s = batches[0]
            N = int(s.n.sum()); S = s.s
            sb, n0, n1 = Cb.block(s, len(s.n) - 1)
            o = full_inference([sb], model)[0]
            k_ = n1 - n0
            out = np.zeros(N + N * S, dtype=o.dtype)   # historical basins are masked by the caller anyway
            out[n0:n1] = o[:k_]
            out[N + n0 * S: N + n1 * S] = o[k_:]
            return [out]
        HHmod.model_inference = active_inference

    np.random.seed(seed % 2**32)
    th.manual_seed(seed)
    model = INF.build_load_model(f"/{a.problem_type}/checkpoints/").to(P.DEVICE).eval()
    modelE2E = INF.build_load_E2E_model(f"/{a.problem_type}/checkpointsE2E/").to(P.DEVICE).eval()
    with open(os.path.join(a.data_dir, "BestObj.json")) as f:
        bks = json.load(f)[f"instance_{k}"]["cost"]
    r = P.run_instance(f"instance_{k}", a.data_dir, a.problem_type, model, modelE2E,
                       bks if a.bks_stop else None, a.iters, 1e9, seed)
    if rep: variant = variant + "_rep"
    r.update(traj=traj, n_solutions=len(traj_calls))
    r.update(variant=variant, instance=k, seed_id=seed_id, seed=seed, device=a.device, bks=bks, gap_bks=(r["cost"] - bks) / bks,
             t_moves=P.T["nn.moves.forward"], t_jump=P.T["nn.jump.forward"], t_heur=P.T["heur.total"],
             t_beam=P.T["jump.beam_search"])
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--data_dir", default="./dataset/MVMoE_data/")
    ap.add_argument("-t", "--problem_type", default="vrptw")
    ap.add_argument("-n", "--n_instances", type=int, default=16)
    ap.add_argument("--first", type=int, default=100)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--bks_stop", action="store_true", help="stop at 0.1%% gap to the best-known cost, as in RunHH")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--out", default="ab_moves.json")
    a = ap.parse_args()
    jobs = [(k, sd, v, a) for k in range(a.first, a.first + a.n_instances)
            for sd in range(a.seeds) for v in a.variants.split(",")]
    jobs = jobs[a.task::a.ntasks]
    if os.path.exists(a.out):   # resume: skip jobs already in the output file
        with open(a.out) as f:
            done = {(r["instance"], r["seed_id"], r["variant"]) for r in json.load(f)["results"]}
        jobs = [j for j in jobs if (j[0], j[1], j[2]) not in done]
    res = []
    if os.path.exists(a.out):
        with open(a.out) as f:
            res = json.load(f)["results"]
    with mp.get_context("spawn").Pool(a.procs, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(worker, jobs):
            res.append(r)
            print("{variant:13s} instance_{instance}: gap {gap_bks:.2%} wall {wall:.0f}s".format(**r), flush=True)
            with open(a.out, "w") as f:
                json.dump(dict(args={k: v for k, v in vars(a).items()}, results=res), f)
    print(f"\n{'variant':13s} {'mean gap':>9s} {'mean wall s':>12s} {'moves nn s':>11s} {'jump nn s':>10s} {'heur s':>7s} {'beam s':>7s}")
    for v in a.variants.split(","):
        rs = [r for r in res if r["variant"] == v]
        if not rs: continue
        m = lambda key: sum(r[key] for r in rs) / len(rs)
        print(f"{v:13s} {m('gap_bks'):9.2%} {m('wall'):12.1f} {m('t_moves'):11.1f} {m('t_jump'):10.1f} {m('t_heur'):7.1f} {m('t_beam'):7.1f}")
