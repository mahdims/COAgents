"""Check that both networks treat PSG basins (blocks) independently at inference.

If true, the output for the active basin does not depend on the historical basins,
so (a) the moves model only needs the active basin, (b) heat-maps of purged
historical basins can be computed once and cached, and (c) basins of *different
instances* can be concatenated in one forward pass.

For every model call made during a real solve, this script recomputes the output
on each basin alone and reports the largest absolute difference to the full pass,
plus how long the full pass and the active-only pass take.

Usage (repo root):  python scripts/profiling/check_block_independence.py --iters 300
"""
import argparse, json, os, sys, time
import numpy as np, torch as th

sys.path.insert(0, os.path.dirname(__file__))
import profile_inference as P   # sets cwd / sys.path, provides device-agnostic inference
from datastructures import Sample

HHmod, INF = P.HHmod, P.INF
STATS = dict(moves=dict(maxdiff=0.0, argmax_same=0, calls=0, t_full=0.0, t_active=0.0),
             jump=dict(maxdiff=0.0, calls=0, t_full=0.0, t_active=0.0))


def block(s, b):
    """Extract basin b of a concatenated Sample as a stand-alone Sample."""
    n0 = int(s.n[:b].sum()); n1 = n0 + int(s.n[b])
    m0 = int(s.m[:b].sum()); m1 = m0 + int(s.m[b])
    l = int(np.asarray(s.l).reshape(-1)[0])
    e = s.e[m0:m1].copy(); e[:, :2] -= n0
    return Sample(n=s.n[b:b + 1].copy(), m=s.m[b:b + 1].copy(), l=np.array([l]), s=s.s, u_dim=s.u_dim, v_dim=s.v_dim,
                  u=s.u[n0:n1].copy(), v=s.v[n0 * l:n1 * l].copy(), e=e,
                  i_ptr=None, n_arr=None, g_dst=None, m_bst=None, t=None), n0, n1


def fwd(model, s, sigmoid=False):
    with th.no_grad():
        t0 = time.perf_counter()
        o = model.forward(P._to_dev(s))
        if sigmoid: o = th.sigmoid(o)
        o = o.cpu().numpy()
        return o, time.perf_counter() - t0


def moves_inference(batches, model, device_ids=None):
    s = batches[0]; N = int(s.n.sum())
    full, tf = fwd(model, s)
    st = STATS["moves"]; st["calls"] += 1; st["t_full"] += tf
    fn, fe = full[:N], full[N:].reshape(N, -1)
    for b in range(len(s.n)):
        if s.n[b] == 0: continue
        sb, n0, n1 = block(s, b)
        ob, tb = fwd(model, sb)
        k = n1 - n0
        d = max(np.abs(ob[:k] - fn[n0:n1]).max(), np.abs(ob[k:].reshape(k, -1) - fe[n0:n1]).max())
        st["maxdiff"] = max(st["maxdiff"], float(d))
        if b == len(s.n) - 1:
            st["t_active"] += tb
            a = fn[n0:n1, None] * fe[n0:n1]; c = ob[:k, None] * ob[k:].reshape(k, -1)
            st["argmax_same"] += int(np.argmax(a) == np.argmax(c))
    return [full]


def jump_inference(test_samples, model, device_ids=None):
    s = test_samples[0]
    full, tf = fwd(model, s, sigmoid=True)
    st = STATS["jump"]; st["calls"] += 1; st["t_full"] += tf
    for b in range(len(s.n)):
        if s.n[b] == 0: continue
        sb, n0, n1 = block(s, b)
        ob, tb = fwd(model, sb, sigmoid=True)
        st["maxdiff"] = max(st["maxdiff"], float(np.abs(ob - full[n0:n1]).max()))
        if b == len(s.n) - 1: st["t_active"] += tb
    return full


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--data_dir", default="./dataset/MVMoE_data/")
    ap.add_argument("-t", "--problem_type", default="vrptw")
    ap.add_argument("-i", "--instance", default="instance_0")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    P.DEVICE = th.device(a.device)
    os.environ["COAGENTS_DEVICE"] = a.device
    model = INF.build_load_model(f"/{a.problem_type}/checkpoints/").to(P.DEVICE).eval()
    modelE2E = INF.build_load_E2E_model(f"/{a.problem_type}/checkpointsE2E/").to(P.DEVICE).eval()
    HHmod.model_inference = moves_inference
    JUMPmod = sys.modules.get("problems.vrp") if hasattr(sys.modules.get("problems.vrp"), "E2E_heatmap_function") else HHmod
    JUMPmod.E2E_model_inference = jump_inference
    heatmap_function = JUMPmod.E2E_heatmap_function
    def checked_heatmap_function(sample, model, device_ids=None):
        jump_inference([sample], model)          # per-basin check on the full output
        return heatmap_function(sample, model, device_ids=[-1 if P.DEVICE.type == "cpu" else 0])
    JUMPmod.E2E_heatmap_function = checked_heatmap_function
    r = P.run_instance(a.instance, a.data_dir, a.problem_type, model, modelE2E, None, a.iters, 1e9, 1234)
    print(json.dumps(dict(run=r, stats=STATS), indent=1))
