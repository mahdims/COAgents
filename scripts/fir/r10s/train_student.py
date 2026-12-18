"""Train the improve-site student (model/student.py) on collect.py snapshots: KL to the teacher's masked pair
softmax at temperature T (times T^2) plus cross-entropy on the teacher's pick. Split by instance (k % 10 == 0
held out). CPU or one GPU.

python train_student.py --data DIR --out student.npz [--epochs 12] [--hidden 64] [--T 2] [--device cpu|cuda]

Prints per epoch: train loss, held-out top-1 agreement with the teacher's pick, held-out KL. Writes the weights
in the layout model/student.py reads, and <out>.json with the metrics.
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch as th
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--T", type=float, default=2.0); ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--batch", type=int, default=256); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args(); th.set_num_threads(a.threads); th.manual_seed(0); rng = np.random.default_rng(0)

snaps = {"train": [], "val": []}
for f in sorted(glob.glob(os.path.join(a.data, "snap_*.npz"))):
    d = np.load(f); off = np.concatenate([[0], np.cumsum(d["n"])])
    split = "val" if int(d["k"]) % 10 == 0 else "train"
    for i in range(len(d["n"])):
        r = slice(off[i], off[i + 1])
        snaps[split].append((d["X"][r].astype(np.float32), d["L"][r], d["T"][r].astype(np.float32), tuple(int(x) for x in d["pick"][i]), int(d["stratum"])))
print({k: len(v) for k, v in snaps.items()}, "snapshots", flush=True)
Xall = np.concatenate([s[0] for s in snaps["train"]]); mu = Xall.mean(0); sd = np.maximum(Xall.std(0), 1e-3)
S = snaps["train"][0][1].shape[1]; Fd = Xall.shape[1]; H = a.hidden; dev = th.device(a.device)


class Net(th.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = th.nn.Linear(Fd, H); self.l2 = th.nn.Linear(H, H); self.lm = th.nn.Linear(2 * H, H)
        self.ha = th.nn.Linear(H, 1); self.hb = th.nn.Linear(H, S)
        self.register_buffer("mu", th.tensor(mu)); self.register_buffer("sd", th.tensor(sd))
    def forward(self, X, M):                      # X (B, n, F), M (B, n) valid rows
        h = F.relu(self.l2(F.relu(self.l1((X - self.mu) / self.sd))))
        g = (h * M[..., None]).sum(1, keepdim=True) / M.sum(1, keepdim=True)[..., None]
        h = h + F.relu(self.lm(th.cat([h, g.expand_as(h)], -1)))
        return self.ha(h).squeeze(-1), self.hb(h)  # (B, n), (B, n, S)


def batches(data, shuffle):
    idx = np.argsort([s[0].shape[0] for s in data], kind="stable")      # bucket by basin size
    chunks = [idx[i:i + a.batch] for i in range(0, len(idx), a.batch)]
    if shuffle: rng.shuffle(chunks)
    for ch in chunks:
        n = max(data[j][0].shape[0] for j in ch); B = len(ch)
        X = np.zeros((B, n, Fd), np.float32); M = np.zeros((B, n), np.float32); L = np.zeros((B, n, S), bool)
        T = np.full((B, n, S), -1e4, np.float32); P = np.zeros(B, np.int64)
        for b, j in enumerate(ch):
            x, l, t, (pn, pm), _ = data[j]; k = x.shape[0]
            X[b, :k] = x; M[b, :k] = 1; L[b, :k] = l; T[b, :k] = t; P[b] = pn * S + pm
        yield (th.tensor(X, device=dev), th.tensor(M, device=dev), th.tensor(L, device=dev), th.tensor(T, device=dev), th.tensor(P, device=dev))


def losses(net, X, M, L, T):
    A, Bm = net(X, M); z = (A[..., None] + Bm).masked_fill(~L, -1e9).flatten(1)
    t = T.masked_fill(~L, -1e9).flatten(1)
    pt = F.softmax(t / a.T, -1)
    kl = (pt * (F.log_softmax(t / a.T, -1) - F.log_softmax(z / a.T, -1))).sum(-1) * a.T ** 2
    return z, kl


net = Net().to(dev); opt = th.optim.Adam(net.parameters(), lr=a.lr)
sched = th.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
hist = []
for ep in range(a.epochs):
    net.train(); t0 = time.time(); tl = []
    for X, M, L, T, P in batches(snaps["train"], True):
        z, kl = losses(net, X, M, L, T)
        loss = kl.mean() + F.cross_entropy(z, P)
        opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
    sched.step(); net.eval(); agree = n = 0; kls = []
    with th.no_grad():
        for X, M, L, T, P in batches(snaps["val"], False):
            z, kl = losses(net, X, M, L, T); agree += int((z.argmax(-1) == P).sum()); n += len(P); kls.append(kl.sum().item())
    rec = {"epoch": ep, "train_loss": float(np.mean(tl)), "val_top1": agree / max(1, n), "val_kl": sum(kls) / max(1, n), "s": round(time.time() - t0, 1)}
    hist.append(rec); print(rec, flush=True)

sdict = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
np.savez(a.out, mu=mu, sd=sd, W1=sdict["l1.weight"].T, b1=sdict["l1.bias"], W2=sdict["l2.weight"].T, b2=sdict["l2.bias"],
         Wm=sdict["lm.weight"].T, bm=sdict["lm.bias"], wa=sdict["ha.weight"].T[:, 0], ba=sdict["ha.bias"][0], Wb=sdict["hb.weight"].T, bb=sdict["hb.bias"])
json.dump({"args": vars(a), "snapshots": {k: len(v) for k, v in snaps.items()}, "history": hist}, open(a.out + ".json", "w"), indent=1)
# parity: the numpy student gives the torch logits
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "model"))
from student import Student
st = Student(a.out); x, l, t, p, _ = snaps["val"][0] if snaps["val"] else snaps["train"][0]
na, nb = st.logits(x)
with th.no_grad():
    ta, tb = net(th.tensor(x[None], device=dev), th.ones((1, x.shape[0]), device=dev))
print("numpy/torch max abs diff", float(max(np.abs(na - ta[0].cpu().numpy()).max(), np.abs(nb - tb[0].cpu().numpy()).max())))
