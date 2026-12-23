"""Distilled move network for improve sites (round 10, B'). A small per-solution MLP with one basin-level
mixing layer, run in numpy. It reads the same active-basin sample as the move network
(HyperHeuristic.activeBasinInference) and returns scores in the same layout: n node scores, then n x S
move scores, all positive, so predictMove's masks and argmax are unchanged. The argmax of node x move
is the argmax of the student's pair logit a_i + b_ij.

Weights are an .npz written by scripts/fir/r10s/train_student.py: mu, sd (feature normalisation), W1, b1,
W2, b2, Wm, bm (mixing), wa, ba (node head), Wb, bb (move head).
"""
import numpy as np

N_MOVES = 19
N_FEAT = 16 + 2 + 12 + N_MOVES + N_MOVES + 2


def featurize(sample) -> np.ndarray:
    """Per-solution features of a one-basin sample (n, u, v, e as in activeBasinInference's `active`):
    u (16); cost relative to the basin minimum (%) and cost rank; mean and max over customers of the 6
    customer features of v; one-hot of the move that created the solution; moves already tried from it;
    basin size and number of children."""
    n = int(np.asarray(sample.n).sum()); l = int(np.asarray(sample.l).reshape(-1)[0]); S = int(sample.s)
    if S != N_MOVES:
        raise ValueError(f"student weights expect {N_MOVES} moves per solution, the adapter gives {S}: "
                         "they are trained for the routing problems only")
    u = np.asarray(sample.u, dtype=np.float32)
    vi = np.asarray(sample.v, dtype=np.float32).reshape(n, l, -1)[:, :, :6]
    c = u[:, 0]; cmin = c.min()
    rel = 100.0 * (c - cmin) / (abs(cmin) + 1e-9)
    rank = np.argsort(np.argsort(c, kind="stable"), kind="stable") / max(1, n - 1)
    e = np.asarray(sample.e)
    inc = np.zeros((n, S), np.float32); tried = np.zeros((n, S), np.float32); kids = np.zeros(n, np.float32)
    if e.size:
        inc[e[:, 1], e[:, 2]] = 1.0; tried[e[:, 0], e[:, 2]] = 1.0; np.add.at(kids, e[:, 0], 1.0)
    return np.concatenate([u, rel[:, None], rank[:, None], vi.mean(1), vi.max(1), inc, tried,
                           np.full((n, 1), n / 96.0, np.float32), kids[:, None]], axis=1).astype(np.float32)


class Student:
    def __init__(self, path: str):
        w = np.load(path)
        self.w = {k: w[k].astype(np.float32) for k in w.files}

    def logits(self, X: np.ndarray):
        w = self.w
        x = (X - w["mu"]) / w["sd"]
        h = np.maximum(x @ w["W1"] + w["b1"], 0.0)
        h = np.maximum(h @ w["W2"] + w["b2"], 0.0)
        g = np.repeat(h.mean(0, keepdims=True), h.shape[0], 0)
        h = h + np.maximum(np.concatenate([h, g], 1) @ w["Wm"] + w["bm"], 0.0)
        return h @ w["wa"] + w["ba"], h @ w["Wb"] + w["bb"]          # (n,), (n, S)

    def __call__(self, sample) -> np.ndarray:
        a, b = self.logits(featurize(sample))
        a = np.exp(np.maximum(a - a.max(), -40.0)); b = np.exp(np.maximum(b - b.max(), -40.0))   # product stays above float32 underflow
        return np.concatenate([a, b.reshape(-1)]).astype(np.float32)
