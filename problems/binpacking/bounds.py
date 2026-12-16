"""Lower bounds on the number of bins for oriented 2D bin packing.

    L0    continuous bound, ceil(total area / bin area)
    L1    Martello and Vigo (1998): items wider than W/2 cannot stand side by
          side, so their heights form a one-dimensional problem; the
          Martello-Toth L2 bound of that problem, and the same with the roles of
          width and height swapped
    L2    simplified Martello and Vigo style bound (not their published L2) for p <= W/2, q <= H/2: items
          larger than half the bin in both sides need a bin each; items with
          w >= p and h >= q fit neither beside nor above an item with
          w > W - p and h > H - q, so they go into the free area of the other
          big-item bins or into new bins
    DFF   Fekete and Schepers: for dual feasible functions f1 on widths and f2 on
          heights, ceil(sum f1(w_j) f2(h_j) / (W H)) is a bound. Families used:
          identity, U^eps (eps <= C/2) and u^(k) (k = 1..20), every pair

`lower_bound` returns the best value and the name of the bound that attains it.
"""
import math
import typing

import numpy as np
from numba import njit

EPS = 1e-9


def l0(inst) -> int :
    return int(math.ceil(int(inst.area.sum()) / (inst.W * inst.H)))


def mt_l2(sizes : np.ndarray, C : int) -> int :
    """Martello-Toth L2 bound for one-dimensional bin packing of `sizes` into capacity C."""
    s = np.asarray(sizes, np.int64)
    if len(s) == 0 : return 0
    best = 0
    for a in np.unique(np.concatenate(([0], s[2 * s <= C]))) :
        j1 = s > C - a
        j2 = (s <= C - a) & (2 * s > C)
        j3 = (2 * s <= C) & (s >= a)
        free = int(j2.sum()) * C - int(s[j2].sum())
        extra = max(0, math.ceil((int(s[j3].sum()) - free) / C))
        best = max(best, int(j1.sum() + j2.sum()) + extra)
    return best


def l1(inst) -> int :
    (w, h, W, H) = (inst.w, inst.h, inst.W, inst.H)
    return max(mt_l2(h[2 * w > W], H), mt_l2(w[2 * h > H], W))


@njit(cache=True)
def _l2_nb(w, h, W, H) :
    n = len(w)
    best = 0
    WH = W * H
    for p in range(1, W // 2 + 1) :
        for q in range(1, H // 2 + 1) :
            big = 0
            free = 0
            small = 0
            for j in range(n) :
                if 2 * w[j] > W and 2 * h[j] > H :
                    big += 1
                    if not (w[j] > W - p and h[j] > H - q) :
                        free += WH - w[j] * h[j]
                elif w[j] >= p and h[j] >= q and 2 * w[j] <= W and 2 * h[j] <= H :
                    small += w[j] * h[j]
            extra = small - free
            val = big + (0 if extra <= 0 else (extra + WH - 1) // WH)
            if val > best : best = val
    return best


def l2(inst) -> int :
    return int(_l2_nb(inst.w, inst.h, inst.W, inst.H))


def dff_family(x : np.ndarray, C : int, kmax : int = 20) -> typing.Tuple[ np.ndarray , typing.List[ str ] ] :
    """Values (members x items) of the dual feasible functions, scaled to C."""
    x = np.asarray(x, np.float64)
    rows = [x.copy()]
    names = ["id"]
    for e in range(1, C // 2 + 1) :
        rows.append(np.where(x > C - e, float(C), np.where(x >= e, x, 0.0)))
        names.append(f"U{e}")
    for k in range(1, kmax + 1) :
        t = (k + 1) * x / C
        integral = np.abs(t - np.round(t)) < EPS
        rows.append(np.where(integral, x, np.floor(t + EPS) * C / k))
        names.append(f"u{k}")
    return (np.array(rows), names)


def dff(inst) -> typing.Tuple[ int , str ] :
    (F1, n1) = dff_family(inst.w, inst.W)
    (F2, n2) = dff_family(inst.h, inst.H)
    # einsum, not matmul: the macOS BLAS raises spurious floating point warnings here
    S = np.einsum("aj,bj->ab", F1, F2) / (inst.W * inst.H)
    assert np.isfinite(S).all()
    (a, b) = np.unravel_index(np.argmax(S), S.shape)
    return (int(math.ceil(S[a, b] - EPS)), f"{n1[a]}x{n2[b]}")


def lower_bound(inst) -> typing.Tuple[ int , str , typing.Dict[ str , int ] ] :
    (d, dname) = dff(inst)
    vals = {"L0" : l0(inst), "L1" : l1(inst), "L2" : max(l2(inst), l1(inst)), "DFF" : d}
    best = max(vals.values())
    who = next(k for k in ("L0", "L1", "L2", "DFF") if vals[k] == best)
    return (best, who if who != "DFF" else f"DFF:{dname}", vals)
