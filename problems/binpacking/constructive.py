"""Constructive heuristics and their multi-start, for step P0 of the admission
gate and as the constructive reference of G1.

    blf   bottom-left fill, first fit, over an item order
    fff   finite first fit (Berkey and Wang): levels, items by nonincreasing
          height, each on the first level of the first bin where it fits
    fbs   finite best strip (Berkey and Wang): best-fit decreasing-height levels
          in a strip, then the levels into bins by best-fit decreasing height

Every solution is kept as (bin, order in bin) and re-decoded with bottom-left
fill, the representation the search works in. A level layout is re-decoded with
the items of each bin in level order; when bottom-left fill does not reproduce a
feasible bin from that order (or from the bin's items by nonincreasing height),
the solution is counted as not representable and not used.

`multistart` runs start 0.. with fixed deterministic orders first and random
ones after, and records the best bin count after every start with the CPU time
used, so the same function gives the reference at equal CPU later (G1).
"""
import time
import typing

import numpy as np

from problems.binpacking.decoder import Solution, check_layout, decode_bin, first_fit_nb

SORT_KEYS = ("height", "width", "area", "perimeter", "maxside")


def sort_order(inst, key : str, noise : float = 0.0, rng : typing.Optional[ np.random.Generator ] = None) -> np.ndarray :
    """Items by nonincreasing key (ties by the other side), keys scaled by U(1-noise, 1+noise)."""
    (w, h) = (inst.w.astype(np.float64), inst.h.astype(np.float64))
    k = {"height" : h + w / (inst.W + 1.0), "width" : w + h / (inst.H + 1.0), "area" : w * h,
         "perimeter" : w / inst.W + h / inst.H, "maxside" : np.maximum(w / inst.W, h / inst.H)}[key]
    if noise > 0 : k = k * rng.uniform(1 - noise, 1 + noise, size=len(k))
    return np.argsort(-k, kind="stable").astype(np.int64)


def blf(inst, order) -> Solution :
    n = inst.n
    (bin_of, xs, ys, rank) = (np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.int64))
    first_fit_nb(np.ascontiguousarray(order, np.int64), inst.w, inst.h, inst.W, inst.H, bin_of, xs, ys, rank)
    return Solution(bin_of, rank, xs, ys, origin="blf")


def _levels_fff(inst, order) :
    """Finite first fit: list of bins, each a list of levels [y, height, used width, items]."""
    bins = []
    for j in order :
        (wj, hj) = (int(inst.w[j]), int(inst.h[j]))
        done = False
        for levels in bins :
            for lev in levels :
                if lev[2] + wj <= inst.W and hj <= lev[1] :
                    lev[3].append(j) ; lev[2] += wj ; done = True ; break
            if done : break
            top = levels[-1][0] + levels[-1][1]
            if top + hj <= inst.H :
                levels.append([top, hj, wj, [j]]) ; done = True ; break
        if not done : bins.append([[0, hj, wj, [j]]])
    return [[lev[3] for lev in levels] for levels in bins]


def _levels_fbs(inst, order) :
    """Finite best strip: best-fit levels in a strip, then levels into bins best fit by height."""
    levels = []          # [height, used width, items]
    for j in order :
        (wj, hj) = (int(inst.w[j]), int(inst.h[j]))
        best = -1
        for (i, lev) in enumerate(levels) :
            if lev[1] + wj <= inst.W and hj <= lev[0] and (best < 0 or lev[1] > levels[best][1]) : best = i
        if best >= 0 :
            levels[best][1] += wj ; levels[best][2].append(j)
        else : levels.append([hj, wj, [j]])
    bins = []            # [used height, levels]
    for lev in sorted(levels, key=lambda l : -l[0]) :
        best = -1
        for (i, b) in enumerate(bins) :
            if b[0] + lev[0] <= inst.H and (best < 0 or b[0] > bins[best][0]) : best = i
        if best >= 0 :
            bins[best][0] += lev[0] ; bins[best][1].append(lev[2])
        else : bins.append([lev[0], [lev[2]]])
    return [b[1] for b in bins]


def from_levels(inst, bins, origin : str) -> typing.Optional[ Solution ] :
    """Re-decodes a level layout with bottom-left fill; None if some bin fails."""
    n = inst.n
    (bin_of, rank, xs, ys) = (np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.int64))
    for (b, levels) in enumerate(bins) :
        items = [j for lev in levels for j in lev]
        for order in (items, sorted(items, key=lambda j : (-inst.h[j], -inst.w[j]))) :
            (ok, bx, by) = decode_bin(inst, order)
            if ok : break
        if not ok : return None
        for (k, j) in enumerate(order) :
            bin_of[j] = b ; rank[j] = k ; xs[j] = bx[k] ; ys[j] = by[k]
    return Solution(bin_of, rank, xs, ys, origin=origin)


def fff(inst, order) -> typing.Optional[ Solution ] :
    return from_levels(inst, _levels_fff(inst, order), "fff")


def fbs(inst, order) -> typing.Optional[ Solution ] :
    return from_levels(inst, _levels_fbs(inst, order), "fbs")


def level_bins(inst, order, kind : str) -> int :
    """Bins of the level layout itself, before re-decoding (for the representability count)."""
    return len(_levels_fff(inst, order) if kind == "fff" else _levels_fbs(inst, order))


def start_plan(i : int) -> typing.Tuple[ str , str , float ] :
    """(heuristic, sort key, noise) of start i: the 3 x 5 deterministic starts
    first, then random starts cycling over heuristics and keys with noise 0.2,
    and every fourth random start a uniformly random order for blf."""
    heur = ("blf", "fbs", "fff")
    det = len(heur) * len(SORT_KEYS)
    if i < det : return (heur[i // len(SORT_KEYS)], SORT_KEYS[i % len(SORT_KEYS)], 0.0)
    r = i - det
    if r % 4 == 3 : return ("blf", "random", 1.0)
    return (heur[r % 3], SORT_KEYS[(r // 3) % len(SORT_KEYS)], 0.2)


def multistart(inst, starts : int, seed : int, lower : int = 0, check : bool = True, seconds : float = 0.) -> typing.Dict :
    """Runs `starts` constructive starts (stopping early when one reaches `lower`,
    or when `seconds` of CPU are used, if given).

    Returns the best solution, its bin count, the best count after each start
    with the cumulative CPU seconds, the best count per heuristic, and how many
    level layouts did not survive re-decoding (with how many bins they had)."""
    rng = np.random.default_rng(seed)
    t0 = time.process_time()
    best = None
    curve = []
    per_heur = {}
    lost = {"fff" : 0, "fbs" : 0}
    lost_better = 0
    for i in range(starts) :
        (heur, key, noise) = start_plan(i)
        order = rng.permutation(inst.n).astype(np.int64) if key == "random" else sort_order(inst, key, noise, rng)
        sol = blf(inst, order) if heur == "blf" else (fff if heur == "fff" else fbs)(inst, order)
        if sol is None :
            lost[heur] += 1
            if best is not None and level_bins(inst, order, heur) < best.bins : lost_better += 1
        else :
            if check : check_layout(inst, sol.bin_of, sol.xs, sol.ys)
            per_heur[heur] = min(per_heur.get(heur, 10 ** 9), sol.bins)
            if best is None or sol.bins < best.bins : best = sol
        curve.append((i + 1, time.process_time() - t0, best.bins if best is not None else None))
        if best is not None and best.bins <= lower : break
        if seconds and time.process_time() - t0 >= seconds : break
    return {"best" : best, "bins" : best.bins, "curve" : curve, "per_heur" : per_heur, "lost" : lost,
            "lost_better" : lost_better, "cpu" : time.process_time() - t0, "starts_run" : len(curve)}
