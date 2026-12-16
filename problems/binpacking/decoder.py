"""Bottom-left fill: the one placement rule that turns an ordered bin into a
layout and decides whether the bin is feasible.

Each item, in order, goes to the lowest feasible position in the bin, the
leftmost among the lowest. The candidate points are x in {0} and the right edges
of placed items, y in {0} and their top edges: an item at the lowest-leftmost
feasible position can slide neither down nor left, so it touches the floor or a
top edge below it and the wall or a right edge to its left. The rule is exact,
not a skyline approximation, so items fill holes.

A solution of the search is the assignment of items to bins plus the order of
the items in each bin; `decode_bin` makes the layout, and `check_layout` checks
any layout independently (inside the bin, no overlap).
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _place(px, py, pw, ph, m, w, h, W, H) :
    """Lowest, then leftmost feasible (x, y) for a w x h item among m placed
    rectangles; (-1, -1) if it does not fit."""
    best_x = -1
    best_y = -1
    for iy in range(m + 1) :
        y = 0 if iy == m else py[iy] + ph[iy]
        if y + h > H : continue
        if best_y >= 0 and y > best_y : continue
        for ix in range(m + 1) :
            x = 0 if ix == m else px[ix] + pw[ix]
            if x + w > W : continue
            if best_y >= 0 and y == best_y and x >= best_x : continue
            ok = True
            for k in range(m) :
                if x < px[k] + pw[k] and px[k] < x + w and y < py[k] + ph[k] and py[k] < y + h :
                    ok = False
                    break
            if ok :
                best_x = x
                best_y = y
    return best_x, best_y


@njit(cache=True)
def decode_bin_nb(order, w, h, W, H, xs, ys) :
    """Places items `order` in turn; writes positions to xs, ys (indexed by the
    position in `order`). Returns the number placed: len(order) when feasible."""
    m = len(order)
    px = np.empty(m, np.int64)
    py = np.empty(m, np.int64)
    pw = np.empty(m, np.int64)
    ph = np.empty(m, np.int64)
    for t in range(m) :
        j = order[t]
        (x, y) = _place(px, py, pw, ph, t, w[j], h[j], W, H)
        if x < 0 : return t
        px[t] = x ; py[t] = y ; pw[t] = w[j] ; ph[t] = h[j]
        xs[t] = x ; ys[t] = y
    return m


def decode_bin(inst, order) :
    """(feasible, xs, ys) for the items of one bin in the given order."""
    order = np.ascontiguousarray(order, dtype=np.int64)
    xs = np.zeros(len(order), np.int64)
    ys = np.zeros(len(order), np.int64)
    k = decode_bin_nb(order, inst.w, inst.h, inst.W, inst.H, xs, ys)
    return (k == len(order), xs, ys)


@njit(cache=True)
def first_fit_nb(order, w, h, W, H, bin_of, xs, ys, rank) :
    """Bottom-left fill, first fit: each item of `order` goes to the first open
    bin where bottom-left fill places it, else to a new bin. Writes the bin,
    position and rank inside its bin of every item; returns the number of bins.
    The rank is the bin's item order, which decodes back to the same layout."""
    n = len(order)
    cnt = np.zeros(n, np.int64)
    free = np.zeros(n, np.int64)
    members = np.empty((n, n), np.int64)
    bx = np.empty((n, n), np.int64)
    by = np.empty((n, n), np.int64)
    bw = np.empty((n, n), np.int64)
    bh = np.empty((n, n), np.int64)
    nb = 0
    for t in range(n) :
        j = order[t]
        a = w[j] * h[j]
        placed = False
        for b in range(nb) :
            if free[b] < a : continue
            (x, y) = _place(bx[b], by[b], bw[b], bh[b], cnt[b], w[j], h[j], W, H)
            if x >= 0 :
                k = cnt[b]
                bx[b, k] = x ; by[b, k] = y ; bw[b, k] = w[j] ; bh[b, k] = h[j]
                members[b, k] = j
                cnt[b] = k + 1
                free[b] -= a
                bin_of[j] = b ; xs[j] = x ; ys[j] = y ; rank[j] = k
                placed = True
                break
        if not placed :
            b = nb
            nb += 1
            bx[b, 0] = 0 ; by[b, 0] = 0 ; bw[b, 0] = w[j] ; bh[b, 0] = h[j]
            members[b, 0] = j
            cnt[b] = 1
            free[b] = W * H - a
            bin_of[j] = b ; xs[j] = 0 ; ys[j] = 0 ; rank[j] = 0
    return nb


def check_layout(inst, bin_of, xs, ys) -> None :
    """Raises if an item is outside its bin or two items of a bin overlap."""
    (w, h) = (inst.w, inst.h)
    assert (xs >= 0).all() and (ys >= 0).all()
    assert (xs + w <= inst.W).all() and (ys + h <= inst.H).all() , "item outside the bin"
    for b in np.unique(bin_of) :
        idx = np.flatnonzero(bin_of == b)
        x0 = xs[idx] ; x1 = x0 + w[idx] ; y0 = ys[idx] ; y1 = y0 + h[idx]
        ov = (x0[:, None] < x1[None, :]) & (x0[None, :] < x1[:, None]) & (y0[:, None] < y1[None, :]) & (y0[None, :] < y1[:, None])
        np.fill_diagonal(ov, False)
        assert not ov.any() , f"overlap in bin {b}"


class Solution :
    """Item-to-bin assignment plus the item order in each bin (rank), with the
    layout bottom-left fill gives for that order."""
    def __init__(self, bin_of, rank, xs, ys, origin : str = "") :
        self.bin_of = np.asarray(bin_of, np.int64)
        self.rank = np.asarray(rank, np.int64)
        self.xs = np.asarray(xs, np.int64)
        self.ys = np.asarray(ys, np.int64)
        self.origin = origin

    @property
    def bins(self) -> int :
        return int(len(np.unique(self.bin_of)))

    def bin_orders(self) :
        """Item order of every bin, bins numbered 0.. in first-item order."""
        out = {}
        for j in np.lexsort((self.rank, self.bin_of)) :
            out.setdefault(int(self.bin_of[j]), []).append(int(j))
        return list(out.values())


def redecode(inst, sol : Solution) -> bool :
    """True when every bin of `sol`, in its stored order, decodes feasibly with
    bottom-left fill to exactly the stored layout."""
    for order in sol.bin_orders() :
        (ok, xs, ys) = decode_bin(inst, order)
        if not ok : return False
        if not (np.array_equal(xs, sol.xs[order]) and np.array_equal(ys, sol.ys[order])) : return False
    return True
