"""2D bin packing for the search loop: solution, search key, the eight moves of
section 11.4 of docs/ideas/shared-modules-plan.md, and the kick jump.

A solution is the list of bins, each the ordered list of its items. A bin is
feasible when bottom-left fill (problems/binpacking/decoder.py) places all its
items in that order, and every bin of a solution is kept feasible. When a move
changes a bin's items, a feasible order is looked for among: the old order with
new items appended, and the items by nonincreasing height, width and area
(`Packer.order`); the deep variant also tries random orders. Results are cached
by order, and cache lookups count in the CPU of the move like any other work.

Search key: bins + t with t in [0, 1), smaller is better:
    "minfill"  t = fill of the weakest bin (as a share of the bin area)
    "sqfill"   t = 1 - mean of the squared fills
Both move when items leave a weak bin for a fuller one. The number of bins is
the metric; the key only steers the search.

Moves, each a first-improvement descent on the key that stops at a local
optimum or after its evaluation cap. Sources are the SOURCES weakest bins.
    0  relocate      one item to another bin
    1  swap          two items between bins
    2  swap 2-1      two items of a weak bin against one smaller item
    3  empty         move every item of a weak bin to other bins (fullest first)
    4  reorder       relocate with the target bin's order searched (random orders)
    5  block         a block of small items of a weak bin against one large item
    6  merge-split   repack a weak bin with another bin into one or two bins
    7  ruin          ruin a weak bin and one or two others, reinsert fullest first
"""
import random
import typing

import numpy as np

from problems.binpacking.decoder import decode_bin_nb, first_fit_nb
from problems.binpacking.constructive import blf, sort_order, SORT_KEYS

MOVE_NAMES = ("relocate", "swap", "swap21", "empty", "reorder", "block", "mergesplit", "ruin")
SOURCES = 3          # weakest bins used as move sources
EVAL_CAP = 400       # bin packings tried per move call at most
DEEP_ORDERS = 8      # random orders tried by the deep packer
KICK_TRIES = 4       # reinsertion orders tried by the local kick


class Packing :
    """Bins as ordered item lists, with their filled areas."""
    __slots__ = ("bins", "fill")

    def __init__(self, bins : typing.List[ typing.List[ int ] ], fill : typing.List[ int ]) -> None :
        self.bins = bins ; self.fill = fill

    def copy(self) -> "Packing" :
        return Packing([list(b) for b in self.bins], list(self.fill))

    @property
    def n_bins(self) -> int :
        return len(self.bins)


class Packer :
    """Feasibility of bin orders through bottom-left fill, cached by order."""
    def __init__(self, inst, cache_limit : int = 400_000) -> None :
        self.inst = inst ; self.cache = {} ; self.cache_limit = cache_limit
        self.xs = np.empty(inst.n, np.int64) ; self.ys = np.empty(inst.n, np.int64)
        self.decodes = 0 ; self.lookups = 0
        a = inst.area
        self.keys = {"h" : -(inst.h * (inst.W + 1) + inst.w), "w" : -(inst.w * (inst.H + 1) + inst.h), "a" : -a}

    def fits(self, order : typing.Sequence[ int ]) -> bool :
        t = tuple(order)
        self.lookups += 1
        r = self.cache.get(t)
        if r is None :
            if len(self.cache) >= self.cache_limit : self.cache.clear()
            self.decodes += 1
            arr = np.fromiter(t, np.int64, len(t))
            r = decode_bin_nb(arr, self.inst.w, self.inst.h, self.inst.W, self.inst.H, self.xs, self.ys) == len(t)
            self.cache[t] = r
        return r

    def order(self, base : typing.Sequence[ int ], extra : typing.Sequence[ int ] = (), rng : typing.Optional[ random.Random ] = None,
              deep : bool = False) -> typing.Optional[ typing.List[ int ] ] :
        """A feasible order of base + extra, or None. base keeps its order first."""
        items = list(base) + list(extra)
        if not items : return []
        if self.fits(items) : return items
        for k in ("h", "w", "a") :
            key = self.keys[k]
            o = sorted(items, key=lambda j : key[j])
            if self.fits(o) : return o
        if deep and rng is not None :
            for _ in range(DEEP_ORDERS) :
                o = list(items) ; rng.shuffle(o)
                if self.fits(o) : return o
        return None


class BinPackingAdapter :
    """Moves, key and jump for one instance (the loop is scripts/binpacking/gate.py)."""
    def __init__(self, inst, key : str = "sqfill", kick : str = "local", eval_cap : int = EVAL_CAP, bounded = ()) -> None :
        self.inst = inst ; self.key_kind = key ; self.kick_kind = kick ; self.eval_cap = eval_cap
        # Moves applied once per call (one improving change) instead of to a local optimum
        self.bounded = set(bounded)
        self.area = inst.area.astype(np.int64).tolist()
        self.cap = inst.W * inst.H
        self.packer = Packer(inst)
        self.n_moves = len(MOVE_NAMES)
        self.rng = random.Random(0)
        self.moves = (self.relocate, self.swap, self.swap21, self.empty, self.reorder, self.block, self.mergesplit, self.ruin)

    # Solutions
    def from_assignment(self, bin_of, rank) -> Packing :
        bins = {}
        for j in np.lexsort((rank, bin_of)) : bins.setdefault(int(bin_of[j]), []).append(int(j))
        bl = list(bins.values())
        return Packing(bl, [sum(self.area[j] for j in b) for b in bl])

    def initial_solution(self) -> Packing :
        """Best bottom-left fill over the five sorted orders (the deterministic part of the P0 multi-start)."""
        best = None
        for k in SORT_KEYS :
            s = blf(self.inst, sort_order(self.inst, k))
            if best is None or s.bins < best.bins : best = s
        return self.from_assignment(best.bin_of, best.rank)

    def is_feasible(self, sol : Packing) -> bool :
        seen = sorted(j for b in sol.bins for j in b)
        if seen != list(range(self.inst.n)) : return False
        xs = np.empty(self.inst.n, np.int64) ; ys = np.empty(self.inst.n, np.int64)
        for b in sol.bins :
            if not b : return False
            if decode_bin_nb(np.array(b, np.int64), self.inst.w, self.inst.h, self.inst.W, self.inst.H, xs, ys) != len(b) : return False
        return True

    # Key
    def key_of(self, fills : typing.Sequence[ int ]) -> float :
        nb = len(fills)
        if self.key_kind == "minfill" :
            return nb + 0.999 * min(fills) / self.cap
        return nb + 0.999 * (1. - sum((f / self.cap) ** 2 for f in fills) / nb)

    def search_key(self, sol : Packing) -> float :
        return self.key_of(sol.fill)

    def _key_after(self, sol : Packing, changes : typing.Dict[ int , typing.List[ int ] ], new_bins : typing.Sequence[ typing.List[ int ] ] = ()) -> float :
        fills = [f for (b, f) in enumerate(sol.fill) if b not in changes]
        fills += [sum(self.area[j] for j in items) for items in list(changes.values()) + list(new_bins)]
        return self.key_of([f for f in fills if f > 0])

    def try_change(self, sol : Packing, changes : typing.Dict[ int , typing.List[ int ] ], new_bins : typing.Sequence[ typing.List[ int ] ] = (),
                   key : typing.Optional[ float ] = None, deep : bool = False) -> bool :
        """Applies the change (bin -> new item list, plus new bins) if it lowers the key
        and every changed bin has a feasible order. Item lists of changed bins keep
        their surviving items' order first."""
        if key is None : key = self.search_key(sol)
        if self._key_after(sol, changes, new_bins) >= key - 1e-12 : return False
        orders = {}
        for (b, items) in changes.items() :
            keep = [j for j in sol.bins[b] if j in set(items)]
            add = [j for j in items if j not in set(keep)]
            o = self.packer.order(keep, add, self.rng, deep)
            if o is None : return False
            orders[b] = o
        extra = []
        for items in new_bins :
            o = self.packer.order(items, (), self.rng, deep)
            if o is None : return False
            extra.append(o)
        for (b, o) in orders.items() :
            sol.bins[b] = o ; sol.fill[b] = sum(self.area[j] for j in o)
        for o in extra :
            sol.bins.append(o) ; sol.fill.append(sum(self.area[j] for j in o))
        if any(not b for b in sol.bins) :
            keep = [i for (i, b) in enumerate(sol.bins) if b]
            sol.bins = [sol.bins[i] for i in keep] ; sol.fill = [sol.fill[i] for i in keep]
        return True

    def weak_bins(self, sol : Packing, k : int = SOURCES) -> typing.List[ int ] :
        return sorted(range(sol.n_bins), key=lambda b : sol.fill[b])[:k]

    def apply_move(self, move : int, sol : Packing, rng : random.Random) -> None :
        self.rng = rng
        self.moves[move](sol)

    def _descend(self, sol : Packing, scan) -> None :
        """Repeats scan (which returns True on an improvement) until none or the cap."""
        self.evals = 0
        while self.evals < self.eval_cap and scan(sol) : pass

    def _targets(self, sol : Packing, src : int, need : int) -> typing.List[ int ] :
        """Bins other than src with at least `need` free area, fullest first, ties at random."""
        r = self.rng
        cand = [b for b in range(sol.n_bins) if b != src and self.cap - sol.fill[b] >= need]
        cand.sort(key=lambda b : (-sol.fill[b], r.random()))
        return cand

    # 0 relocate, 4 reorder
    def _relocate_scan(self, sol : Packing, deep : bool) -> bool :
        key = self.search_key(sol)
        for s in self.weak_bins(sol) :
            items = list(sol.bins[s]) ; self.rng.shuffle(items)
            for j in items :
                for b in self._targets(sol, s, self.area[j]) :
                    self.evals += 1
                    if self.evals > self.eval_cap : return False
                    if self.try_change(sol, {s : [i for i in sol.bins[s] if i != j], b : sol.bins[b] + [j]}, key=key, deep=deep) : return True
        return False

    def relocate(self, sol : Packing) -> None :
        self._descend(sol, lambda s : self._relocate_scan(s, False))

    def reorder(self, sol : Packing) -> None :
        self._descend(sol, lambda s : self._relocate_scan(s, True))

    # 1 swap
    def _swap_scan(self, sol : Packing) -> bool :
        key = self.search_key(sol)
        for s in self.weak_bins(sol) :
            items = list(sol.bins[s]) ; self.rng.shuffle(items)
            for i in items :
                for b in self._targets(sol, s, 1) :
                    free = self.cap - sol.fill[b]
                    others = [j for j in sol.bins[b] if self.area[j] < self.area[i] <= self.area[j] + free]
                    self.rng.shuffle(others)
                    for j in others[:4] :
                        self.evals += 1
                        if self.evals > self.eval_cap : return False
                        ch = {s : [x for x in sol.bins[s] if x != i] + [j], b : [x for x in sol.bins[b] if x != j] + [i]}
                        if self.try_change(sol, ch, key=key) : return True
        return False

    def swap(self, sol : Packing) -> None :
        self._descend(sol, self._swap_scan)

    # 2 swap 2-1: two items of a weak bin against one smaller item of a fuller bin
    def _swap21_scan(self, sol : Packing) -> bool :
        key = self.search_key(sol)
        for s in self.weak_bins(sol) :
            items = sol.bins[s]
            if len(items) < 2 : continue
            pairs = [(a, c) for (k, a) in enumerate(items) for c in items[k + 1:]]
            self.rng.shuffle(pairs)
            for (a, c) in pairs[:12] :
                pa = self.area[a] + self.area[c]
                for b in self._targets(sol, s, 1) :
                    free = self.cap - sol.fill[b]
                    cands = [j for j in sol.bins[b] if self.area[j] < pa <= self.area[j] + free]
                    if not cands : continue
                    j = cands[self.rng.randrange(len(cands))]
                    self.evals += 1
                    if self.evals > self.eval_cap : return False
                    ch = {s : [x for x in items if x not in (a, c)] + [j], b : [x for x in sol.bins[b] if x != j] + [a, c]}
                    if self.try_change(sol, ch, key=key) : return True
        return False

    def swap21(self, sol : Packing) -> None :
        self._descend(sol, self._swap21_scan)

    # 3 empty a weak bin
    def _empty_scan(self, sol : Packing) -> bool :
        for s in self.weak_bins(sol) :
            items = sorted(sol.bins[s], key=lambda j : -self.area[j])
            changes = {}
            for j in items :
                placed = False
                for b in self._targets(sol, s, self.area[j]) :
                    cur = changes.get(b, sol.bins[b])
                    if self.cap - sum(self.area[x] for x in cur) < self.area[j] : continue
                    self.evals += 1
                    o = self.packer.order(cur, [j])
                    if o is not None :
                        changes[b] = o ; placed = True ; break
                if not placed or self.evals > self.eval_cap : break
            else :
                changes[s] = []
                if self.try_change(sol, changes) : return True
            if self.evals > self.eval_cap : return False
        return False

    def empty(self, sol : Packing) -> None :
        (self._once if 3 in self.bounded else self._descend)(sol, self._empty_scan)

    # 5 block of small items against one large item
    def _block_scan(self, sol : Packing) -> bool :
        key = self.search_key(sol)
        for s in self.weak_bins(sol) :
            for b in self._targets(sol, s, 0)[:12] :
                free = self.cap - sol.fill[b]
                for big in sorted(sol.bins[b], key=lambda j : -self.area[j])[:3] :
                    small = [j for j in sol.bins[s] if self.area[j] < self.area[big]]
                    self.rng.shuffle(small)
                    block = [] ; tot = 0
                    for j in small :
                        if tot + self.area[j] <= self.area[big] + free :
                            block.append(j) ; tot += self.area[j]
                        if tot > self.area[big] : break
                    if len(block) < 2 or tot <= self.area[big] : continue
                    self.evals += 1
                    if self.evals > self.eval_cap : return False
                    ch = {s : [x for x in sol.bins[s] if x not in block] + [big], b : [x for x in sol.bins[b] if x != big] + block}
                    if self.try_change(sol, ch, key=key) : return True
        return False

    def block(self, sol : Packing) -> None :
        self._descend(sol, self._block_scan)

    # 6 merge two bins and split them again
    def _subset_ff(self, items : typing.List[ int ], order_key : str) -> typing.List[ typing.List[ int ] ] :
        """Bottom-left fill first fit of `items` in the given order ('random' shuffles)."""
        if order_key == "random" :
            o = list(items) ; self.rng.shuffle(o)
        else :
            key = self.packer.keys[order_key] ; o = sorted(items, key=lambda j : key[j])
        arr = np.array(o, np.int64) ; n = len(o)
        (bin_of, xs, ys, rank) = (np.empty(self.inst.n, np.int64), np.empty(self.inst.n, np.int64), np.empty(self.inst.n, np.int64), np.empty(self.inst.n, np.int64))
        nb = first_fit_nb(arr, self.inst.w, self.inst.h, self.inst.W, self.inst.H, bin_of, xs, ys, rank)
        bins = [[] for _ in range(nb)]
        for j in sorted(o, key=lambda j : (bin_of[j], rank[j])) : bins[bin_of[j]].append(j)
        self.evals += 1
        return bins

    def _mergesplit_scan(self, sol : Packing) -> bool :
        key = self.search_key(sol)
        for s in self.weak_bins(sol) :
            partners = [b for b in range(sol.n_bins) if b != s] ; self.rng.shuffle(partners)
            for b in partners[:6] :
                items = sol.bins[s] + sol.bins[b]
                for ok in ("h", "a", "random", "random") :
                    if self.evals > self.eval_cap : return False
                    split = self._subset_ff(items, ok)
                    if len(split) > 2 : continue
                    ch = {s : split[0], b : split[1] if len(split) == 2 else []}
                    if self.try_change(sol, ch, key=key) : return True
        return False

    def _once(self, sol : Packing, scan) -> None :
        self.evals = 0
        scan(sol)

    def mergesplit(self, sol : Packing) -> None :
        (self._once if 6 in self.bounded else self._descend)(sol, self._mergesplit_scan)

    # 7 ruin and recreate two or three bins
    def _ruin_scan(self, sol : Packing) -> bool :
        key = self.search_key(sol)
        for _ in range(4) :
            if self.evals > self.eval_cap : return False
            s = self.weak_bins(sol, 1)[0]
            others = [b for b in range(sol.n_bins) if b != s]
            ruined = [s] + self.rng.sample(others, min(len(others), self.rng.choice((1, 2))))
            pool = sorted((j for b in ruined for j in sol.bins[b]), key=lambda j : (-self.area[j], self.rng.random()))
            changes = {b : [] for b in ruined}
            left = []
            for j in pool :
                # The evaluation cap also holds inside one reinsertion (from 2026-12-22)
                if self.evals > self.eval_cap : return False
                placed = False
                for b in self._targets(sol, -1, self.area[j]) :
                    if b in ruined : continue
                    cur = changes.get(b, sol.bins[b])
                    if self.cap - sum(self.area[x] for x in cur) < self.area[j] : continue
                    self.evals += 1
                    o = self.packer.order(cur, [j])
                    if o is not None :
                        changes[b] = o ; placed = True ; break
                if not placed : left.append(j)
            new_bins = self._subset_ff(left, "a") if left else []
            # reuse the ruined bins' slots for the new bins
            for (k, b) in enumerate(ruined) : changes[b] = new_bins[k] if k < len(new_bins) else []
            if self.try_change(sol, changes, new_bins[len(ruined):], key=key) : return True
        return False

    def ruin(self, sol : Packing) -> None :
        (self._once if 7 in self.bounded else self._descend)(sol, self._ruin_scan)

    # Jump: kick
    def kick(self, sol : Packing, rng : random.Random, share : float = 0.2) -> Packing :
        """The level-zero jump. "local" (default): ruin the weakest bin and one or two
        random bins, reinsert their items into random bins that take them, best of
        KICK_TRIES reinsertion orders by (bins, key); a landing with more bins than
        sol is kept only if every try has more. "share": ruin a random share of the
        bins (the first version)."""
        self.rng = rng
        if self.kick_kind == "share" :
            k = max(2, int(round(share * sol.n_bins)))
            return self._ruin_random(sol, rng, set(rng.sample(range(sol.n_bins), min(k, sol.n_bins))))
        weak = self.weak_bins(sol, 1)[0]
        others = [b for b in range(sol.n_bins) if b != weak]
        ruined = {weak} | set(rng.sample(others, min(len(others), rng.choice((1, 2)))))
        best = None
        for _ in range(KICK_TRIES) :
            land = self._ruin_random(sol, rng, ruined)
            score = (land.n_bins, self.search_key(land))
            if best is None or score < best[0] : best = (score, land)
            if land.n_bins <= sol.n_bins : break
        return best[1]

    def _ruin_random(self, sol : Packing, rng : random.Random, ruined) -> Packing :
        """Items of the ruined bins, in random order, go to the first bin (in random
        order) that takes them, the rest to new bins."""
        out = sol.copy()
        pool = [j for b in ruined for j in out.bins[b]] ; rng.shuffle(pool)
        bins = [list(b) for (i, b) in enumerate(out.bins) if i not in ruined]
        fill = [sum(self.area[j] for j in b) for b in bins]
        left = []
        for j in pool :
            order = list(range(len(bins))) ; rng.shuffle(order)
            for b in order :
                if self.cap - fill[b] < self.area[j] : continue
                o = self.packer.order(bins[b], [j])
                if o is not None :
                    bins[b] = o ; fill[b] += self.area[j] ; break
            else : left.append(j)
        if left :
            for nb in self._subset_ff(left, "random") :
                bins.append(nb) ; fill.append(sum(self.area[j] for j in nb))
        return Packing(bins, fill)
