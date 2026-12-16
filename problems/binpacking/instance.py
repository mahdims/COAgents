"""Oriented two-dimensional bin packing instances (2BP|O|F): rectangles of
integer width and height, no rotation, identical W x H bins, minimise the number
of bins.

The generator follows the ten standard classes. Classes 1 to 6 are those of
Berkey and Wang (1987), with item sides drawn uniformly from an integer range:

    class  sides      bin
    1      [1, 10]    10 x 10
    2      [1, 10]    30 x 30
    3      [1, 35]    40 x 40
    4      [1, 35]   100 x 100
    5      [1, 100]  100 x 100
    6      [1, 100]  300 x 300

Classes 7 to 10 are those of Martello and Vigo (1998), in 100 x 100 bins, mixing
four item types:

    type 1   w in [2W/3, W],  h in [1, H/2]
    type 2   w in [1, W/2],   h in [2H/3, H]
    type 3   w in [W/2, W],   h in [H/2, H]
    type 4   w in [1, W/2],   h in [1, H/2]

Class 7 draws type 1 with probability 0.7 and each other type with 0.1; classes
8, 9 and 10 do the same with types 2, 3 and 4 as the main type.

Generated instances use their own seed ranges, one per split, as for job shop
(training/jssp/instances.py), so splits never share an instance. Decisions use
the dev split. Published benchmark files are for reporting only.
"""
import math
import typing

import numpy as np

BW_CLASSES = {1 : (10, 10), 2 : (10, 30), 3 : (35, 40), 4 : (35, 100), 5 : (100, 100), 6 : (100, 300)}
CLASSES = tuple(range(1, 11))

SPLITS = {"train" : 10_000_000, "heldout" : 20_000_000, "dev" : 30_000_000, "milestone" : 40_000_000}


class BPPInstance :
    def __init__(self, w : typing.Sequence[ int ], h : typing.Sequence[ int ], W : int, H : int, name : str = "bpp") -> None :
        self.w = np.ascontiguousarray(w, dtype=np.int64)
        self.h = np.ascontiguousarray(h, dtype=np.int64)
        assert self.w.shape == self.h.shape and self.w.ndim == 1
        assert (self.w >= 1).all() and (self.h >= 1).all()
        assert (self.w <= W).all() and (self.h <= H).all() , "an item is larger than the bin"
        self.W = int(W)
        self.H = int(H)
        self.n = len(self.w)
        self.name = name

    @property
    def area(self) -> np.ndarray :
        return self.w * self.h


def _mv_item(rng : np.random.Generator, kind : int, W : int, H : int) -> typing.Tuple[ int , int ] :
    if kind == 1 : return (int(rng.integers(math.ceil(2 * W / 3), W + 1)), int(rng.integers(1, H // 2 + 1)))
    if kind == 2 : return (int(rng.integers(1, W // 2 + 1)), int(rng.integers(math.ceil(2 * H / 3), H + 1)))
    if kind == 3 : return (int(rng.integers(math.ceil(W / 2), W + 1)), int(rng.integers(math.ceil(H / 2), H + 1)))
    return (int(rng.integers(1, W // 2 + 1)), int(rng.integers(1, H // 2 + 1)))


def generate_class(cls : int, n : int, seed : int) -> BPPInstance :
    """An instance of class 1 to 10 with n items."""
    rng = np.random.default_rng(seed)
    if cls in BW_CLASSES :
        (side, bin_side) = BW_CLASSES[cls]
        w = rng.integers(1, side + 1, size=n)
        h = rng.integers(1, side + 1, size=n)
        return BPPInstance(w, h, bin_side, bin_side, name=f"gen_c{cls}_n{n}_s{seed}")
    assert cls in (7, 8, 9, 10) , cls
    (W, H) = (100, 100)
    main = cls - 6
    probs = np.full(4, 0.1)
    probs[main - 1] = 0.7
    kinds = rng.choice(4, size=n, p=probs) + 1
    items = [_mv_item(rng, int(k), W, H) for k in kinds]
    return BPPInstance([a for (a, _) in items], [b for (_, b) in items], W, H, name=f"gen_c{cls}_n{n}_s{seed}")


def seed_of(split : str, cls : int, n : int, index : int) -> int :
    """Seed of instance `index` of a class and size; each (split, class, size) owns 10,000 seeds."""
    sizes = {100 : 0, 200 : 1, 500 : 2, 50 : 3, 1000 : 4}
    assert 0 <= index < 10_000 and cls in CLASSES and n in sizes , (cls, n, index)
    return SPLITS[split] + (cls * 10 + sizes[n]) * 10_000 + index


def generate(split : str, cls : int, n : int, index : int) -> BPPInstance :
    return generate_class(cls, n, seed_of(split, cls, n, index))


def read_bpp(path : str) -> BPPInstance :
    """Reader for the Bologna 2BP library format: n, then W H, then one 'w h' per line."""
    with open(path) as f :
        nums = [int(t) for t in f.read().split()]
    n = nums[0]
    (W, H) = nums[1:3]
    rest = nums[3:3 + 2 * n]
    return BPPInstance(rest[0::2], rest[1::2], W, H, name=path.rsplit("/", 1)[-1])
