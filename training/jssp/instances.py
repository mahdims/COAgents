"""Generated job shop instances for training and decisions, kept apart from the
benchmarks.

Instances are Taillard-style (`problems.jssp.instance.generate_taillard`). Each
split owns a range of seeds, as on routing, so the splits cannot share an
instance:

    train       10,000,000 and up   training data
    heldout     20,000,000 and up   held-out labels during training
    dev         30,000,000 and up   decisions: controllers, jumps, adapter choices
    milestone   40,000,000 and up   only at milestones (section 7 of the
                                    shared-modules plan)

The published benchmarks in dataset/jssp (Taillard, classic) are for reporting
only. `check_not_benchmark` refuses a generated instance whose times and machine
orders equal one of them.
"""
import functools
import glob
import hashlib
import os
import typing

import numpy as np

from problems.jssp.instance import JSSPInstance, generate_taillard, read_orlib

SPLITS = {"train" : 10_000_000, "heldout" : 20_000_000, "dev" : 30_000_000, "milestone" : 40_000_000}
SPLIT_SIZE = 10_000_000
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BENCHMARKS = os.path.join(REPO, "dataset", "jssp")


def instance_hash(inst : JSSPInstance) -> str :
    """Hash of the size, times and machine orders."""
    key = np.concatenate(([inst.n, inst.m], np.asarray(inst.times, np.int64).ravel(), np.asarray(inst.machines, np.int64).ravel()))
    return hashlib.sha1(key.astype(np.int64).tobytes()).hexdigest()


@functools.lru_cache(maxsize=1)
def benchmark_hashes() -> typing.FrozenSet[ str ] :
    """Hashes of every instance file under dataset/jssp."""
    paths = sorted(glob.glob(os.path.join(BENCHMARKS, "*", "*.txt")))
    assert paths , f"no benchmark instances under {BENCHMARKS}"
    return frozenset(instance_hash(read_orlib(p)) for p in paths)


def check_not_benchmark(inst : JSSPInstance) -> None :
    if instance_hash(inst) in benchmark_hashes() :
        raise RuntimeError(f"generated instance {inst.name} equals a benchmark instance")


def seed_of(split : str, index : int) -> int :
    assert 0 <= index < SPLIT_SIZE , index
    return SPLITS[split] + index


def generate(split : str, n : int, m : int, index : int) -> JSSPInstance :
    """Instance `index` of a split at size n x m, checked against the benchmarks."""
    inst = generate_taillard(n, m, seed_of(split, index))
    check_not_benchmark(inst)
    return inst


def parse_name(name : str) -> typing.Optional[ typing.Tuple[ int , int , int ] ] :
    """(n, m, seed) for a generated instance name 'gen_<n>x<m>_s<seed>', else None."""
    if not name.startswith("gen_") : return None
    (size, seed) = name[4:].split("_s")
    (n, m) = size.split("x")
    return (int(n), int(m), int(seed))


def split_of(seed : int) -> str :
    for (split, base) in SPLITS.items() :
        if base <= seed < base + SPLIT_SIZE : return split
    raise ValueError(f"seed {seed} is in no split")
