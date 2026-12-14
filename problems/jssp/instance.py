"""Job shop instances: readers for the Taillard and OR-Library formats, and a
Taillard-style random generator.

An instance has n jobs and m machines. Job j visits machine machines[j, k] at
its k-th operation for times[j, k] time units. Operation ids are j * m + k.
"""
import typing

import numpy as np


class JSSPInstance :
    def __init__(self, times : np.ndarray, machines : np.ndarray, name : str = "jssp") -> None :
        times = np.asarray(times, dtype=np.int64) ; machines = np.asarray(machines, dtype=np.int64)
        assert times.shape == machines.shape and times.ndim == 2 , "times and machines must both be n x m"
        (n, m) = times.shape
        for j in range(n) :
            assert sorted(machines[j].tolist()) == list(range(m)) , f"job {j} must visit every machine once"
        assert (times >= 0).all() , "processing times must not be negative (orb07 has a zero)"
        self.name     = name
        self.n        = n
        self.m        = m
        self.times    = times
        self.machines = machines
        # Lower bound: the longer of the longest job and the most loaded machine
        machine_load  = np.zeros(m, dtype=np.int64)
        np.add.at(machine_load, machines.ravel(), times.ravel())
        self.lower_bound = int(max(times.sum(axis=1).max(), machine_load.max()))
        # Remaining work of each job from its k-th operation on (MWKR)
        self.work_remaining = np.ascontiguousarray(np.cumsum(times[:, ::-1], axis=1)[:, ::-1])
        # Flat views by operation id, and the operation of job j on machine i
        self.p    = np.ascontiguousarray(times.ravel())
        self.mach = np.ascontiguousarray(machines.ravel())
        self.op_id = np.empty((m, n), dtype=np.int64)
        for j in range(n) :
            self.op_id[machines[j], j] = j * m + np.arange(m)

    def op_rank(self, sequence : np.ndarray) -> np.ndarray :
        """Rank of every operation in its machine's sequence."""
        rank = np.empty(self.n * self.m, dtype=np.int64)
        rank[self.op_id[np.arange(self.m)[:, None], sequence]] = np.arange(self.n)[None, :]
        return rank

    def info(self) -> str :
        return f"Job shop instance {self.name}: {self.n} jobs x {self.m} machines, lower bound {self.lower_bound}"


def generate_taillard(n : int, m : int, seed : int, low : int = 1, high : int = 99) -> JSSPInstance :
    """Random instance in the style of Taillard (1993): uniform integer times in
    [low, high] and a uniformly random machine order per job. Uses NumPy's
    generator, not Taillard's own LCG, so it does not reproduce the published set.
    The generator is keyed on (seed, n, m), so sizes that share a seed share no times."""
    rng = np.random.default_rng([seed, n, m])
    times = rng.integers(low, high + 1, size=(n, m))
    machines = np.stack([rng.permutation(m) for _ in range(n)])
    return JSSPInstance(times, machines, name=f"gen_{n}x{m}_s{seed}")


def _numbers(path : str) -> typing.List[ int ] :
    # Lines starting with '#' are comments (JSPLIB headers)
    with open(path) as f :
        return [int(x) for line in f if not line.lstrip().startswith("#") for x in line.split()]


def read_taillard(path : str) -> JSSPInstance :
    """Taillard format: 'n m', then an n x m matrix of times, then an n x m matrix
    of machines numbered from 1. Header lines with extra numbers (seeds, bounds)
    are not supported; strip them first."""
    values = _numbers(path)
    (n, m) = values[:2]
    assert len(values) == 2 + 2 * n * m , f"{path}: expected {2 + 2 * n * m} numbers, found {len(values)}"
    times = np.asarray(values[2 : 2 + n * m]).reshape(n, m)
    machines = np.asarray(values[2 + n * m :]).reshape(n, m) - 1
    return JSSPInstance(times, machines, name=path.rsplit("/", 1)[-1])


def read_orlib(path : str) -> JSSPInstance :
    """OR-Library format: 'n m', then n lines of m (machine, time) pairs, machines from 0."""
    values = _numbers(path)
    (n, m) = values[:2]
    assert len(values) == 2 + 2 * n * m , f"{path}: expected {2 + 2 * n * m} numbers, found {len(values)}"
    pairs = np.asarray(values[2:]).reshape(n, m, 2)
    return JSSPInstance(pairs[:, :, 1], pairs[:, :, 0], name=path.rsplit("/", 1)[-1])
