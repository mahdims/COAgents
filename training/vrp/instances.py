"""Random CVRP and VRPTW instances in the repository's text format.

CVRP follows Kool et al. (2019), the recipe of the NeuOpt test sets: depot and
customers uniform in the unit square, integer demands 1..9, capacity 30/40/50 for
N = 20/50/100. VRPTW follows the MVMoE generator (vrptw*_uniform): the same
coordinates and demands, service time 0.2, depot horizon [0, 3] and time windows as
in "Learning to Delegate" (Li et al., 2021), resampled until every customer can be
served by an out-and-back route.
"""
import hashlib
import typing

import numpy as np

CAPACITY = {20: 30, 50: 40, 100: 50, 200: 70}   # MVMoE demand scaler (VRPTW)
CVRP_CAPACITY = {20: 30, 50: 40, 100: 50}        # Kool et al.
DEPOT_END = 3.0
SERVICE_TIME = 0.2
NEUOPT_TEST_SEED = 1234                          # never used for training


class Instance(typing.NamedTuple):
    name: str
    xy: np.ndarray        # (N+1, 2), row 0 is the depot
    demand: np.ndarray    # (N+1,), integer, depot 0
    capacity: int
    ready: np.ndarray     # (N+1,)
    due: np.ndarray       # (N+1,)
    service: np.ndarray   # (N+1,)


def cvrp_instance(n: int, rng: np.random.Generator, name: str) -> Instance:
    xy = rng.random((n + 1, 2))
    demand = np.concatenate(([0], rng.integers(1, 10, size=n)))
    zeros = np.zeros(n + 1)
    return Instance(name, xy, demand, CVRP_CAPACITY[n], zeros, np.full(n + 1, 100.0), zeros)


def vrptw_instance(n: int, rng: np.random.Generator, name: str) -> Instance:
    while True:
        depot = rng.random(2)
        nodes = rng.random((n, 2))
        service = np.full(n, SERVICE_TIME)
        travel = np.linalg.norm(nodes - depot, axis=1)
        a, b = travel, DEPOT_END - travel - service
        centers = (a - b) * rng.random(n) + b
        half = (service / 2 - DEPOT_END / 3) * rng.random(n) + DEPOT_END / 3
        start = np.clip(centers - half, 0.0, DEPOT_END)
        end = np.clip(centers + half, 0.0, DEPOT_END)
        total = np.maximum(travel, start) + service + travel
        if not (total > DEPOT_END + 1e-5).any():
            break
    demand = np.concatenate(([0], rng.integers(1, 10, size=n)))
    return Instance(name, np.vstack((depot, nodes)), demand, CAPACITY[n],
                    np.concatenate(([0.0], start)), np.concatenate(([DEPOT_END], end)),
                    np.concatenate(([0.0], service)))


def generate(problem: str, n: int, seed: int, name: str) -> Instance:
    if seed == NEUOPT_TEST_SEED:
        raise ValueError("seed 1234 generates the NeuOpt test set")
    rng = np.random.default_rng(seed)
    if problem == "cvrp":
        return cvrp_instance(n, rng, name)
    if problem == "vrptw":
        return vrptw_instance(n, rng, name)
    raise ValueError(problem)


def to_text(inst: Instance) -> str:
    lines = [inst.name, "", "VEHICLE", "NUMBER     CAPACITY", f"  {len(inst.xy) - 1}              {inst.capacity}",
             "", "CUSTOMER",
             "CUST NO.         XCOORD.         YCOORD.       DEMAND     READY TIME       DUE DATE    SERVICE TIME", ""]
    for i in range(len(inst.xy)):
        lines.append(f"{i:7d} {inst.xy[i, 0]:15.8f} {inst.xy[i, 1]:15.8f} {int(inst.demand[i]):10d} "
                     f"{inst.ready[i]:14.8f} {inst.due[i]:14.8f} {inst.service[i]:14.8f}")
    return "\n".join(lines) + "\n"


def write(inst: Instance, path: str) -> None:
    with open(path, "w") as f:
        f.write(to_text(inst))


def coordinate_hash(xy: np.ndarray, demand: np.ndarray) -> str:
    """Hash of coordinates (rounded to 1e-6) and demands, for overlap checks."""
    key = np.concatenate((np.round(np.asarray(xy, float), 6).ravel(), np.asarray(demand, float).ravel()))
    return hashlib.sha1(key.tobytes()).hexdigest()


def read_coordinates(path: str) -> typing.Tuple[np.ndarray, np.ndarray]:
    rows = []
    with open(path) as f:
        for k, line in enumerate(f):
            tok = line.split()
            if k >= 9 and len(tok) >= 7:
                rows.append([float(t) for t in tok[:7]])
    rows = np.asarray(rows)
    return rows[:, 1:3], rows[:, 3]
