"""Independent instance parser and solution checker.

Shares no code with the solver. Reads the repository's text format (Solomon-like
layout: name, vehicle block, customer table) and checks a list of routes against it:
every customer exactly once, capacity on every route, time windows and service times,
return to the depot by its due time. Distances are Euclidean in double precision,
travel time equals distance.
"""
import math
import typing

EPS = 1e-6
# Time tolerance. HGS references are computed by PyVRP on distances scaled by 1e5 and
# rounded to integers, so a reference route can be late by a few 1e-5 in exact
# arithmetic (seen on MVMoE_data_50 instance_795: 1.3e-5). 1e-4 accepts those and is
# far below any service time.
TIME_EPS = 1e-4


class Instance(typing.NamedTuple):
    name: str
    capacity: float
    xy: typing.List[typing.Tuple[float, float]]   # index 0 is the depot
    demand: typing.List[float]
    ready: typing.List[float]
    due: typing.List[float]
    service: typing.List[float]

    @property
    def n(self) -> int:
        return len(self.xy) - 1


def parse(path: str) -> Instance:
    with open(path) as f:
        lines = f.read().splitlines()
    name = lines[0].strip()
    capacity = None
    rows = []
    for k, line in enumerate(lines):
        tok = line.split()
        if capacity is None and k > 0 and len(tok) == 2 and all(_num(t) for t in tok):
            capacity = float(tok[1])
        elif len(tok) >= 7 and all(_num(t) for t in tok[:7]):
            rows.append([float(t) for t in tok[:7]])
    if capacity is None or not rows:
        raise ValueError(f"cannot parse {path}")
    rows.sort(key=lambda r: r[0])
    if [int(r[0]) for r in rows] != list(range(len(rows))):
        raise ValueError(f"customer numbers in {path} are not 0..N")
    return Instance(name, capacity, [(r[1], r[2]) for r in rows], [r[3] for r in rows],
                    [r[4] for r in rows], [r[5] for r in rows], [r[6] for r in rows])


def _num(t: str) -> bool:
    try:
        float(t)
        return True
    except ValueError:
        return False


def dist(inst: Instance, a: int, b: int) -> float:
    (xa, ya), (xb, yb) = inst.xy[a], inst.xy[b]
    return math.sqrt((xa - xb) ** 2 + (ya - yb) ** 2)


class Verdict(typing.NamedTuple):
    feasible: bool
    cost: float
    n_routes: int
    errors: typing.List[str]


def check(inst: Instance, routes: typing.Sequence[typing.Sequence[int]]) -> Verdict:
    """Routes are customer lists without the depot."""
    errors = []
    seen = {}
    cost = 0.0
    for r_id, route in enumerate(routes):
        if len(route) == 0:
            continue
        load, time, prev = 0.0, inst.ready[0], 0
        for c in route:
            if not isinstance(c, int) or c < 1 or c > inst.n:
                errors.append(f"route {r_id}: bad customer {c!r}")
                break
            seen[c] = seen.get(c, 0) + 1
            d = dist(inst, prev, c)
            cost += d
            time += d
            if time > inst.due[c] + TIME_EPS:
                errors.append(f"route {r_id}: customer {c} reached at {time:.6f} after due {inst.due[c]:.6f}")
            time = max(time, inst.ready[c]) + inst.service[c]
            load += inst.demand[c]
            prev = c
        d = dist(inst, prev, 0)
        cost += d
        time += d
        if time > inst.due[0] + TIME_EPS:
            errors.append(f"route {r_id}: back at depot at {time:.6f} after {inst.due[0]:.6f}")
        if load > inst.capacity + EPS:
            errors.append(f"route {r_id}: load {load} over capacity {inst.capacity}")
    missing = [c for c in range(1, inst.n + 1) if c not in seen]
    repeated = [c for c, k in seen.items() if k > 1]
    if missing:
        errors.append(f"{len(missing)} customers not visited, e.g. {missing[:5]}")
    if repeated:
        errors.append(f"{len(repeated)} customers visited more than once, e.g. {repeated[:5]}")
    return Verdict(not errors, cost, sum(1 for r in routes if r), errors)


def read_sol(path: str) -> typing.List[typing.List[int]]:
    """The bundled .sol format: 'Route #k: c1 c2 ...' per line."""
    routes = []
    with open(path) as f:
        for line in f:
            if line.startswith("Route"):
                routes.append([int(t) for t in line.split(":", 1)[1].split()])
    return routes
