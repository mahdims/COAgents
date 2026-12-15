"""Rollout labels: the one generator for every problem (shared-modules plan, section 4).

For a recorded state (one basin prefix at one moment of a run) it expands a few of the
basin's solutions and stores, per (solution, move):

    changed            the move changed the solution (its code)
    key_after_move     search key after the move
    key_after_descent  search key after the move and one descent sweep
    price              CPU seconds of the move call
    seed               seed the move ran with: hash(solution code, move id)

plus, per solution, how many further moves the basin needed to reach its final minimum
(the leave label), and, per state, its source tag, the incumbent key, cost_scale, run id
and position. Keys are search keys (the float the core compares), not reported costs.

It only calls the problem adapter (problems/base.py): new_solution, set_rng, copy_into,
apply_move, embed (key in u[0, 0], code in t), and, when the adapter has them,
search_key, code (a cheap equivalent of embed(...).t), descent_moves and cost_scale. It imports nothing problem-specific.

Descent: one first-improvement sweep over adapter.descent_moves() (default: every move,
in id order). Each move is tried once, in order, from the current solution; the result is
kept when it lowers the key. Randomised moves run with the seed of (solution code, move
id), so a label is reproducible and "pair already expanded" stays a valid mask.
"""
import dataclasses
import hashlib
import random
import time
import typing

import numpy as np

from training.core.corpus import Graph

GENERATOR_VERSION = "rollout-2"   # 2: label_rule ("stall" states)
SOURCES = ("jump_landing", "sweep_end", "warm_start", "perturbed_reference")
# How best_moves picks a label: "improve" (strictly below the sweep alone; the default when a graph
# has no label_rule) or "stall" (the lowest key after move and sweep among all changed moves, as
# the H0(a) oracle chooses at a stall).
LABEL_RULES = ("improve", "stall")


def move_seed(code: np.ndarray, move_id: int) -> int:
    """63-bit seed from a solution code and a move id."""
    h = hashlib.blake2b(np.ascontiguousarray(code, dtype=np.int32).tobytes(), digest_size=8)
    h.update(int(move_id).to_bytes(4, "little", signed=True))
    return int.from_bytes(h.digest(), "little") >> 1


def descent_spec(adapter) -> typing.Dict[str, typing.Any]:
    """What the manifest records about the descent."""
    moves = list(descent_moves(adapter))
    return {"moves": moves, "order": "as listed", "sweeps": 1, "rule": "first improvement",
            "declared_by_adapter": hasattr(adapter, "descent_moves")}


def descent_moves(adapter) -> typing.Sequence[int]:
    f = getattr(adapter, "descent_moves", None)
    return tuple(f()) if f is not None else tuple(range(adapter.n_moves))


class Rollout:
    """Labels solutions of one problem instance through its adapter."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.n_moves = int(adapter.n_moves)
        self.descent = descent_moves(adapter)
        f = getattr(adapter, "cost_scale", None)
        self.cost_scale = float(f()) if f is not None else 1.0
        self._pool = []          # spare solution objects: new_solution can be costly (routing builds tables)

    # ---- basic reads ---------------------------------------------------------
    def key(self, sol) -> float:
        f = getattr(self.adapter, "search_key", None)
        return float(f(sol)) if f is not None else float(self.adapter.embed(sol).u[0, 0])

    def code(self, sol) -> np.ndarray:
        f = getattr(self.adapter, "code", None)
        return np.asarray(f(sol) if f is not None else self.adapter.embed(sol).t, dtype=np.int32)

    def copy(self, sol):
        out = self._pool.pop() if self._pool else self.adapter.new_solution()
        self.adapter.copy_into(out, sol)
        return out

    def release(self, sol) -> None:
        """Return a solution made by copy() that is no longer referenced."""
        self._pool.append(sol)

    def apply(self, sol, move_id: int, seed: int) -> float:
        """Apply move_id to sol in place with its seed; returns CPU seconds."""
        self.adapter.set_rng(sol, random.Random(seed))
        np.random.seed(seed % (2 ** 32))  # moves that draw from the global NumPy generator
        t = time.process_time()
        self.adapter.apply_move(int(move_id), sol)
        return time.process_time() - t

    # ---- labels --------------------------------------------------------------
    def descend(self, sol) -> typing.Tuple[typing.Any, float]:
        """One first-improvement sweep from sol (not modified). Returns (end, key)."""
        cur, cur_key = self.copy(sol), self.key(sol)
        cur_code = self.code(cur)
        for m in self.descent:
            trial = self.copy(cur)
            self.apply(trial, m, move_seed(cur_code, m))
            k = self.key(trial)
            if k < cur_key:
                self.release(cur)
                cur, cur_key, cur_code = trial, k, self.code(trial)
            else:
                self.release(trial)
        return cur, cur_key

    def label(self, sol, moves: typing.Optional[typing.Sequence[int]] = None) -> typing.Dict[str, np.ndarray]:
        """Per-move labels for one solution; moves not in `moves` are left NaN / False / -1."""
        n = self.n_moves
        out = {"changed": np.zeros(n, bool), "key_after_move": np.full(n, np.nan),
               "key_after_descent": np.full(n, np.nan), "price": np.full(n, np.nan),
               "seed": np.full(n, -1, np.int64)}
        code = self.code(sol)
        end, out["key_after_sweep"] = self.descend(sol)   # the sweep alone, for "the move adds something"
        self.release(end)
        for m in (range(n) if moves is None else moves):
            s = move_seed(code, m)
            after = self.copy(sol)
            out["price"][m] = self.apply(after, m, s)
            out["seed"][m] = s
            out["changed"][m] = not np.array_equal(self.code(after), code)
            out["key_after_move"][m] = self.key(after)
            end, out["key_after_descent"][m] = self.descend(after)
            self.release(end)
            self.release(after)
        return out


@dataclasses.dataclass
class State:
    """One sampled state: a basin prefix at one moment of a run."""
    source: str                 # one of SOURCES
    incumbent_key: float        # best key of the run at that moment
    run_id: int
    position: int               # moves made in the run before this state
    parent: np.ndarray          # [n] parent index in the basin, -1 for the root
    move: np.ndarray            # [n] move that made the solution (n_moves for a jump / root)
    solutions: typing.Sequence[typing.Any]   # adapter solutions, creation order

    def __post_init__(self):
        if self.source not in SOURCES:
            raise ValueError(f"unknown state source {self.source!r}")


def basin_leave_labels(keys: np.ndarray, basin_final_min: typing.Optional[float] = None,
                       final_min_position: typing.Optional[int] = None) -> typing.Tuple[float, np.ndarray]:
    """Final minimum key of the basin and, per solution, the further moves until it was reached
    (0 once it has been). Defaults to the recorded prefix when the basin's continuation is not given."""
    keys = np.asarray(keys, dtype=np.float64)
    if basin_final_min is None:
        final_min_position = int(np.argmin(keys))
        basin_final_min = float(keys[final_min_position])
    pos = np.arange(len(keys))
    return float(basin_final_min), np.maximum(0, int(final_min_position) - pos).astype(np.int32)


def best_moves(extra, dist, n_moves: int) -> typing.Tuple[np.ndarray, np.ndarray]:
    """Per expanded solution, the move whose result plus one sweep is strictly lower than the sweep
    alone (a no-op move ties with the sweep and never counts), changed moves only (with label rule
    "stall": the lowest of all changed moves); ties go to the
    move with the smallest stored seed, which is a fixed pseudo-random order per solution.
    n_moves where no move qualifies or the solution is not expanded. Returns (move, its key)."""
    after, changed = extra["key_after_descent"], extra["changed"].astype(bool)
    expanded = extra["expanded"].astype(bool)
    sweep = extra.get("key_after_sweep")
    bar = np.asarray(dist, np.float64) if sweep is None else np.where(np.isnan(sweep), np.inf, sweep)
    rule = extra.get("label_rule")
    if rule is not None and int(np.asarray(rule).reshape(-1)[0]) == LABEL_RULES.index("stall"):
        bar = np.full(len(bar), np.inf)   # at a stall the choice is among all changed moves
    ok = changed & ~np.isnan(after) & (after < bar[:, None]) & expanded[:, None]
    val = np.where(ok, after, np.inf)
    vmin = val.min(axis=1)
    tied = ok & (val == vmin[:, None])
    seed = np.where(tied, extra["seed"], np.iinfo(np.int64).max)
    best = np.argmin(seed, axis=1).astype(np.int64)
    return np.where(ok.any(axis=1), best, n_moves), np.where(ok.any(axis=1), vmin, np.inf)


def expansion_set(parent: np.ndarray, keys: np.ndarray, expand: int) -> typing.Set[int]:
    """A connected set to label: the newest solution (the stall state the solver decides at), the
    best-key solution (the M6a control acts on it) and the tree path between them through their
    common ancestor, whatever its length; then further ancestors of the newest until `expand`."""
    n = len(keys)
    newest, best = n - 1, int(np.argmin(keys))

    def ancestors(i):
        out = [i]
        while parent[out[-1]] >= 0:
            out.append(int(parent[out[-1]]))
        return out

    up_new, up_best = ancestors(newest), ancestors(best)
    common = next(i for i in up_new if i in set(up_best))   # the root is common to both
    chosen = set(up_new[:up_new.index(common) + 1]) | set(up_best[:up_best.index(common) + 1])
    for i in up_new[up_new.index(common) + 1:]:
        if len(chosen) >= expand:
            break
        chosen.add(i)
    return chosen


def label_state(ro: Rollout, st: State, rng: random.Random, expand: int = 3,
                basin_final_min: typing.Optional[float] = None,
                final_min_position: typing.Optional[int] = None,
                chosen: typing.Optional[typing.Set[int]] = None, label_rule: str = "improve") -> Graph:
    """Expand a connected set of about `expand` solutions (see expansion_set) and return the
    corpus graph. Unexpanded rows keep NaN / False / -1 labels; `expanded` says which."""
    n, nm = len(st.solutions), ro.n_moves
    keys = np.array([ro.key(s) for s in st.solutions])
    codes = np.stack([ro.code(s) for s in st.solutions])
    chosen = expansion_set(st.parent, keys, expand) if chosen is None else set(chosen)
    ex = {k: np.full((n, nm), v, dtype=d) for k, v, d in
          (("changed", False, bool), ("key_after_move", np.nan, np.float64),
           ("key_after_descent", np.nan, np.float64), ("price", np.nan, np.float64), ("seed", -1, np.int64))}
    sweep = np.full(n, np.nan)
    for i in sorted(chosen):
        lab = ro.label(st.solutions[i])
        sweep[i] = lab.pop("key_after_sweep")
        for k, v in lab.items():
            ex[k][i] = v
    expanded = np.zeros(n, bool)
    expanded[list(chosen)] = True
    rule = np.array([LABEL_RULES.index(label_rule)], np.int8)
    best_move = best_moves(dict(ex, expanded=expanded, key_after_sweep=sweep, label_rule=rule), keys, nm)[0]
    final_min, to_min = basin_leave_labels(keys, basin_final_min, final_min_position)
    extra = dict(ex, expanded=expanded, key_after_sweep=sweep, moves_to_basin_min=to_min,
                 basin_final_min=np.array([final_min]), incumbent_key=np.array([st.incumbent_key]),
                 cost_scale=np.array([ro.cost_scale]), run_id=np.array([st.run_id], np.int64),
                 position=np.array([st.position], np.int64),
                 source=np.array([SOURCES.index(st.source)], np.int8), label_rule=rule)
    return Graph("rollout", np.asarray(st.parent, np.int64), np.asarray(st.move, np.int64), keys,
                 best_move, codes.astype(np.int32), extra)
