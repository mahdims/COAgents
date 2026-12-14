"""A job shop solution: one job order per machine (an orientation of the
disjunctive graph). Evaluation is one topological pass for heads and one for
tails; makespan is the longest path.

The inner loops are compiled with Numba when it is installed, and run as plain
Python (same results, slower) when it is not.
"""
import typing

import numpy as np

from problems.jssp.instance import JSSPInstance

try :
    from numba import njit
except ImportError :  # pragma: no cover - slow fallback
    def njit(*args, **kwargs) :
        if len(args) == 1 and callable(args[0]) : return args[0]
        return lambda f : f


@njit(cache=True)
def _evaluate(op_of, p, n, m) :
    """Heads, tails (time after completion), machine links. ok is False on a cycle."""
    N = n * m
    machine_prev = np.full(N, -1, np.int64) ; machine_next = np.full(N, -1, np.int64)
    for i in range(m) :
        for r in range(n - 1) :
            machine_next[op_of[i, r]] = op_of[i, r + 1]
            machine_prev[op_of[i, r + 1]] = op_of[i, r]
    indegree = np.zeros(N, np.int64)
    for o in range(N) :
        if o % m != 0 : indegree[o] += 1
        if machine_prev[o] >= 0 : indegree[o] += 1
    order = np.empty(N, np.int64) ; stack = np.empty(N, np.int64) ; top = 0 ; count = 0
    for o in range(N) :
        if indegree[o] == 0 :
            stack[top] = o ; top += 1
    while top > 0 :
        top -= 1 ; o = stack[top] ; order[count] = o ; count += 1
        if o % m != m - 1 :
            indegree[o + 1] -= 1
            if indegree[o + 1] == 0 :
                stack[top] = o + 1 ; top += 1
        nx = machine_next[o]
        if nx >= 0 :
            indegree[nx] -= 1
            if indegree[nx] == 0 :
                stack[top] = nx ; top += 1
    head = np.zeros(N, np.int64) ; tail = np.zeros(N, np.int64)
    if count != N :
        return (False, head, tail, machine_prev, machine_next)
    for k in range(N) :
        o = order[k] ; h = 0
        if o % m != 0 : h = head[o - 1] + p[o - 1]
        mp = machine_prev[o]
        if mp >= 0 and head[mp] + p[mp] > h : h = head[mp] + p[mp]
        head[o] = h
    for k in range(N - 1, -1, -1) :
        o = order[k] ; t = 0
        if o % m != m - 1 : t = tail[o + 1] + p[o + 1]
        mn = machine_next[o]
        if mn >= 0 and tail[mn] + p[mn] > t : t = tail[mn] + p[mn]
        tail[o] = t
    return (True, head, tail, machine_prev, machine_next)


@njit(cache=True)
def _critical_path(head, p, machine_prev, m) :
    """One critical path, from the first operation to the last."""
    N = head.size ; best = 0 ; end = -1
    for o in range(N) :
        if head[o] + p[o] > best : (best, end) = (head[o] + p[o], o)
    path = np.empty(N, np.int64) ; size = 0 ; o = end
    path[size] = o ; size += 1
    while head[o] > 0 :
        mp = machine_prev[o]
        if mp >= 0 and head[mp] + p[mp] == head[o] : o = mp
        else : o = o - 1
        path[size] = o ; size += 1
    return path[:size][::-1].copy()


@njit(cache=True)
def _estimate(op_of, head, tail, p, m, moves) :
    """Approximate makespan after each move (machine, from_rank, to_rank): heads
    and tails are recomputed along the reordered machine segment only, with job
    neighbours fixed (exact for adjacent swaps on a critical block)."""
    n = op_of.shape[1] ; K = moves.shape[0] ; out = np.empty(K, np.int64)
    seg = np.empty(n, np.int64) ; r = np.empty(n, np.int64) ; q = np.empty(n, np.int64)
    for k in range(K) :
        i = moves[k, 0] ; a = moves[k, 1] ; b = moves[k, 2]
        lo = min(a, b) ; hi = max(a, b) ; L = hi - lo + 1
        if a < b :
            for x in range(L - 1) : seg[x] = op_of[i, a + 1 + x]
            seg[L - 1] = op_of[i, a]
        else :
            seg[0] = op_of[i, a]
            for x in range(1, L) : seg[x] = op_of[i, b + x - 1]
        prev_end = 0
        if lo > 0 :
            o = op_of[i, lo - 1] ; prev_end = head[o] + p[o]
        for x in range(L) :
            o = seg[x] ; h = prev_end
            if o % m != 0 and head[o - 1] + p[o - 1] > h : h = head[o - 1] + p[o - 1]
            r[x] = h ; prev_end = h + p[o]
        next_start = 0
        if hi < n - 1 :
            o = op_of[i, hi + 1] ; next_start = p[o] + tail[o]
        for x in range(L - 1, -1, -1) :
            o = seg[x] ; t = next_start
            if o % m != m - 1 and p[o + 1] + tail[o + 1] > t : t = p[o + 1] + tail[o + 1]
            q[x] = t ; next_start = p[o] + t
        best = 0
        for x in range(L) :
            v = r[x] + p[seg[x]] + q[x]
            if v > best : best = v
        out[k] = best
    return out


class Schedule :
    def __init__(self, instance : JSSPInstance, sequence : typing.Optional[ np.ndarray ] = None) -> None :
        self.instance = instance
        # sequence[i] lists the jobs in the order machine i processes them
        self.sequence = np.zeros((instance.m, instance.n), dtype=np.int32) if sequence is None else np.asarray(sequence, dtype=np.int32).copy()
        self.makespan = None ; self.head = None ; self.tail = None
        self._op_of = None ; self._machine_prev = None ; self._machine_next = None

    def copy(self) -> "Schedule" :
        other = Schedule(self.instance, self.sequence)
        other._copy_state(self)
        return other

    def copy_from(self, other : "Schedule") -> None :
        self.sequence[:] = other.sequence
        self._copy_state(other)

    def _copy_state(self, other : "Schedule") -> None :
        self.makespan = other.makespan
        for name in ("head", "tail", "_op_of", "_machine_prev", "_machine_next") :
            value = getattr(other, name)
            setattr(self, name, None if value is None else value.copy())

    def evaluate(self) -> bool :
        """Compute heads, tails and makespan. Returns False (and leaves makespan
        None) when the orientation has a cycle."""
        inst = self.instance
        op_of = inst.op_id[np.arange(inst.m)[:, None], self.sequence]
        (ok, head, tail, machine_prev, machine_next) = _evaluate(op_of, inst.p, inst.n, inst.m)
        self._op_of = op_of
        if not ok :
            self.makespan = None ; self.head = None ; self.tail = None
            return False
        (self.head, self.tail, self._machine_prev, self._machine_next) = (head, tail, machine_prev, machine_next)
        self.makespan = int((head + inst.p).max())
        return True

    def critical_path(self) -> np.ndarray :
        return _critical_path(self.head, self.instance.p, self._machine_prev, self.instance.m)

    def critical_blocks(self) -> typing.List[ typing.List[ typing.Tuple[ int, int ] ] ] :
        """One critical path, split into blocks of consecutive operations on the
        same machine. Each entry is (machine, rank in that machine's sequence)."""
        inst = self.instance ; m = inst.m
        path = self.critical_path()
        rank = inst.op_rank(self.sequence)
        blocks = [] ; current = []
        for (x, a) in enumerate(path) :
            current.append((int(inst.mach[a]), int(rank[a])))
            b = path[x + 1] if x + 1 < len(path) else -1
            if b < 0 or inst.mach[b] != inst.mach[a] :
                blocks.append(current) ; current = []
        return blocks

    def critical_flags(self) -> np.ndarray :
        return (self.head + self.instance.p + self.tail) == self.makespan

    def n_critical(self) -> int :
        return int(self.critical_flags().sum())

    def estimate(self, moves : np.ndarray) -> np.ndarray :
        """Approximate makespans after moves, rows (machine, from_rank, to_rank)."""
        if len(moves) == 0 : return np.zeros(0, dtype=np.int64)
        return _estimate(self._op_of, self.head, self.tail, self.instance.p, self.instance.m, np.asarray(moves, dtype=np.int64))

    def move(self, machine : int, a : int, b : int) -> bool :
        """Move the job at rank a of machine to rank b and re-evaluate. On a cycle
        the move is undone and False is returned."""
        row = self.sequence[machine] ; job = row[a]
        if a < b : row[a : b] = row[a + 1 : b + 1]
        else     : row[b + 1 : a + 1] = row[b : a].copy()
        row[b] = job
        if self.evaluate() : return True
        if b < a : row[b : a] = row[b + 1 : a + 1]
        else     : row[a + 1 : b + 1] = row[a : b].copy()
        row[a] = job
        if not self.evaluate() :
            raise RuntimeError("undoing a move left a cyclic schedule")
        return False

    def swap(self, machine : int, rank : int) -> bool :
        """Swap the operations at rank and rank + 1 on machine; re-evaluate."""
        return self.move(machine, rank, rank + 1)


def giffler_thompson(instance : JSSPInstance, priority : np.ndarray) -> np.ndarray :
    """Active schedule from the Giffler-Thompson algorithm. In each conflict the
    operation with the lowest priority value goes first. Returns machine sequences."""
    (n, m) = (instance.n, instance.m)
    next_op = np.zeros(n, dtype=np.int64) ; job_ready = np.zeros(n, dtype=np.int64) ; machine_ready = np.zeros(m, dtype=np.int64)
    sequence = [[] for _ in range(m)]
    for _ in range(n * m) :
        jobs = np.nonzero(next_op < m)[0]
        ops = jobs * m + next_op[jobs]
        mach = instance.mach[ops]
        start = np.maximum(job_ready[jobs], machine_ready[mach])
        end = start + instance.p[ops]
        c = int(np.argmin(end)) ; target = mach[c]
        # The conflict set always holds c itself (it has start == end when its time is zero)
        in_conflict = (mach == target) & (start < end[c]) ; in_conflict[c] = True
        conflict = np.nonzero(in_conflict)[0]
        pick = conflict[np.lexsort((jobs[conflict], priority[ops[conflict]]))[0]]
        j = int(jobs[pick])
        sequence[target].append(j)
        job_ready[j] = machine_ready[target] = end[pick]
        next_op[j] += 1
    return np.asarray(sequence, dtype=np.int32)


def giffler_thompson_mwkr(instance : JSSPInstance) -> np.ndarray :
    """Giffler-Thompson with the MWKR rule (most work remaining first)."""
    return giffler_thompson(instance, -instance.work_remaining.ravel())
