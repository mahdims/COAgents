"""A job shop solution: one job order per machine (an orientation of the
disjunctive graph). Evaluation is one topological pass for heads and one for
tails; makespan is the longest path.
"""
import typing

import numpy as np

from problems.jssp.instance import JSSPInstance


class Schedule :
    def __init__(self, instance : JSSPInstance, sequence : typing.Optional[ np.ndarray ] = None) -> None :
        self.instance = instance
        # sequence[i] lists the jobs in the order machine i processes them
        self.sequence = np.zeros((instance.m, instance.n), dtype=np.int32) if sequence is None else np.asarray(sequence, dtype=np.int32).copy()
        self.makespan = None ; self.head = None ; self.tail = None

    def copy(self) -> "Schedule" :
        other = Schedule(self.instance, self.sequence)
        other.makespan = self.makespan
        other.head = None if self.head is None else self.head.copy()
        other.tail = None if self.tail is None else self.tail.copy()
        other._copy_graph(self)
        return other

    def _copy_graph(self, other : "Schedule") -> None :
        self._op_of = getattr(other, "_op_of", None) ; self._machine_prev = getattr(other, "_machine_prev", None)
        if self._op_of is not None : (self._op_of, self._machine_prev) = (self._op_of.copy(), self._machine_prev.copy())

    def copy_from(self, other : "Schedule") -> None :
        self.sequence[:] = other.sequence
        self.makespan = other.makespan
        self.head = None if other.head is None else other.head.copy()
        self.tail = None if other.tail is None else other.tail.copy()
        self._copy_graph(other)

    # Graph helpers. Operation id = job * m + position in the job.
    def _position_on_machine(self) -> np.ndarray :
        inst = self.instance
        op_of = np.empty((inst.m, inst.n), dtype=np.int64)
        for i in range(inst.m) :
            for (r, j) in enumerate(self.sequence[i]) :
                k = int(np.nonzero(inst.machines[j] == i)[0][0])
                op_of[i, r] = j * inst.m + k
        return op_of

    def evaluate(self) -> bool :
        """Compute heads, tails and makespan. Returns False (and leaves makespan
        None) when the orientation has a cycle."""
        inst = self.instance ; (n, m) = (inst.n, inst.m) ; N = n * m
        p = inst.times.ravel()
        op_of = self._position_on_machine()
        machine_next = np.full(N, -1, dtype=np.int64) ; machine_prev = np.full(N, -1, dtype=np.int64)
        machine_next[op_of[:, :-1].ravel()] = op_of[:, 1:].ravel()
        machine_prev[op_of[:, 1:].ravel()] = op_of[:, :-1].ravel()
        indegree = np.zeros(N, dtype=np.int64)
        indegree += (np.arange(N) % m) != 0
        indegree += machine_prev >= 0
        order = [] ; stack = list(np.nonzero(indegree == 0)[0])
        while stack :
            o = stack.pop() ; order.append(o)
            for nxt in ((o + 1) if (o % m) != m - 1 else -1, machine_next[o]) :
                if nxt >= 0 :
                    indegree[nxt] -= 1
                    if indegree[nxt] == 0 : stack.append(nxt)
        if len(order) != N :
            self.makespan = None ; self.head = None ; self.tail = None
            return False
        head = np.zeros(N, dtype=np.int64)
        for o in order :
            h = 0
            if o % m : h = head[o - 1] + p[o - 1]
            if machine_prev[o] >= 0 : h = max(h, head[machine_prev[o]] + p[machine_prev[o]])
            head[o] = h
        tail = np.zeros(N, dtype=np.int64)
        for o in reversed(order) :
            t = 0
            if o % m != m - 1 : t = tail[o + 1] + p[o + 1]
            if machine_next[o] >= 0 : t = max(t, tail[machine_next[o]] + p[machine_next[o]])
            tail[o] = t
        self.head = head ; self.tail = tail
        self.makespan = int((head + p).max())
        self._op_of = op_of ; self._machine_prev = machine_prev
        return True

    def critical_blocks(self) -> typing.List[ typing.List[ typing.Tuple[ int, int ] ] ] :
        """One critical path, split into blocks of consecutive operations on the
        same machine. Each entry is (machine, rank in that machine's sequence)."""
        inst = self.instance ; m = inst.m ; p = inst.times.ravel()
        # Walk back from an operation that ends at the makespan
        o = int(np.argmax(self.head + p))
        path = [o]
        while self.head[path[-1]] > 0 :
            o = path[-1] ; prev = self._machine_prev[o]
            if prev >= 0 and self.head[prev] + p[prev] == self.head[o] : path.append(int(prev))
            else : path.append(o - 1)
        path.reverse()
        rank = {int(op) : (i, r) for i in range(m) for (r, op) in enumerate(self._op_of[i])}
        blocks = [] ; current = []
        for (a, b) in zip(path, path[1:] + [None]) :
            current.append(rank[a])
            if b is None or inst.machines.ravel()[b] != inst.machines.ravel()[a] or (a // m) == (b // m) :
                blocks.append(current) ; current = []
        return blocks

    def critical_flags(self) -> np.ndarray :
        p = self.instance.times.ravel()
        return (self.head + p + self.tail) == self.makespan

    def swap(self, machine : int, rank : int) -> None :
        """Swap the operations at rank and rank + 1 on machine; re-evaluate."""
        s = self.sequence[machine]
        (s[rank], s[rank + 1]) = (s[rank + 1], s[rank])
        self.evaluate()


def giffler_thompson_mwkr(instance : JSSPInstance) -> np.ndarray :
    """Active schedule from the Giffler-Thompson algorithm with the MWKR rule
    (most work remaining) for conflicts. Returns the machine sequences."""
    (n, m) = (instance.n, instance.m)
    next_op = np.zeros(n, dtype=np.int64) ; job_ready = np.zeros(n, dtype=np.int64) ; machine_ready = np.zeros(m, dtype=np.int64)
    sequence = [[] for _ in range(m)]
    for _ in range(n * m) :
        jobs = np.nonzero(next_op < m)[0]
        mach = instance.machines[jobs, next_op[jobs]]
        start = np.maximum(job_ready[jobs], machine_ready[mach])
        end = start + instance.times[jobs, next_op[jobs]]
        c = int(np.argmin(end)) ; target = mach[c]
        conflict = [idx for idx in range(len(jobs)) if mach[idx] == target and start[idx] < end[c]]
        pick = max(conflict, key=lambda idx : (instance.work_remaining[jobs[idx], next_op[jobs[idx]]], -jobs[idx]))
        j = int(jobs[pick])
        sequence[target].append(j)
        job_ready[j] = machine_ready[target] = end[pick]
        next_op[j] += 1
    return np.asarray(sequence, dtype=np.int32)
