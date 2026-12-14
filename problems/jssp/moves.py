"""Low-level job shop moves, each run to its own local optimum or budget.

The set of section 4.3 of docs/ideas/jssp-integration-design.md, without the
optional frozen neural move:

    0  N7 descent with the lexicographic tie-break        (Zhang et al. 2007)
    1  N5 tabu walk, short, returns the best seen         (Nowicki and Smutnicki 1996)
    2  N7 tabu walk, long, returns the best seen          (Zhang et al. 2008)
    3  N4 descent: an inner operation to its block's front or back
                                                          (Dell'Amico and Trubian 1993)
    4  bottleneck re-optimisation of the critical machines (one-machine
       problems with heads and tails, Schrage's rule; shifting bottleneck idea)
    5  job reinsertion: the job with most critical operations, at best positions
    6  time-window ruin and recreate with Giffler-Thompson and MWKR
    7  kick: random swaps on two machines, then N5 descent

Moves are made with Schedule.move, which re-evaluates and undoes any move that
would create a cycle, so every move returns a feasible schedule. Candidates are
ranked with the head/tail estimate (Schedule.estimate) and only the chosen one
is evaluated exactly.
"""
import collections
import heapq
import typing

import numpy as np

from problems.jssp.schedule import Schedule, giffler_thompson

Move = typing.Tuple[ int, int, int ]  # (machine, from_rank, to_rank)


# Neighbourhoods on the critical blocks
def n1_candidates(blocks) -> typing.List[ typing.Tuple[ int, int ] ] :
    """van Laarhoven N1: every adjacent pair inside a critical block, as (machine, rank)."""
    return [pair for block in blocks for pair in block[:-1]]


def n5_moves(blocks) -> typing.List[ Move ] :
    """N5: swap the first two or last two operations of a block; not the first
    pair of the first block nor the last pair of the last block."""
    out = []
    for (b, block) in enumerate(blocks) :
        if len(block) < 2 : continue
        (i, s) = block[0] ; e = block[-1][1]
        if b > 0 : out.append((i, s, s + 1))
        if b < len(blocks) - 1 : out.append((i, e - 1, e))
    return list(dict.fromkeys(out))


def n4_moves(blocks) -> typing.List[ Move ] :
    """N4: move an inner operation of a block to the block's front or back."""
    out = []
    for block in blocks :
        if len(block) < 3 : continue
        (i, s) = block[0] ; e = block[-1][1]
        for r in range(s + 1, e) :
            out += [(i, r, s), (i, r, e)]
    return out


def n7_moves(blocks) -> typing.List[ Move ] :
    """N7: N4, plus the block's first or last operation moved to any inner
    position, plus the N5 swaps at the block ends."""
    out = n4_moves(blocks)
    for block in blocks :
        if len(block) < 2 : continue
        (i, s) = block[0] ; e = block[-1][1]
        out += [(i, s, r) for r in range(s + 1, e + 1)]
        out += [(i, e, r) for r in range(s, e)]
    return list(dict.fromkeys(out))


def _key(schedule : Schedule) -> typing.Tuple[ int, int ] :
    # Lexicographic: makespan, then the number of critical operations
    return (schedule.makespan, schedule.n_critical())


def _apply_best(schedule : Schedule, moves : typing.List[ Move ], accept) -> bool :
    """Try moves in order of their estimate; keep the first that is acyclic and
    accepted by accept(old_key, new_key). Returns whether a move was kept."""
    if not moves : return False
    estimates = schedule.estimate(np.asarray(moves))
    before = _key(schedule)
    for k in np.argsort(estimates, kind="stable") :
        if estimates[k] > before[0] : break
        trial = schedule.copy()
        if trial.move(*moves[k]) and accept(before, _key(trial)) :
            schedule.copy_from(trial)
            return True
    return False


def _descent(schedule : Schedule, neighbourhood, max_steps : int) -> None :
    for _ in range(max_steps) :
        if not _apply_best(schedule, neighbourhood(schedule.critical_blocks()), lambda old, new : new < old) :
            return


def n5_descent(schedule : Schedule, rng, max_steps : int = 10_000) -> None :
    _descent(schedule, n5_moves, max_steps)


def n7_descent(schedule : Schedule, rng, max_steps : int = 10_000) -> None :
    _descent(schedule, n7_moves, max_steps)


def n4_descent(schedule : Schedule, rng, max_steps : int = 10_000) -> None :
    _descent(schedule, n4_moves, max_steps)


def _created_arcs(schedule : Schedule, move : Move) -> typing.List[ typing.Tuple[ int, int, int ] ] :
    """Arcs (machine, job before, job after) that the move creates."""
    (i, a, b) = move ; row = schedule.sequence[i] ; u = int(row[a])
    if a < b : return [(i, int(x), u) for x in row[a + 1 : b + 1]]
    return [(i, u, int(x)) for x in row[b : a]]


def tabu_walk(schedule : Schedule, rng, neighbourhood, iterations : int, tenure : typing.Optional[ int ] = None) -> None :
    """Tabu search: each step takes the best non-tabu neighbour by estimate (a
    tabu one if it beats the best found). Reversed arcs stay tabu for tenure
    steps. The schedule ends at the best solution seen."""
    inst = schedule.instance
    tenure = tenure if tenure is not None else 8 + inst.n // inst.m
    best = schedule.copy() ; best_key = _key(best)
    tabu = collections.deque() ; tabu_set = collections.Counter()  # one entry per recent move
    for _ in range(iterations) :
        moves = neighbourhood(schedule.critical_blocks())
        if not moves : break
        estimates = schedule.estimate(np.asarray(moves))
        chosen = None
        for k in np.argsort(estimates, kind="stable") :
            is_tabu = any(arc in tabu_set for arc in _created_arcs(schedule, moves[k]))
            if is_tabu and estimates[k] >= best_key[0] : continue
            trial = schedule.copy()
            if trial.move(*moves[k]) : (chosen, chosen_move) = (trial, moves[k]) ; break
        if chosen is None :
            # Every neighbour is tabu: take one at random so the walk keeps moving
            k = rng.randrange(len(moves)) ; trial = schedule.copy()
            if not trial.move(*moves[k]) : break
            (chosen, chosen_move) = (trial, moves[k])
        # The arcs this move reversed may not be recreated for a while
        (i, a, b) = chosen_move ; row = schedule.sequence[i] ; u = int(row[a])
        reversed_arcs = [(i, u, int(x)) for x in row[a + 1 : b + 1]] if a < b else [(i, int(x), u) for x in row[b : a]]
        tabu.append(reversed_arcs)
        for arc in reversed_arcs : tabu_set[arc] += 1
        while len(tabu) > tenure :
            for arc in tabu.popleft() :
                tabu_set[arc] -= 1
                if tabu_set[arc] == 0 : del tabu_set[arc]
        schedule.copy_from(chosen)
        if _key(schedule) < best_key : (best, best_key) = (schedule.copy(), _key(schedule))
    schedule.copy_from(best)


def n5_tabu_short(schedule : Schedule, rng, iterations : int = 50) -> None :
    tabu_walk(schedule, rng, n5_moves, iterations)


def n7_tabu_long(schedule : Schedule, rng, iterations : int = 500) -> None :
    tabu_walk(schedule, rng, n7_moves, iterations)


def _schrage(release : np.ndarray, duration : np.ndarray, delivery : np.ndarray) -> typing.List[ int ] :
    """Schrage's rule for the one-machine problem with heads and tails: when the
    machine is free, start the released operation with the longest tail."""
    pending = sorted(range(len(release)), key=lambda x : release[x]) ; ready = [] ; order = [] ; t = 0 ; k = 0
    while len(order) < len(release) :
        while k < len(pending) and release[pending[k]] <= t :
            heapq.heappush(ready, (-delivery[pending[k]], pending[k])) ; k += 1
        if not ready :
            t = release[pending[k]] ; continue
        (_, x) = heapq.heappop(ready) ; order.append(x) ; t += duration[x]
    return order


def bottleneck(schedule : Schedule, rng) -> None :
    """Re-sequence the machines on the critical path, most loaded first, each as a
    one-machine problem (heads from job predecessors, tails from job successors,
    Schrage's rule). A new sequence is kept only if it is acyclic and better."""
    inst = schedule.instance ; m = inst.m ; p = inst.p
    machines = sorted({i for block in schedule.critical_blocks() for (i, _) in block},
                      key=lambda i : -int(p[inst.op_id[i]].sum()))
    for i in machines :
        ops = schedule._op_of[i]
        release = np.array([schedule.head[o - 1] + p[o - 1] if o % m else 0 for o in ops])
        delivery = np.array([p[o + 1] + schedule.tail[o + 1] if o % m != m - 1 else 0 for o in ops])
        order = _schrage(release, p[ops], delivery)
        trial = schedule.copy() ; trial.sequence[i] = schedule.sequence[i][order]
        if trial.evaluate() and _key(trial) < _key(schedule) :
            schedule.copy_from(trial)


def job_reinsertion(schedule : Schedule, rng) -> None :
    """Take out the job with the most critical operations and put its operations
    back one at a time, each at the position on its machine that gives the
    lowest makespan (its later operations wait at the end of their machines)."""
    inst = schedule.instance ; (n, m) = (inst.n, inst.m)
    critical = schedule.critical_flags().reshape(n, m).sum(axis=1)
    job = int(rng.choice(np.flatnonzero(critical == critical.max()).tolist()))
    work = schedule.copy()
    for i in range(m) :  # move the job to the end of every machine
        row = work.sequence[i] ; work.sequence[i] = np.concatenate([row[row != job], [job]])
    if not work.evaluate() : return
    for k in range(m) :
        i = int(inst.machines[job, k]) ; best = None
        for r in range(n) :
            trial = work.copy() ; row = trial.sequence[i]
            trial.sequence[i] = np.insert(row[row != job], r, job)
            if trial.evaluate() and (best is None or _key(trial) < _key(best)) : best = trial
        work = best
    n5_descent(work, rng)
    if _key(work) < _key(schedule) or rng.random() < 0.5 :
        schedule.copy_from(work)


def ruin_recreate(schedule : Schedule, rng, width : float = 0.2) -> None :
    """Free every operation that starts in a random window of width x makespan and
    rebuild with Giffler-Thompson: operations outside the window keep their start
    order, freed ones are ordered by MWKR inside the window. Then N5 descent."""
    inst = schedule.instance ; mk = schedule.makespan
    start = rng.uniform(0., (1. - width) * mk) ; end = start + width * mk
    freed = (schedule.head >= start) & (schedule.head < end)
    wr = inst.work_remaining.ravel().astype(np.float64)
    priority = schedule.head.astype(np.float64)
    priority[freed] = start + (end - start) * (1. - wr[freed] / wr.max())
    schedule.sequence[:] = giffler_thompson(inst, priority)
    if not schedule.evaluate() :
        raise RuntimeError("Giffler-Thompson produced a cyclic schedule")
    n5_descent(schedule, rng)


def kick(schedule : Schedule, rng, swaps : int = 3) -> None :
    """Random adjacent swaps on two random machines (cyclic ones are undone),
    then N5 descent."""
    inst = schedule.instance
    if inst.n < 2 : return  # one job: every machine order is fixed
    for i in rng.sample(range(inst.m), min(2, inst.m)) :
        for _ in range(swaps) :
            schedule.swap(i, rng.randrange(inst.n - 1))
    n5_descent(schedule, rng)


MOVES = (n7_descent, n5_tabu_short, n7_tabu_long, n4_descent, bottleneck, job_reinsertion, ruin_recreate, kick)
MOVE_NAMES = ("n7_descent", "n5_tabu_short", "n7_tabu_long", "n4_descent", "bottleneck", "job_reinsertion", "ruin_recreate", "kick")
