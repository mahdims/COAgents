"""Low-level job shop moves, each run to its own local optimum.

A first, minimal set for checking the core against a non-routing problem. The
full set of section 4.3 of docs/ideas/jssp-integration-design.md (N7, tabu
walks, bottleneck re-optimisation, ruin and recreate) replaces it later.
Every move here swaps adjacent operations of a critical block, which never
creates a cycle (van Laarhoven, Aarts and Lenstra 1992).
"""
import typing

from problems.jssp.schedule import Schedule


def n5_candidates(blocks) -> typing.List[ typing.Tuple[ int, int ] ] :
    """Nowicki-Smutnicki N5: swap the first two or the last two operations of a
    block; not the first pair of the first block nor the last pair of the last."""
    out = []
    for (b, block) in enumerate(blocks) :
        if len(block) < 2 : continue
        if b > 0 : out.append(block[0])
        if b < len(blocks) - 1 : out.append(block[-2])
    return list(dict.fromkeys(out))


def n1_candidates(blocks) -> typing.List[ typing.Tuple[ int, int ] ] :
    """van Laarhoven N1: every adjacent pair inside a critical block."""
    return [pair for block in blocks for pair in block[:-1]]


def _descent(schedule : Schedule, candidates_of, max_steps : int = 10_000) -> None :
    """Best-improvement descent; stops when no candidate lowers the makespan."""
    for _ in range(max_steps) :
        best = None ; best_value = schedule.makespan
        for (machine, rank) in candidates_of(schedule.critical_blocks()) :
            trial = schedule.copy() ; trial.swap(machine, rank)
            if trial.makespan < best_value : (best, best_value) = (trial, trial.makespan)
        if best is None : return
        schedule.copy_from(best)


def n5_descent(schedule : Schedule, rng) -> None :
    _descent(schedule, n5_candidates)


def n1_descent(schedule : Schedule, rng) -> None :
    _descent(schedule, n1_candidates)


def kick(schedule : Schedule, rng, swaps : int = 4) -> None :
    """Random critical swaps (feasible, possibly worsening), then N5 descent."""
    for _ in range(swaps) :
        pairs = n1_candidates(schedule.critical_blocks())
        if not pairs : break
        (machine, rank) = pairs[rng.randrange(len(pairs))]
        schedule.swap(machine, rank)
    n5_descent(schedule, rng)


MOVES = (n5_descent, n1_descent, kick)
