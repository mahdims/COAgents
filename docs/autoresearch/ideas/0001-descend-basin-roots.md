# 0001 Descend each new basin's root without the network

- Id: 0001
- Date: 2026-12-13
- Author role: ideator
- Status: revise
- Axis: quality (gap at a fixed CPU budget); time as a side effect
- Change class: B (inference-time algorithmic; checkpoints unchanged)
- Layer: core (main loop). Uses only `adapter.apply_move`, `adapter.cost`, `adapter.copy_into`, `adapter.embed` and `adapter.n_moves`
- Source: own measurement (below); the OR technique is iterated local search, where every perturbation is followed by a cheap descent before the acceptance step. The repository already does this once: the warm start runs a short ALNS descent and stores its trajectory as a chain in the first basin (`intialPhase`).

## Measurement behind it

Twelve bundled instances (3 per problem and size, not chosen from the dev set, which I cannot identify), T1 budgets, seed 1, released `main` at 63300dcf:

- Every jump lands far above the incumbent: mean +58 % (simple), +64 % (Hellinger), +35 % (beam), 131 jumps in all.
- The network then spends 22 to 28 moves per basin, mostly getting back down. Only 50 % (simple), 21 % (Hellinger) and 38 % (beam) of basins ever come back within 0.5 % of the incumbent before the stagnation rule fires. Median basin minimum: +1.6 %, +2.1 %, +1.1 % above the incumbent at the time of the jump.
- One network move costs 13 to 180 ms of CPU, growing linearly with history size (fit: 3 to 18 ms + 0.6 to 1.4 ms per stored solution). The 19 operators are about 1 % of loop time; the move network about 90 %.
- A plain sweep over the 19 moves, repeated until a sweep stops improving, run from the same landings took 44 to 51 operator calls and 0.05 to 0.06 s of CPU. That is the cost of two or three network moves. Its median result was +1.0 % to +2.4 % above the incumbent, about the same as what the network reaches with 22 to 28 moves. This sweep did not revert bad moves, and 40 % of the sweeps ended infeasible because of the capacity defect in card 0003. In a rerun on 4 of the instances it stayed feasible on 25 of 42 landings, and on those 25 the median was +0.01 %. That number is small-sample, and its subset is selected by an outcome, so it is not used for the prediction.

## Mechanism

Before a new basin is handed to the move network, descend its root with a network-free first-improvement sweep over all moves, and store the accepted steps as a chain in the new basin, as the warm start already does. The network then starts from a local optimum of the move set and not from a point 35 % to 60 % above the incumbent.

## Prediction

- Metric: `gap`, T1 then T2 on dev1.
- Direction and size: mean gap better by 0.5 pp or more at T1, holding on both problems.
- Primal integral: also better, by more than the gap improvement.
- Refuted if the T2 mean difference is 0 or worse, or if either problem gets worse by more than 0.15 pp.

## Risks to other axes

- The network was trained on search graphs whose basins start at a perturbed point. Starting from a descended point moves its input out of the training distribution. The node and move scores may then be worse than now, and the stagnation counter (12 moves) may fire sooner.
- Less diversity: a strong descent can pull different jumps into the same local optima. The Hellinger selector's reference set will see more similar basins.
- The chain adds 5 to 30 stored solutions per basin. This raises history size and so the cost of every later network call, unless card 0002 is also on.
- A sweep could run long at N of 200 or more. A cap on calls bounds it.

## Smallest version

- In `HyperHeuristic.solve`, right after `self.history.update(-1, ...)` for a jump, if the option is on:
  - copy the root;
  - for each move id in a fixed order, apply it to a copy and accept it only if the cost goes down;
  - repeat until a full sweep accepts nothing, or until a cap of 3 sweeps;
  - append each accepted step to the active basin with its move id as the edge label, like `intialPhase`;
  - update the incumbent and `local_minimums[-1]`.
- Use the solver's own random generator, so runs stay repeatable.
- Variant to try only if the first fails: store the descended root alone (no chain).

## Files touched

- `HyperHeuristic.py`: a new method `descendRoot`, the call in `solve`, and an attribute `self.descendJumpRoots = False`.
- `solve.py`: on the candidate branch only, set `alg.descendJumpRoots = True`.

## How it is switched on

The attribute defaults to off in `HyperHeuristic`, and the candidate's `solve.py` sets it on. The harness calls `solve.py` with fixed arguments, so the switch lives there.

## Keep rule (fixed before the run)

Design section 7.6, metric `gap`, minimum effect 0.15 pp, margin 0.15 pp on `pi`.

## Review (independent reviewer, 2026-12-13): REVISE, do not implement now

- A full descent leaves the network nothing to do. The PyVRP moves are deterministic, so at the end point they are no-ops, and failed tries are not stored. That drifts toward "replace the method with something else" (design 7.7). A revision should bound the descent, for example to a fixed small number of steps, so the network still drives the basin.
- Compare costs on the search key `u[0, 0]` of the embedded solution, not on `adapter.cost`, to keep to the `problems/base.py` contract.
- Cap the chain length, because the active basin is limited to `MAX_SOLUTIONS = 96`.
- Add an ablation arm: descent then an immediate jump, with no move network. The idea only counts if the full method beats it.
- Re-measure the landing and descent numbers after card 0003, because 40 % of the sweeps above ended infeasible because of that defect.
