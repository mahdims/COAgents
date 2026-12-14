# 0003 Keep the PyVRP operators feasible (penalty in the wrong units)

- Id: 0003
- Date: 2026-12-13
- Author role: ideator
- Status: proposed
- Axis: quality (gap at a fixed CPU budget), mainly CVRP
- Change class: B. It is a bug fix that changes what the moves return.
- Layer: problem adapter (routing-specific; report its gain separately from core gains)
- Source: own measurement (below)

## Measurement behind it

I wrapped `applyHeuristics` during the main loop of `main` at 63300dcf, at T1 budgets with seed 1:

- On CVRP-50, `instance_1`, 72 to 107 of 228 to 341 moves (about 32 %) turned a feasible solution into an infeasible one. Every case was a route load above capacity, produced by the PyVRP-backed operators 7 to 16 and 18. Exchange10 (move 7) alone accounted for 36 to 46 of them.
- On VRPTW-50, `instance_1`, 8 of 308 moves did the same.
- No move turned an infeasible solution into a feasible one.
- The infeasible child is stored with the large penalty `constFeas` added to its cost, so it counts as an uphill child. All its moves are masked, and the network call and the move that produced it are wasted.

Likely cause: `_run_node_op` and `_run_route_op` (heuristics/VRPSolution.py) build `CostEvaluator(load_penalties=[self.constFeas], ...)`. `constFeas` is in the solution's own distance units, while `ParameterReader.BuildPyVRPData` passes distances and times to PyVRP through `to_int`, a scaled integer. So, per unit of excess load, the penalty is small against the scaled distance savings, and PyVRP's local search accepts capacity violations. The size of the scale factor is not yet checked; this is the first thing the implementer verifies.

Overall, 47 % of moves return a child of equal cost (a no-op for that operator), 43 % improve, and 9 % are worse; on CVRP most of the worse ones are these infeasible children.

## Mechanism

Express the PyVRP penalties in PyVRP's own scaled units, large enough that its local search never accepts an infeasible move from a feasible start. The network's most-chosen operator then returns feasible relocations on CVRP, not penalised garbage.

## Prediction

- Metric: `gap`, T1 then T2 on dev1, read per stratum.
- Direction and size: CVRP strata better by 0.3 to 1.0 pp. VRPTW within ±0.15 pp.
- A check that is not the harness: the share of feasible-to-infeasible moves drops to 0 on the instance above.
- Refuted if the CVRP strata do not improve (difference 0 or worse at T2). That would mean the repaired moves mostly become no-ops, giving equal-cost children instead of infeasible ones.

## Risks to other axes

- PyVRP's search with a large penalty can be slower per call, but operators are about 1 % of loop time.
- Fewer "worse" children changes the history graph the network reads (fewer masked leaves). This is a distribution change against training, of unknown direction.
- Smallest fallback if the units cannot be fixed cleanly: revert an operator's result to its input when the input was feasible and the result is not. That turns the waste into a no-op, so it removes the defect but should be close to neutral on gap.

## Smallest version

- Compute the penalty once per instance in scaled units, for example `max scaled edge length x (N + 1)`, and use it in both `_run_*_op` methods.
- Guard it with a class attribute so the stock behaviour stays reachable.
- Cache `compute_neighbours(pyVRPData)` per instance in the same change. It is recomputed on every call today, but that is separate and purely a speed matter, so leave it out if the reviewer wants one change per card.

## Files touched

- `heuristics/VRPSolution.py`: the penalty in `_run_node_op` and `_run_route_op`, and the class attribute `Solution.pyvrpPenaltyScaled = False`.
- `solve.py`: on the candidate branch, set the attribute to `True`.

## How it is switched on

The class attribute defaults to off, and the candidate's `solve.py` sets it on before the search starts.

## Keep rule (fixed before the run)

Design section 7.6, metric `gap`, minimum effect 0.15 pp. This is a routing-specific change, so the direction only has to hold on CVRP, with VRPTW as non-inferiority within 0.15 pp. Its gain is reported as a problem-specific gain.
