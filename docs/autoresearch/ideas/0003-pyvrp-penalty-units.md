# 0003 Keep the PyVRP operators feasible (penalty in the wrong units)

- Id: 0003
- Date: 2026-12-13
- Author role: ideator
- Status: rejected at T2 (class C candidate)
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

## Review (independent reviewer, 2026-12-13): GO with revisions

- The defect is confirmed but is narrower than described above. Only the load penalty is wrong.
  - Demand and capacity reach PyVRP as unscaled integers, while distances are scaled by 1e5.
  - `constFeas` (`VRPSolution.py:61`) is in unscaled distance units, so one unit of overload costs about 0.024 in distance terms.
  - `tw_penalty` is already effectively hard, and `dist_penalty` is inert.
- Change only `load_penalties` (for example `constFeas * SCALE_FACTOR`, or the largest scaled edge times (N + 1)). Leave `tw_penalty` alone. Check int64 headroom at N = 100.
- The flag also changes the ALNSLocal warm start, because `ALNSLocal.applyHeuristics` uses the same wrappers. Report the cost after the warm start separately.
- One change per card: no caching of the neighbour lists here.
- Mechanism gate before the harness: the share of feasible-to-infeasible moves drops to about 0, and the share of improving moves rises. Refuted if the counter drops but the improving share does not rise.
- The keep rule is not changed for this card (standard rule 4, majority of strata). A CVRP-only gain may fail rule 4 by design.
- If the checkpoints were trained on trajectories that had this defect, a neutral result makes this a class C candidate (retrain), not a dead idea.

## Implementation

- Branch `autoresearch/0003-pyvrp-penalty-units`, worktree `ar-0003`, head b0754c5a, cut from `autoresearch-harness/slice` at d9670663.
- `Solution.pyvrpLoadPenaltyScaled = False` by default. When it is on, `load_penalties = constFeas * SCALE_FACTOR` (1e5) in `_run_node_op` and `_run_route_op`; `tw_penalty` and `dist_penalty` are unchanged.
- The candidate's `solve.py` sets it before the search, so it also applies to the ALNSLocal warm start.
- int64 headroom: `constFeas` is 2.4e3 to 1.2e4 on the instances below, so the penalty is at most about 1.2e9 per unit of overload. The overload is at most the total demand, so the penalised cost stays below about 1e13, far under 9.2e18.

## Mechanism gate (8 bundled instances, T1 budgets, seed 1, off vs on)

| Instance | f->i moves off | f->i on | improving share off | improving share on | warm start off | warm start on | final off | final on |
|---|---|---|---|---|---|---|---|---|
| CVRP-50 i1 | 102 / 318 | 0 / 279 | 45 % | 47 % | 10.157 | 10.281 | 9.974 | 10.032 |
| CVRP-50 i2 | 68 / 276 | 0 / 302 | 51 % | 65 % | 11.921 | 12.079 | 11.173 | 11.199 |
| CVRP-100 i1 | 1 / 258 | 0 / 254 | 45 % | 39 % | 15.208 | 15.373 | 14.540 | 14.648 |
| CVRP-100 i2 | 0 / 270 | 0 / 296 | 46 % | 40 % | 15.843 | 16.050 | 15.016 | 14.982 |
| VRPTW-50 i1 | 7 / 278 | 0 / 288 | 43 % | 44 % | 14.771 | 14.771 | 14.264 | 14.422 |
| VRPTW-50 i2 | 0 / 327 | 0 / 278 | 52 % | 47 % | 14.366 | 14.366 | 14.086 | 14.312 |
| VRPTW-100 i1 | 0 / 265 | 0 / 235 | 39 % | 41 % | 30.818 | 30.818 | 28.237 | 28.237 |
| VRPTW-100 i2 | 0 / 294 | 0 / 298 | 42 % | 42 % | 28.931 | 28.931 | 27.468 | 27.468 |

(f->i: moves that turn a feasible solution into an infeasible one.)

- The counter drops to 0 everywhere.
- The defect is concentrated at CVRP-50: CVRP-100 had almost no infeasible moves. The "about a third of CVRP moves" above holds for CVRP-50 only.
- Improving share, all CVRP moves pooled: 46.5 % to 48.1 %. It rises at CVRP-50 (45 to 47 %, 51 to 65 %) and falls at CVRP-100 (45 to 39 %, 46 to 40 %), where the defect was absent and the change only moved the trajectory. So the gate is met only weakly.
- Warm start: with the fix, the warm start is worse on all 4 CVRP instances (+0.8 % to +1.3 % cost) and identical on VRPTW. The weak penalty seems to work as a soft constraint that the warm start profits from.

## Results

**T0** (run 20261214T033139Z-bf23d9): gap identical to base on both VRPTW-50 items.

**T1** (run 20261214T033212Z-06a8f6):
- Gap: +0.378 pp (worse), 95 % CI [-0.085, +0.849], W/T/L 5/9/10.
  - By stratum: cvrp100 +0.788, cvrp50 +0.713, vrptw100 +0.381, vrptw50 -0.368.
- PI: +0.021 pp.
- The CVRP direction is opposite to the prediction.

**T2** (run 20261214T033705Z-220ce6, 2 seeds):
- Gap: -0.077 pp, 95 % CI [-0.299, +0.143], W/T/L 11/6/7.
  - By stratum: cvrp100 +0.178, cvrp50 +0.085, vrptw100 -0.318, vrptw50 -0.252.
- PI: -0.111 pp, CI [-0.335, +0.110].
- Harness decision: go on.

**Reading**: the prediction is refuted. The CVRP strata, where the defect lives, do not improve (+0.18 and +0.09 pp at T2, +0.79 and +0.71 at T1). The VRPTW movement is trajectory noise: the gate showed no infeasible moves on most VRPTW instances. The mechanism gate was met only weakly. The fix also makes the CVRP warm start worse by about 1 %, which suggests the weak load penalty was acting as a useful soft constraint.

**Status**: rejected at T2 for this form. T3mac is not requested. Per the review, this becomes a class C candidate: the checkpoints were probably trained on trajectories with the defect. The defect is real and worth fixing in combination with retraining. Two variants are not tested here:
- a penalty managed the way HGS does (soft, adjusted to a target feasible share);
- the fix in the main loop only, leaving the warm start as it is.
