# 0002 Move network on the active basin only

- Id: 0002
- Date: 2026-12-13
- Author role: ideator
- Status: implemented; T3mac requested (positive control)
- Axis: time (iterations per CPU-second), judged on quality at a fixed CPU budget
- Change class: B. It is not output-identical with the released weights, because of the pooling index in `simple_normalized_aggregation` (docs/results/inference-speed.md, finding 1).
- Layer: core. It changes which part of the search history the move network is given, and uses no problem terms.
- Source: backlog item B1 in docs/ideas/memory-reduction.md. Prior art: the 1000-instance A/B in docs/results/inference-speed.md (2,000 solves per arm at 1,000 iterations), where it was non-inferior on gap (-0.049 pp, 95 % CI [-0.112, +0.013]) and 0.48 pp better at equal wall time. A harness control with the same behaviour exists as `ar-ctl-active-basin`; this card is the clean, flag-gated version, measured under the CPU-time budget.

## Measurement behind it

Twelve bundled instances, 4x the T1 budget, seed 1, `main` at 63300dcf, gap against my own 60 s HGS run on the same instance:

- At T1 budgets the move network is 88 % to 92 % of loop CPU time. Heuristics are 1 %, solution embedding 2 %, and the jump 4 % to 7 %.
- Time per move grows linearly with the number of stored solutions K: 3 to 18 ms + 0.6 ms (N=50) to 1.35 ms (N=100) per stored solution.
- Up to the T1 budget, K averages 49 while the active basin averages 16 solutions. Predictions for all other basins are thrown away (`node_predictions[:local_area] = 0`). From the fit, feeding the active basin only gives about 2.5x to 2.8x more moves per CPU-second. That is less than the 5.4x measured at 1,000 iterations, because the history is still short at T1.
- Search-budget curve, mean over the 12 instances: gap 4.48 % at T, 3.35 % at 2T and 2.72 % at 4T. A 2.5x throughput gain is therefore worth at most about 1.2 pp at T1, before any change in decision quality.

## Mechanism

Give the move network only the active basin, the one block whose predictions are used, so each move costs about a third of the CPU time and about 2.5x more moves fit in the budget.

## Prediction

- Metric: `gap`, T1 then T2 on dev1.
- Direction and size: mean gap better by about 1.0 pp at T1 (range 0.5 to 1.3), smaller at T2 (0.4 to 0.8 pp), because the 2T to 4T part of the curve is flatter.
- Primal integral: better.
- Refuted if the T1 improvement is under 0.3 pp, or if the T2 difference is 0 or worse. Either result would mean that the decision-quality loss from the pooling change eats the throughput gain under CPU budgets, which the 1,000-iteration A/B did not show.

## Risks to other axes

- Quality per decision: the network's scores for the active basin change, because the pooling mixes rows across basins. Past evidence says this is neutral (sd of the paired difference equals seed-to-seed sd).
- None on memory, which goes down. None on the jump, which is unchanged.

## Smallest version

- In `HyperHeuristic.predictMove`, when the option is on, call `self.history.sample(1)` instead of `self.history.sample()` and set `local_area = 0`.
- Every later use is `predictedNode - local_area` and edges filtered by `>= local_area`, so the rest of the loop is unchanged.
- Add a unit check that, with the option on, the selected (node, move) indexes into the active basin.

## Files touched

- `HyperHeuristic.py`: the attribute `self.moveInputActiveOnly = False` and two lines in `predictMove`.
- `solve.py`: on the candidate branch, set `alg.moveInputActiveOnly = True`.

## How it is switched on

The attribute defaults to off, and the candidate's `solve.py` turns it on.

## Keep rule (fixed before the run)

Design section 7.6, metric `gap`, minimum effect 0.15 pp, margin 0.15 pp on `pi`. Card 0001 adds chains to the history, so the two interact. If both are kept, the combination check of design section 4 applies.

## Review (independent reviewer, 2026-12-13): GO, labelled positive control

- The operator's control branch `ar-control/active-basin` measured a T1 gap difference of -0.93 pp, 95 % CI [-1.56, -0.31]. The T1 run of this card is a replication.
- Scope: the flag covers `predictMove` only. The jump backbone on the active basin and the pooling-index fix are separate ideas.
- Identity check at T0: the flag-on candidate must follow the same trajectory as `ar-ctl-active-basin` on the same seeds. Run both as arms at T0 against base and compare the printed per-instance gaps; they should match.
- Predict and report throughput (moves per CPU-second) from the tracer. Predicted: about 2.5x.
- The real test is T2 and T3mac, with the same direction on CVRP and VRPTW.
- Refuted if the T3mac gap interval does not exclude zero, or if CVRP and VRPTW differ in direction.

## Implementation

- Branch `autoresearch/0002-moves-active-basin`, worktree `ar-0002`, head 2080f9cc, cut from `autoresearch-harness/slice` at d9670663.
- `HyperHeuristic.moveInputActiveOnly = False` by default. When it is on, `predictMove` calls `history.sample(1)`, which makes `local_area` 0. The candidate's `solve.py` sets it on.

## Results

**Throughput** (tracer, 8 bundled instances, T1 budgets, seed 1): main-loop iterations per CPU-second rose 2.08x to 2.87x, mean 2.5x, as predicted. The move-network call went from 25 to 27 ms to 7.5 to 9 ms at N=50, and from 50 to 60 ms to 11 to 16.5 ms at N=100.

**T0** (run 20261214T033139Z-bf23d9): `c0002` and `ar-ctl-active-basin` printed identical per-instance gaps (819ee297: 3.455, d0b56585: 2.572), so the identity check passes. All arms, base included, were flagged "not repeatable with a fixed seed"; see the agent log.

**T1** (run 20261214T033212Z-06a8f6):
- Gap: -0.868 pp, 95 % CI [-1.470, -0.267], W/T/L 16/0/8, Wilcoxon p 0.028.
  - By stratum: cvrp100 -1.166, cvrp50 +0.347, vrptw100 -1.396, vrptw50 -1.255.
- PI: -0.834 pp, CI [-1.254, -0.409].
- This replicates the control's -0.93 pp.

**T2** (run 20261214T033705Z-220ce6, 2 seeds):
- Gap: -1.025 pp, 95 % CI [-1.391, -0.669], W/T/L 21/0/3, Wilcoxon p 0.000.
  - By stratum: cvrp100 -1.472, cvrp50 -0.624, vrptw100 -1.319, vrptw50 -0.683. The direction is the same on all four strata and on both problems.
- PI: -0.842 pp, CI [-1.131, -0.557].
- Harness decision: go on.

**Status**: T2 shows the predicted direction (predicted 0.4 to 0.8 pp at T2; measured 1.0 pp). T3mac is requested from the operator.
