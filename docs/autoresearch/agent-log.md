# Research agent log

## 2026-12-13, first run: orient, diagnose, ideate

### What I did

1. Read design.md sections 4, 6 and 7, METHOD_NOTES.md, memory-reduction.md, inference-speed.md, the harness README and parts of the neural CO review.
2. Ran one harness batch on dev1 at T1, 4 workers, with three arms: `base` (pinned 63300dcf), `hgs` and `alns`. Idea id `0000-diag`; it is appended to the ledger.
3. Traced 12 bundled instances outside the harness: instance_1 to instance_3 of NeuOpt_50, NeuOpt_100, MVMoE_data_50 and MVMoE_data. I cannot tell whether they overlap dev1 or the holdout. Settings: 4x the T1 CPU budget, one thread, seed 1.
   - Recorded: CPU time per phase, every iteration's time, the history size and the incumbent.
   - Gaps are against my own PyVRP HGS run of 60 s CPU per instance. No reference file was read.
4. Two follow-up instrumented runs at T1 budgets on the same 12 instances:
   - the outcome of each move (better, equal or worse than its parent);
   - the landing cost of each jump and how its basin evolves;
   - the cost of a network-free descent from each landing;
   - which moves break feasibility.

The scripts are in `diagnosis/`. They expect `tr/`, `ref/` and `ins*/` output folders next to them.

### Diagnosis

Harness, dev1, T1 (24 instances, one seed), mean gap in pp:

| Arm | Gap | PI | cvrp50 | cvrp100 | vrptw50 | vrptw100 |
|---|---|---|---|---|---|---|
| base | 3.49 | 18.1 | 2.83 | 3.76 | 2.48 | 4.90 |
| HGS | 0.12 | 95.9 | | | | |
| ALNS | 4.19 | 8.1 | | | | |

- ALNS minus base: +0.70 pp, CI [-0.34, +1.77], so at T1 COAgents is level with the in-repo ALNS on gap. It is behind HGS only (-3.37 pp, 24 of 24 instances).
- The HGS PI of 95.9 is an artefact. The HGS arm writes one incumbent, at the end.

Where the CPU time goes (12 traced instances, means):

- **Startup.** 1.86 s of CPU before the main loop (19 % of a 10 s budget, 9 % of 20 s):
  - imports 1.34 s, of which `torch_geometric` takes about 0.42 s and is never used (`model/layerGraphEmbedding.py` imports it; its only uses are commented out);
  - model loading 0.15 s;
  - warm start 0.14 s (N=50) to 0.51 s (N=100).
  - The first incumbent is written only after the warm start. With PI counting 100 % until then, startup alone accounts for roughly 10 to 19 pp of base's PI of 18.
- **Loop.** The move network takes 88 % to 92 % of loop CPU. Then the jump (4 % to 7 %), embedding (2 %) and the 19 operators (1 %).
  - Time per iteration is linear in the number of stored solutions K: 3 to 18 ms + 0.6 ms (N=50) to 1.35 ms (N=100) per solution.
  - Iterations per CPU-second: 31 at N=50, 13 at N=100. About 250 iterations by T, so the beam step (after iteration 127) does run.
  - Mean K up to T is 49; mean active basin 16.
- **Search-budget curve** (gap against own HGS-60 s reference, 12 instances): 9.9 % after warm start, 6.1 % at T/2, 4.48 % at T, 3.35 % at 2T, 2.72 % at 4T. Two consequences:
  - speed alone is worth at most about 1.1 pp per doubling here;
  - about 2.7 pp remains at 4T, where HGS is at 0.1 pp at T. That residual is a search-quality ceiling, not a speed one.
- **Move outcomes** (3,390 moves): 43 % improve on the parent, 47 % return an equal cost (a no-op for that operator) and 9 % are worse.
  - Equal and worse children are masked, so 56 % of network calls buy nothing new.
  - On CVRP, about a third of all moves produce capacity-infeasible children from feasible parents. The cause is the PyVRP operator wrappers (card 0003).
- **Jumps** (131 at T1): they land +35 % (beam), +58 % (simple) and +64 % (Hellinger) above the incumbent.
  - The network then spends 22 to 28 moves per basin.
  - Only 21 % to 50 % of basins come back within 0.5 % of the incumbent.
  - The median basin minimum is +1.1 % to +2.1 % above it.
  - A network-free sweep over the 19 moves from the same landings costs about 0.06 s, the cost of two or three network moves, and reaches a similar median (card 0001).
- RWPE features: `layerGraphEmbedding.py:103` raises a RuntimeWarning ("invalid value encountered in matmul") on every call. I checked 191 calls and the output contained no NaN, so the warning looks spurious (Accelerate BLAS); it was not investigated further.

### Cards (ranked by the ceiling they attack)

1. 0001: descend each new basin's root without the network (core, B). Attacks the per-basin quality and recovery cost. Prediction: -0.5 pp or better on gap at T1.
2. 0002: move network on the active basin only (core, B). Throughput ceiling. Prediction: about -1.0 pp on gap at T1, -0.4 to -0.8 at T2.
3. 0003: PyVRP operator penalty in scaled units (adapter, B, bug fix). Prediction: CVRP -0.3 to -1.0 pp, VRPTW neutral.

Not carded, for the backlog:

- **Re-use the last scores after a no-op or worse move.** 56 % of moves leave no new expandable solution, and a stored equal-cost child is a near-duplicate. Skip storing duplicates and take the next-best untried pair from the previous scores without a new forward pass. Same speed ceiling as 0002 and compounds with it. Core, class B.
- **Startup.** Drop the unused `torch_geometric` import and make `networkx` and `h5py` lazy (about 0.45 s of CPU). Write the initial solution as an incumbent before the models load. Trajectory-identical, so class A. Mostly a PI and metric effect (several pp of PI, under 0.1 pp of gap). Label it as such if it is carded.
- Cache `compute_neighbours` per instance in the PyVRP wrappers. It is rebuilt on every operator call; speed only.

### Process friction

- **The harness prints no throughput, no time to first incumbent and no anytime curve**, and the raw runs are off limits. To see where time goes, or how gap evolves, I had to write my own tracer and compute my own HGS references. A per-arm line with iterations or second, CPU time at the first incumbent, and gap at T/4, T/2 and T would have saved most of that.
- **`scripts/profiling/profile_run.py` reads `BestObj.json`** (for its gap and its stopping rule), which is forbidden here, so it could not be used as it is. `memory_probe.py` and others take `-d dataset/...` and may do the same; I did not check.
- **I have no way to know which bundled instances are in dev1 or in the holdout.** I profiled on instance_1 to instance_3 of each dataset and could be looking at holdout instances. A list of instance names that are safe for diagnosis would remove that doubt.
- **HGS PI is meaningless**: the arm writes one incumbent at the end, so its PI is about 96. The brief said ALNS sits at 1.5 to 2.5 pp; the harness shows 4.19 pp on dev1 at T1, statistically tied with base.
- **Run times.** A 3-arm T1 (72 runs) took 280 s of wall time with 4 workers on a machine at load 26. A 2-arm T1 should be about 3 min. Every run, including a diagnostic one, is appended to the ledger. I used the idea id `0000-diag` to keep it apart; a `--no-ledger` or diagnostic flag would be cleaner.
- **`xargs -I{}`** with long command lines failed silently ("command line cannot be assembled") and cost one round. This is my tooling, not the harness.
- **`T1` budgets and history size.** The inference-speed numbers (5.4x for active-basin, 1,000 iterations) do not transfer to T1 budgets, where history is about 3x shorter. Measured costs in the docs need their budget stated before they are reused.
