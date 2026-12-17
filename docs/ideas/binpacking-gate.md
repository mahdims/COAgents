# 2D bin packing, admission gate G0 to G5

The gate of `docs/ideas/shared-modules-plan.md` section 11.3, for oriented 2D bin
packing, after P0 passed (`docs/ideas/binpacking-p0.md`). Code:
`problems/binpacking/adapter.py` (solution, key, eight moves, kick) and
`scripts/binpacking/gate.py` (loop, floors, oracles, controls, reports).

## G0 and the tuning round (tuning instances, dev indices 50 to 61)

12 instances in each of the 10 cells at 200 and 500 items of classes 3, 5, 7, 8 and 10;
two seeds; 40 CPU seconds on one core. The metric is 100 x (bins - bound) / bound.

- **Key.** The squared-fill tie-break beats the weakest-bin fill (better on 22
  instances, worse on 0 at 40 s): chosen.
- **Resolution.** A/A half-width 0.07 to 0.12 pp at every budget; the threshold is
  0.3 pp.
- **First floor not sound.** With the first kick (ruin 20 % of the bins, reinsert at
  random) random move choice only tied the constructive multi-start at equal CPU
  (-0.10 +- 0.13 pp at 40 s) and lost to it on two 500-item cells.
- **One tuning round** (three changes allowed, chosen with an advisor before the round):
  a local kick (the weakest bin plus one or two random bins, best of four reinsertion
  orders by bins then key, a landing with more bins kept only if every try has more),
  a constructive start for the first 10 % of the budget, and a larger evaluation cap
  per move call. On 12 instances at 500 items only the kick helped (gap 2.17 to 1.08
  bins at 20 s); the other two were not adopted.
- **Floor candidates** with the local kick (excess % at 1, 2, 5, 10, 20, 40 s; start
  3.08):

  | arm | 1 s | 2 s | 5 s | 10 s | 20 s | 40 s |
  |---|---|---|---|---|---|---|
  | random | 2.14 | 2.03 | 1.86 | 1.74 | 1.61 | 1.48 |
  | roulette | 2.21 | 2.04 | 1.89 | 1.76 | 1.61 | 1.53 |
  | sweep (fixed cyclic order) | 2.20 | 2.02 | 1.80 | 1.62 | 1.53 | **1.41** |
  | static mix (tuned on these runs) | 2.18 | 2.02 | 1.85 | 1.73 | 1.58 | 1.44 |

  The floor is **sweep**. Against the constructive multi-start at equal CPU on the
  tuning set: -0.80 +- 0.16 pp at 40 s (better on 70, same on 50, worse on 0; -0.81 at
  200 items, -0.80 at 500), -0.70 at 10 s.

Records: `agents/workstreams/binpacking-gate/reports/2026-12-16_g0_*.jsonl`.

## Pre-registration (written before any gate-set run or oracle run)

1. **Metric.** Mean 100 x (bins - bound) / bound. Paired differences per instance, 95 %
   interval (normal approximation, clustered by instance), sign test beside it.
2. **Instances.** Gate set: dev indices 62 to 81, 20 per cell, 10 cells (classes 3, 5,
   7, 8, 10 at 200 and 500 items), 200 instances. Confirmation set: indices 82 to 101.
   Tuning (50 to 61) is never reused for decisions.
3. **Frozen settings.** Key squared fill; local kick; five-order start; evaluation cap
   400; stagnation 12; basin cap 96. Floor: sweep.
4. **Budgets.** T1 = 10 s (the smallest of 1, 2, 5, 10 s at which the floor has 80 % of
   its 40 s gain). T2 = 20 s instead of the rule's 4 x T1 = 40 s, for cost; amended
   2026-12-16 before any oracle ran. Guard: a site that passes at 10 and 20 s must also
   hold at 40 s in the confirmation run before it is admitted.
5. **Threshold.** max(0.3 pp, 2 x A/A half-width), A/A of the floor on the gate set (two
   seeds), the larger half-width of the two budgets.
6. **G1.** Floor and multistart on all 200 instances, one seed, to 40 s. The floor beats
   the multistart if the interval of floor minus multistart is below 0 and the sign test
   agrees at 5 %, at both budgets, with no size stratum significantly worse. If not,
   bin packing is not admitted and no oracle counts.
7. **G2.** Indices 62 to 65 (40 instances), only:k and random-no:k for every move, one
   seed, both budgets. Fails if an only:k arm is within the threshold of the floor (its
   difference to the floor is below the threshold), or if a random-no:k arm loses at
   least the floor's margin over the multistart on the gate set at the same budget.
   Differences to random are reported beside. A move taking more than 50 % of the
   floor's CPU is flagged.
8. **G3.** All 200 instances, one seed, oracle and control run together per instance.
   One pooled comparison per site, oracle against its control:
   move-oracle / move-repeat, node-oracle / node-repeat, leave-oracle / leave-repeat,
   descent-oracle / descent-repeat; jump side: land-oracle (best of 4 landings after a
   descent sweep) / land-first (one landing plus the sweep), with land-lowkey reported
   beside, and source-oracle / land8-oracle. A site passes when the lower end of the
   interval of oracle minus control (sign reversed: improvement) is at least the
   threshold at both budgets and the sign test agrees.
   Order: G1 and A/A, then move, node, leave, land, source, descent, then G2. The joint
   site (32 trials per decision) runs only if move or node has a point estimate of at
   least 0.15 pp at either budget; otherwise it is recorded "not run (futility), not
   admitted".
9. **G4,** passing sites only: the CPU multiple T'/T where the floor's gate-set curve
   (1, 2, 5, 10, 20, 40 s, linear in log time) reaches floor(T) minus the headroom; beyond
   40 s reported as censored. Below 1.5 the site fails. On the tuning curve the floor
   gains 0.21 pp from 10 to 40 s, so 0.3 pp of headroom clears 1.5 by itself: G4 is not
   expected to bind.
10. **G5,** passing sites only: each decision charged 54 ms and 162 ms, the pick drawn
    from the top third by oracle rank; the threshold must survive at 162 ms.
11. **Confirmation:** a site passing G3 to G5 is rerun closed loop on indices 82 to 101
    at 10, 20 and 40 s.

## Results

### A/A and threshold (gate set, 200 instances)

The floor under two seeds differs on 21 to 31 of 200 instances. 95 % half-width of the
difference: 0.088 pp at 10 s, 0.083 pp at 20 s (0.07 to 0.09 at the other budgets). The
threshold is therefore **0.3 pp**.

### G1: the floor is sound

Excess over the bound (%), 200 gate instances, start 2.98:

| arm | 1 s | 2 s | 5 s | 10 s | 20 s | 40 s |
|---|---|---|---|---|---|---|
| multistart (constructive, equal CPU) | 2.59 | 2.50 | 2.44 | 2.36 | 2.26 | 2.19 |
| random | 2.09 | 1.98 | 1.80 | 1.64 | 1.46 | 1.35 |
| sweep (floor, seed 0 and 1) | 2.10 | 1.98 | 1.81 | 1.64 | 1.49 | 1.36 |

Floor minus multistart: -0.72 +- 0.13 pp at 10 s (fewer bins on 106 instances, more on
2), -0.77 +- 0.13 pp at 20 s (110 against 3), sign test p < 0.001; at 200 items -0.84 and
-0.81, at 500 items -0.60 and -0.74. G1 passes. Sweep and random are level on the gate
set (sweep was 0.06 pp ahead on tuning).

The published-metaheuristic reference of G1 was not run: the published instances were
not downloaded.

The floor's curve gains 0.15 pp from 10 to 20 s and 0.28 pp from 10 to 40 s, so a
headroom of 0.3 pp at 10 s is worth more than 4 times the CPU (G4).
