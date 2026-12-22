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

### G3: no site passes

All 200 gate instances, one seed, budgets 10 and 20 s. Headroom is control minus oracle
in pp of excess over the bound (positive: the oracle is better); "better/same/worse"
counts instances by bins; a site passes when the lower end of the interval is at least
0.3 pp at both budgets and the sign test agrees.

| site | oracle | control | headroom @10 s | headroom @20 s | passes |
|---|---|---|---|---|---|
| move | all 8 moves from one node | best of 8 retries of one random move | -0.04 +- 0.08 (10/175/15) | -0.05 +- 0.08 (8/183/9) | no |
| node | one move on up to 8 nodes | 8 retries of one random node | +0.08 +- 0.09 (17/175/8) | +0.07 +- 0.06 (13/183/4) | no |
| descent | all moves, scored after a descent sweep | 8 retries, same scoring | +0.04 +- 0.06 (13/180/7) | +0.05 +- 0.09 (15/170/15) | no |
| leave | a step or a jump now, whichever is lower | best of 2 retries of the step | +0.24 +- 0.09 (35/164/1) | +0.12 +- 0.08 (27/166/7) | no |
| landing | best of 4 landings after a sweep | one landing plus the sweep | +0.13 +- 0.09 (24/169/7) | +0.14 +- 0.10 (26/167/7) | no |
| landing, lowest key | the landing with the lowest key, swept | one landing plus the sweep | -0.04 +- 0.09 | +0.01 +- 0.08 | no |
| source | landings from up to 8 stored minima | best of 8 landings from the best | -0.05 +- 0.08 | +0.04 +- 0.07 | no |
| joint | not run: move and node stayed below 0.15 pp (futility rule) | | | | no |

- **Move side: nothing to choose.** Picking the best of the eight moves is no better
  than retrying one random move as often (-0.04 pp), and choosing the node or looking
  one sweep ahead adds less than 0.1 pp. The move and node oracles are free, so a
  learned head can only do worse. (The descent oracle in this run was charged for its
  lookahead sweep by mistake; see the amendment.)
- **Jump side: real but small.** Choosing when to leave (+0.24 pp at 10 s, sign test
  p < 0.001) and choosing among four landings (+0.13 and +0.14 pp, p < 0.005) beat their
  controls consistently but stay below the threshold; the lower ends are 0.16 and 0.04
  pp. The leave oracle's jump option includes a free descent sweep of the landing, so
  part of its gain is the landing choice again. Picking the landing by its key before
  descent gains nothing, the same pattern as on routing (H0(c)).
- **G4 and G5** were not reached: no site passed G3.

### G2: one move carries the search

Indices 62 to 65, 40 instances, one seed. Difference to the floor (sweep) in pp; the
floor's margin over the multistart on these instances is 0.59 pp at 10 s and 0.68 pp
at 20 s.

| move | only this move, @10 / @20 s | all but this move, @10 / @20 s |
|---|---|---|
| relocate | +0.39 / +0.44 | -0.02 / -0.09 |
| swap | +0.40 / +0.32 | -0.00 / +0.02 |
| swap 2-1 | +0.58 / +0.66 | +0.10 / -0.02 |
| empty | +0.47 / +0.48 | +0.05 / -0.05 |
| reorder | +0.54 / +0.42 | -0.10 / -0.04 |
| block | +0.65 / +0.64 | +0.03 / -0.07 |
| merge-split | **-0.09 / -0.13** | +0.08 / -0.06 |
| ruin | **+0.17 / +0.05** | -0.02 / -0.05 |

- **Fails rule (a).** Merge-split alone is level with the floor (slightly ahead, not
  significantly), and ruin alone is within the threshold at both budgets. Each of these
  two moves repacks whole bins and is close to a complete search, as section 11.4
  expected; the item moves add nothing measurable on top of them.
- **Passes rule (b).** Removing any one move costs at most 0.10 pp, far below the
  floor's margin over the multistart.
- No move takes more than half of the floor's CPU (swap has the largest share, 35 %).

### Gate table (first run, superseded by the rerun below)

| | Bin packing, move side | Bin packing, jump side |
|---|---|---|
| P0 | Passes: 12 of 30 cells with room | same |
| G0 | Threshold 0.3 pp (A/A half-width 0.08 to 0.09 pp) | same |
| G1 | Passes the multistart guard (0.72 to 0.77 pp); published reference not tested | same floor |
| G2 | Fails: merge-split alone matches the floor, ruin alone is within the threshold | not applicable |
| G3 | Fails: move -0.04, node +0.08, descent +0.04 pp; joint not run (futility) | Fails: leave +0.24 / +0.12, landing +0.13 / +0.14, source -0.05 / +0.04 pp; lower ends below 0.3 |
| G4, G5 | Not reached | Not reached |
| Outcome | **Not admitted** | **Not admitted** |

Bin packing is not a transfer target for the move network or the jump decisions.
By section 11.2 item 5 the search for a far-transfer problem for the move network stops
here. The jump-side decisions show the same pattern as the routing landing check:
consistent, significant and below the threshold. If a lower bar is ever chosen for
the jump side, the leave and landing sites here are the candidates, and they would
first need the closed-loop confirmation at 40 s on indices 82 to 101.

Records: `agents/workstreams/binpacking-gate/reports/2026-12-17_g1.jsonl`, `_g3.jsonl`,
`_g2.jsonl`. Reproduce with `gate.py aa|report|sites` on those files.

## Amendment 2026-12-17: rerun on the bounded move set (written before any bounded run)

The results above stay in the record. Section 11.4's bounding step was skipped, and two
oracles were mis-specified: the descent oracle charged its lookahead sweep to the kept
trial, and the source oracle chose among jump landings instead of basin bests. Both
are fixed in the code. One rerun, no second bounding or tuning round.

1. **Move set.** Merge-split and ruin are bounded to one improving change per call
   (`--bounded 6,7`). Empty alone was +0.47 pp, outside the threshold, so it stays as it is.
2. **Floor check (G1 move-set rule).** Tuning indices 50 to 61, 120 instances, seeds 0
   and 1, read at 10 and 20 s, unbounded and bounded sweep in the same batch. Passes if
   bounded minus unbounded is at most +0.15 pp (point estimate) at both budgets. The
   floor stays sweep; bounded random is reported beside.
3. **Instances.** Indices 62 to 81 are retired. Rerun set: 102 to 121, the same 10 cells,
   200 instances. 82 to 101 stay for confirmation.
4. **Threshold.** Re-measured: max(0.3 pp, 2 x A/A half-width) of the bounded floor on
   the new set, seeds 0 and 1.
5. **Frozen.** Budgets 10 and 20 s, metric, pass rules and all other settings as
   pre-registered. One seed.
6. **Runs, in order.** G1 (floor with two seeds, random, multistart; 200 instances; same
   rule). G2 (only:k and random-no:k for all 8 moves on indices 102 to 109, 80 instances,
   rules (a) and (b)). Leave pair; landing oracle, first and lowest-key; source oracle
   against the best of 8 landings: 200 instances. Move and node pairs: 200 instances.
   Descent pair with the free sweep on indices 102 to 105 (40 instances) first, extended
   to all 200 only if its headroom is at least 0.15 pp at either budget, otherwise "not
   extended (futility), not admitted". Joint: the futility rule of item 8.
7. **Stop rules.** If the floor check or G1 fails, the test ends, the original outcome
   stands, and it is recorded that bounding costs the floor. If G2 rule (a) fails again,
   the move side is not admitted and the move, node, descent and joint pairs are not run;
   the jump side still runs. A site passing G3 goes to G4 (floor curve to 40 s on the new
   set), G5 and confirmation on 82 to 101 at 10, 20 and 40 s. Otherwise the rerun table
   is final and replaces the gate table, with the original kept beside it.

## Rerun results (bounded move set)

**Floor check passes.** Tuning indices 50 to 61, two seeds: bounded sweep minus unbounded
sweep +0.11 +- 0.08 pp at 10 s and +0.07 +- 0.08 pp at 20 s, inside the +0.15 pp
allowance (bounded random +0.15 and +0.08).

**A/A.** Bounded floor on indices 102 to 121, two seeds: half-width 0.055 pp at 10 s and
0.048 pp at 20 s; the threshold stays **0.3 pp**.

**G1 passes.** Floor minus multistart: -0.60 +- 0.13 pp at 10 s (fewer bins on 82
instances, more on 3) and -0.67 +- 0.13 pp at 20 s (91 against 1), p < 0.001; 200 items
-0.72 and -0.75, 500 items -0.47 and -0.59.

**G2 fails rule (a) again.** Indices 102 to 109, 80 instances; difference to the floor
in pp, @10 / @20 s; the floor's margin over the multistart here is 0.66 / 0.72 pp.

| move | only this move | all but this move |
|---|---|---|
| relocate | +0.56 / +0.59 | -0.00 / +0.05 |
| swap | +0.44 / +0.46 | +0.20 / +0.05 |
| swap 2-1 | +0.63 / +0.56 | +0.01 / +0.06 |
| empty | +0.52 / +0.51 | -0.01 / +0.04 |
| reorder | +0.59 / +0.70 | +0.04 / +0.04 |
| block | +0.64 / +0.68 | +0.06 / +0.07 |
| merge-split (bounded) | **+0.24 / +0.16** | +0.06 / +0.13 |
| ruin (bounded) | **+0.18 / +0.09** | +0.12 / +0.13 |

Bounded to one change per call, merge-split alone and ruin alone are still within the
0.3 pp threshold of the floor at both budgets (though now behind it, by 0.24 and 0.18 pp
at 10 s). Rule (b) passes: no removal costs more than 0.20 pp. By the stop rule the move
side is **not admitted**, and the move, node, descent and joint pairs are not run. The
jump-side pairs run on the bounded set.

**Jump side on the bounded set: no site passes.** Indices 102 to 121, 200 instances:

| site | headroom @10 s | headroom @20 s | passes |
|---|---|---|---|
| leave | +0.21 +- 0.08 (38/160/2) | +0.16 +- 0.08 (32/165/3) | no |
| landing (best of 4 after a sweep, against one) | +0.15 +- 0.07 (27/170/3) | +0.16 +- 0.08 (29/167/4) | no |
| landing, lowest key before the sweep | -0.04 +- 0.07 | -0.02 +- 0.07 | no |
| source (corrected: 8 stored basin bests, against 8 landings from the best) | -0.03 +- 0.08 | -0.04 +- 0.08 | no |

Leave and landing again beat their controls on almost every instance where they differ
(sign test p < 0.001) and again stay below 0.3 pp; the lower ends are 0.13 and 0.07 pp at
10 s. The corrected source oracle gains nothing.

## Final gate table (rerun, bounded move set)

| | Bin packing, move side | Bin packing, jump side |
|---|---|---|
| P0 | Passes: 12 of 30 cells with room | same |
| G0 | Threshold 0.3 pp (A/A half-width 0.05 pp) | same |
| G1 | Passes the multistart guard (0.60 to 0.67 pp); published reference not tested | same floor |
| G2 | Fails rule (a): bounded merge-split alone +0.24 / +0.16 pp and bounded ruin alone +0.18 / +0.09 pp from the floor | not applicable |
| G3 | Not run (stop rule after G2); first run, unbounded: move -0.04, node +0.08, descent +0.04 pp | Fails: leave +0.21 / +0.16, landing +0.15 / +0.16, source -0.03 / -0.04 pp |
| G4, G5 | Not reached | Not reached |
| Outcome | **Not admitted** | **Not admitted** |

**What this means for the plan.** By section 11.2 item 5, the search for a far-transfer
problem for the move network stops: on bin packing, as on routing and job shop, choosing
among moves is not worth a network, and here two whole-bin repacking moves carry the
search even when bounded. On the jump side, the leave and landing decisions are the only
consistent effects across problems (the same pattern as H0(c) on routing): real, about
half the threshold, and with a cheap stand-in (lowest landing key) that captures none of
it. Whether to lower the bar for jump-side decisions, and so run G4, G5 and the
confirmation for leave and landing, is a design decision for the shared-modules plan,
not something this gate can settle.

Rerun records: `agents/workstreams/binpacking-gate/reports/2026-12-17_rerun_*.jsonl` and
`2026-12-18_rerun_g3jump.jsonl`.

## Code changes after the review (2026-12-22)

These change no reported number; every record above was produced before them.

- Ruin now checks the evaluation cap inside the reinsertion loop as well. The recorded
  runs checked it once per attempt, so one ruin call could do more than `eval_cap`
  packings. Its CPU was charged, so the comparisons stand.
- With `--seed-share`, the trace now starts with the multistart's own improvements, and
  `at()` fails for a budget before the first solution instead of crediting a later one.
  Only the tuning diagnostic used a seed share, and its first entry came before both
  budgets.
- The resume key of `run` now includes the budgets and the mix weights.
- The rerun G1 numbers above were first quoted one budget early (5 and 10 s instead of
  10 and 20 s); corrected.

## Amendment 2026-12-22: lower bar for the jump side (written before any run on indices 82 to 101 or 122 to 141)

Mahdi decided on 2026-12-22 that the jump side gets a lower bar. The move side keeps the
old result. A lower bar would not change it: the move oracle is at -0.04 pp, the node
oracle's interval contains zero, and G2 fails.

1. **Bar (jump side).** A site passes if, at each of 10, 20 and 40 s, its point estimate
   is at least 0.10 pp (twice the A/A half-width), the lower end of its interval is above
   0, and the sign test is under 5 %. This bar was chosen after seeing the rerun. On the
   rerun, leave (lower ends 0.13 / 0.08) and landing (0.08 / 0.08) would pass it, so the
   rerun only generates the hypothesis, and only the fresh instances below decide.
2. **Leave is not carried forward.** Its oracle decides at every step. On the floor's
   curve (about 0.12 pp per doubling of CPU) its headroom is used up at about 2 ms per
   decision, far below a network call. It also jumps 2.4 times as often as its control
   (2,541 against 1,073 per run), so its gain may come from a static setting.
   Before anything else, a static check runs stagnation 4, 6 and 8 against 12 on the
   tuning indices 50 to 61, 120 instances, 20 s, seed 0 (Mac, about 3 CPU-hours). This
   check is report-only.
3. **G4 (cost).** The same check as before, on the confirmation floor's curve, run to
   80 s, with the multiple for the lower end of the interval reported beside it.
4. **G5 (price), landing only, decides admission.** This uses a new arm, `land-net@<ms>`.
   It draws 4 kicks and charges all of them, plus <ms> per jump. It picks uniformly from
   the best 2 of the 4 by swept key, and only the sweeps of the 3 landings not kept are
   free. Prices are 2, 6, 18 and 54 ms.
   By the original rule (54 / 162 ms), landing fails on arithmetic alone: 54 ms leaves
   about a quarter of the jumps. The amended rule: the bar of point 1 must hold at 6 ms
   against land-first, and a landing head is built only if it measures at most 2 ms per
   jump on the same core. The 54 ms row is reported as the original rule.
5. **Confirmation.** Indices 82 to 101 and 122 to 141, 400 instances, same ten cells,
   bounded move set (`--bounded 6,7`), local kick, stagnation 12. Arms:
   - the floor (sweep) with seeds 0 and 1, run to 80 s, for A/A and the curve;
   - land-first, land-oracle and land-net@2/6/18/54 with seed 0, run to 40 s.
   One run, no repeat.
6. **Where.** Fir, one core per task, one node type, all arms of an instance in one
   task. The A/A and the curve are measured again there. About 65 CPU-hours.

## Confirmation results (amended bar, 2026-12-22)

Fir job 12432373: 400 tasks, one core each, all completed. Instances: indices 82 to 101
and 122 to 141, 400 instances. Records:
`agents/workstreams/binpacking-gate/reports/2026-12-22_confirm_fir.jsonl`.

**A/A on Fir.** Floor seed 0 minus seed 1: -0.007 +- 0.052 pp at 10 s, -0.017 +- 0.045 at
20 s, -0.039 +- 0.050 at 40 s and +0.001 +- 0.056 at 80 s. The resolution is as planned.

**Floor curve** (excess over the bound): 1.753 % at 10 s, 1.619 % at 20 s, 1.504 % at
40 s and 1.371 % at 80 s, about 0.12 to 0.13 pp per doubling.

**Landing** against land-first (the control minus the arm, in pp; better/same/worse;
sign p). Pass means a point of at least 0.10, a lower end above 0 and p < 0.05 at all
three budgets.

| arm | @10 s | @20 s | @40 s | jumps | passes |
|---|---|---|---|---|---|
| land-oracle (free) | +0.069 +- 0.060, 42/347/11, <0.001 | +0.063 +- 0.050, 39/351/10, <0.001 | +0.063 +- 0.054, 38/351/11, <0.001 | 2,009 | no |
| land-net@2 | +0.030 +- 0.055, 35/348/17, 0.018 | +0.005 +- 0.058, 33/349/18, 0.049 | +0.041 +- 0.057, 33/352/15, 0.013 | 1,540 | no |
| land-net@6 | +0.012 +- 0.057, 33/348/19, 0.070 | -0.018 +- 0.060, 31/347/22, 0.272 | +0.030 +- 0.057, 31/352/17, 0.059 | 1,260 | no |
| land-net@18 | -0.026 +- 0.059 | -0.055 +- 0.063 | -0.023 +- 0.061 | 849 | no |
| land-net@54 | -0.138 +- 0.069 | -0.117 +- 0.060 | -0.112 +- 0.066 | 453 | no |

land-first makes 1,726 jumps.

- **G3 at the lower bar: fails.** The free landing oracle is real: it wins on about 4
  instances for each one it loses, and p < 0.001. Its size is 0.06 to 0.07 pp, below the
  0.10 pp point. That is less than half the rerun's +0.15 pp, the expected shrinkage for
  a bar chosen after seeing the rerun.
- **G4.** The free headroom is worth about 1.4 to 1.5 times the CPU on the floor curve.
  The lower end of the interval is worth about 1.05 times.
- **G5 fails at 6 ms**, the deciding price: the interval contains 0 at every budget. At
  54 ms (the original rule) landing loses 0.11 to 0.14 pp.
- **Leave** was not carried forward (point 2 of the amendment). The static check on the
  tuning indices found no gain from jumping sooner. Stagnation 8, 6 and 4 against 12 were
  within +-0.1 pp of it at 5, 10 and 20 s, with intervals containing 0
  (`reports/2026-12-22_stagnation.jsonl`).

**Result at the lower bar: the jump side is not admitted either.** The final result is
unchanged: 2D bin packing is not admitted on either side. One thing does hold up on fresh
instances: a better landing choice is worth a small, consistent amount (about 0.065 pp,
or about 1.4 times the CPU). But a head would need to cost under about 2 ms per jump just
to keep part of it, and even a 2 ms head fails the bar here.
