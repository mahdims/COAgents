# What should the learning control? A design pass after the headroom checks

Status: proposal (2026-12-31). Design only: nothing here was run or trained. It proposes
four directions and one cheap, no-training test for each. The choice of direction is
Mahdi's; no test starts before it.

Sources: `docs/ideas/shared-modules-plan.md` (section 11), `docs/ideas/binpacking-gate.md`,
`docs/ideas/jssp-e2-baselines.md`, `docs/literature/neural-co-review.md`,
`docs/literature/sota-and-benchmarks.md`, and the research log on branch
`autoresearch/research-log` (427c1ea6): `docs/autoresearch/agent-log.md`,
`ideas/round10-review.md`, `ideas/round10-close.md`, `ideas/0021-jumps-and-landings.md`.
Gaps are in percentage points (pp) of cost against the 60 s HGS reference; negative is
better.

## 1. What the evidence says

Today the learning controls three picks: which move to apply, when and where to jump, and
which landing to keep. All three have been bounded with oracles that cost nothing:

| Pick | Gain of a free oracle (pp, positive means the oracle is better) | Where |
|---|---|---|
| Move inside a basin | 0.045 over never calling the network, interval includes 0 | routing, round 10 |
| Leave timing (late descent refunded) | 0.119 | routing, card 0021 |
| Jump for free | 0.113 | routing, card 0021 |
| Best of 4 landings with hindsight | 0.066 | routing, card 0021 |
| Every step-level oracle | tie with uniform random | job shop |
| Move side; landing oracle | fails G2; 0.065 | bin packing, confirmation |

Three readings follow, and every direction below is screened against them.

1. **A pick among options the search can afford to try has no value.** One move is a
   1.6 ms local search and one jump is about 30 ms. In 60 s the search tries most of what
   a picker would choose between. Trying beats choosing.
2. **More of the same per second is worth little.** Doubling iterations bought about
   0.19 pp, and 43 % of the budget comes after the last new best. The distilled student
   in `main` is a price fix and its gain is already taken.
3. **The search stalls on what it generates, not on what it picks.** Every new basin is a
   rebuild of three routes of the incumbent followed by descent. Basins end a median
   2.4 % above the incumbent. A random rebuild of three routes ties the learned beam,
   and uniform route choice ties the heat-map's choice.

The only large effects on the jump side so far concern **how much is reopened and how
close to the incumbent**, not which part:

- routing: rebuilding three routes of the incumbent against a full heat-map jump,
  1.34 pp (round 5, `nobeam`);
- bin packing: a local kick (the weakest bin plus one or two others) against a random
  20 % kick roughly halved the gap at 20 s (2.17 to 1.08 bins, G0 tuning).

Every test of **which** part to reopen has been null: uniform route choice, constant
extension logits and random ruin of three routes all tie the learned beam (round 5),
and rounds 5 and 9 put every jump-strength variant on one curve, with smaller jumps
returning to the incumbent more often. Those tests chose among whole routes or among
landings from one generator. None used information about where the solution is wrong.

So a learned decision can pay only where three things hold together: the options are
too many or too costly to try out, they differ a lot in outcome, and the information
that separates them is in the search trajectory. Move, leave and landing picks fail the
first condition at 100 customers.

**Size of the prize.** The measured figure is that the no-network floor was 1.49 % from
the 60 s HGS references at the full budget on the 600-instance set (plan section 11.1,
2026-12-15). The gap of today's `main` is unmeasured: the round 11 run files on Fir
hold it and it has not been read out. Step 0 does that.

## 2. Generality, stated plainly

The goal is shared trajectory-level modules, pretrained once and adapted to new problems.

- **The evidence argues against sharing step-level pickers.** Three problems (routing,
  job shop, bin packing) show no headroom for move, leave or landing picks. Pretraining
  a module for those picks would transfer a tie.
- **The evidence does not yet speak on element-level decisions**: which parts of a
  solution to reopen, which stored solutions to combine. No oracle of that kind has been
  run on any problem. These decisions keep the goal's shape: the shared module reads the
  trajectory and scores elements; the per-problem part supplies the elements, the repair
  and the moves.
- **If the oracles of directions A and B both show no headroom on routing**, and A's
  also at the larger instance size in its test, I would read that as evidence against
  the shared-module goal as a performance claim. What would remain is a portability
  claim: one loop and one adapter contract across problems, which the code already has.
  One failed oracle alone does not carry that conclusion (see the caveat in A).

## 3. Step 0, shared by all directions (no new idea, one small run)

1. **Read out the prize.** The absolute gap of `main` and of the no-network arm to the
   60 s HGS references on gdev2, by stratum, from the round 11 run files (30 s at 50
   customers, 60 s at 100). No run is needed. ALNS at the same budget is the one arm
   missing for the full comparison.
2. **Locate the gap.** Save the final routes of `main` (runs keep costs only today) and
   compare them with the reference routes: the share of edges that differ, and whether
   the difference sits in two or three routes or is spread over the solution. A
   concentrated difference favours direction A; a spread one favours B or C. This
   also fixes A's oracle: if more than 60 % of customers have a neighbour that differs
   from the reference, a draw from "the differing customers" is close to a random draw
   and cannot serve as an oracle.

## 4. Directions

Each test gives two numbers, kept apart on purpose:

- **frame gain**: the non-learned version against `main`;
- **learning headroom**: an oracle against a control of the same size and price.

Bin packing and job shop failed on the second number. Lines are set before the run. Go
needs a point estimate at or under -0.30 pp, an interval that excludes 0, and the same
sign on CVRP and VRPTW. Kill is anything above -0.15 pp. This is a screening line and
is softer than gate step G3 of the plan (section 11.3), which wants the whole interval
past 0.30. A direction that passes here goes through G3 as written, G4 (worth more than
1.5 times the CPU), the priced stand-in of G5 and a confirmation run before any
training. A frame gain under 0.5 pp that
adds more than 30 lines is held for Mahdi under the simplicity rule in any case. All
tests use the tracer on gdev2 at the T2 budgets (30 and 60 s charged CPU), two fresh
seeds, arms interleaved per instance, with `main` and the no-network arm as anchors.
MCND is in none of them.

### A. What to reopen (recommended first)

**What the learning controls.** At a jump, a score per customer decides which set of
customers is taken out of the incumbent and reinserted. Today the jump reopens three
whole routes, and the choice of routes has no measurable effect.

**Why it can pay where picks did not.** There are 120 ways to choose 3 of 10 routes and
the search makes over 100 jumps per run, so it tries them. There are about 10^13 ways to
choose 10 of 100 customers, so this decision cannot be tried out. NDS, the learned
method closest to HGS on routing in the review, learns this decision.

**Against it.** All choice-level results on the jump side are null (section 1). The
hindsight pick among four landings (0.066 pp) does not bound this direction, because
its four landings come from one generator at one strength and none is informed; but
that is an argument, not a measurement. Random ruin of three routes ties the beam, so I
expect little frame gain from the random and string arms below. The case for A rests
on the oracle.

**Shared contract.** Elements are whatever the adapter can remove and reinsert:
customers, operations, items, arcs or commodities. The shared module scores elements
from the trajectory (how often an element's neighbours changed across basin minima, how
the stored minima disagree, the learned heat-map where one exists). Repair is the
adapter's, or a frozen public model's. The bin packing kick already has this form.

**Test A1** (one batch, 14 arms, 5,600 runs, about two hours on one Fir node). Sizes
scale with the instance: small is 10 % of the customers, large is 30 %, which matches
what a three-route rebuild reopens.

| Arm | Reopened set, then greedy reinsertion and descent | Sizes | Role |
|---|---|---|---|
| `main`, `never` | as shipped | | anchors |
| `rr3` | 3 random routes, no network | | existing jump-side bar |
| `rand` | customers uniformly at random | small, large | control |
| `str` | spatially adjacent strings of customers (as in SISRs) | small, large | non-learned floor |
| `ref` | drawn from the customers with a neighbour that differs from the reference solution | small, large | oracle, diagnostic only |
| `ref-route` | the customers of one reference route that the incumbent does not contain | about small | oracle aligned to one fix, diagnostic only |
| `agree` | the customers whose neighbours vary most across stored basin minima | small, large | trajectory rule, no network |
| `heat` | the customers whose two incumbent edges have the lowest heat-map probability | small, large | learned signal, no training |

- **Frame gain:** the better of `str` and `rand` against `main`, per size.
- **Learning headroom:** the better of `ref` and `ref-route` against the better of `str`
  and `rand` at the same size.
- **Kill:** both oracles are within 0.15 pp of that control at both sizes. Then these
  oracles show no headroom for choosing what to reopen at this instance size, and A is
  not pursued at this size.
- **Report:** per arm, landing distance from the incumbent, returns to the incumbent
  and repeated minima, since earlier jump variants differed mainly in strength; and how
  much of the oracle's margin `agree` and `heat` recover. If the heat-map recovers a
  good share, the learned jump gains a use without training.
- **Scale check, only if the headroom is between the lines or passes:** `rand`, `str`
  and both oracles on 50 generated instances with 400 customers (these arms need no
  network; references at 240 s). The criterion in section 1 predicts that headroom
  grows with size.

Caveats: several near-optimal solutions exist, so the oracles are informed choosers and
not strict upper bounds; `ref` is dropped if step 0 shows the differing set is most of
the solution. The oracles read reference routes, which no candidate may do. The
heat-map arm needs a new customer-level rule; the unused destroy code in
`problems/vrp/distoryHH.py` works on edges and has its own repair.

Cost: about 150 lines for the removal rules and greedy reinsertion in the tracer; no
solver change until a line is passed.

### B. What to combine

**What the learning controls.** Which stored basin minimum is combined with the
incumbent, and which of its routes are inherited. The history keeps up to 32 basin
minima and uses them only as network input. HGS, the solver ahead of us, gets its new
starting points this way.

**Why it can pay.** The choice of partner and of routes to inherit is large, and each
child costs a descent to evaluate.

**Against it.** Restarting from one of the four best stored minima was slightly worse
(+0.17, round 5). Stored minima are worse than the incumbent, so most inherited routes
are worse too. The hindsight pick among four landings was worth 0.07 pp, and a partner
pick may behave the same.

**Shared contract.** Elements two solutions agree on are kept and the rest is reopened,
which reduces to A's repair. On a network design problem this is the standard device of
fixing the arcs that good solutions agree on.

**Test B0, free, rides in the A1 batch.** The shadow count proposed in round 10 and
never run: log every feasible route seen during a run, and at the end compute the best
replacement of two or three incumbent routes by logged routes. Go to B1 if the mean
potential gain is at least 0.25 pp and positive on both problems.

**Test B1, only if B0 passes:**

| Arm | Jump | Role |
|---|---|---|
| `x-rand` | copy 2 random routes of a random stored minimum into the incumbent, drop the duplicated customers, reinsert the unserved, descend | non-learned floor |
| `x-4draws` | best of 4 children from one random partner, by hindsight, uncharged | control |
| `x-best4` | best of 4 children from 4 partners, by hindsight, uncharged | oracle |

Frame gain is `x-rand` against `main`; learning headroom is `x-best4` against
`x-4draws`. Cost: about 80 lines in the tracer.

### C. What to charge

**What the learning controls.** A penalty per edge that is added to the cost the local
search sees, so that a stalled search is pushed off its local minimum without discarding
the solution. Guided local search does this with a fixed rule. Its routing results are
not in the project's literature index and were not checked for this note; that check
is part of C0.

**Why it can pay.** A jump throws away the basin and rebuilds; a penalty keeps the
solution and moves it. The choice of which edges to penalise is as large as A's.

**Against it.** Generality is weaker: it needs a cost that is a sum over elements, which
holds for routing and network design but not for makespan or bin count. Engineering is
heavier: the seven in-house moves and the twelve PyVRP operators must all run on a
changed distance matrix.

**Test C0, code reading only:** confirm that all 19 moves can take a penalised matrix
and what a matrix change costs per stall. Stop here if it is more than a few
milliseconds.

**Test C1:**

| Arm | At a stall | Role |
|---|---|---|
| `gls` | penalise the incumbent's edges with the largest cost / (1 + penalty), descend on the penalised cost; jump only after 5 rounds with no new best | non-learned floor |
| `gls-rand` | the same number of edges at random | control |
| `gls-ref` | only edges absent from the reference solution | oracle, diagnostic only |

Frame gain is `gls` against `main`; learning headroom is `gls-ref` against the better
of `gls` and `gls-rand`. Cost: about 150 lines, some in the solver's move code.

### D. Which configuration for this instance (a free check)

**What the learning controls.** One decision per instance, from its features and the
first seconds of the run: which fixed setting of the search to use. In round 11 the
shorter patience had opposite signs on CVRP (+0.17) and VRPTW (-0.09), and the solver
selection literature finds per-instance choice useful.

**Test D0, no run:** the round 11 batch holds five charged arms on 200 instances and two
seeds. Pick the best arm per instance on one seed, score it on the other, swap, and
compare with the best single arm. Go if the gain is at or under -0.30 pp. My prior is
low: the arms are within 0.1 pp of each other pooled, so I expect a result under the
line. It is listed because it costs nothing and is fully general.

## 5. Comparison and recommendation

| | A reopen | B combine | C charge | D configure |
|---|---|---|---|---|
| Options too many to try out | yes | yes | yes | no (a handful) |
| Evidence in this project | size and locality of the reopened part matter (1.3 pp routing, half the gap in bin packing); which part: untested with an informed choice, null with uninformed ones | none; nearest result is 0.17 worse | none | 0.1 to 0.2 pp by problem |
| Fits the shared-module goal | yes | yes | routing and network design only | yes |
| First test | one batch | free count in A's batch | code and literature check, then one batch | existing logs |
| Lines before a decision | about 150, tracer only | about 80, tracer only | about 150, touches moves | about 30, analysis only |
| My rough chance of a frame gain at or under -0.30 | 15 % | 20 % | 30 % | 10 % |
| My rough chance of learning headroom at or under -0.30 | 35 % at 100 customers, higher at 400 | 15 % | 20 % | n/a |

**Recommendation: A, with B0 and D0 riding along because they are free.** A is the
direction where the option space cannot be tried out, where the reopened part is
already known to matter in size and place, and where the contract carries to every
problem considered including the untouched one. Its test asks the one question no
earlier oracle asked: whether knowing where the solution is wrong helps. If two
reference-informed choices of customers cannot beat a random choice of the same size,
I see no learned choice that would. C comes into play only if A shows no headroom.

The chances above are judgments, not measurements. For A the most likely single outcome
is still no headroom at 100 customers, as on the other sites.

## 6. Not proposed, and why

- **Another picker for moves, leave timing or landings**, or a larger or retrained
  network for them: bounded at 0.12 pp or less (section 1).
- **Faster calls or cheaper jumps**: throughput, bounded near 0.19 pp per doubling.
- **Learned guidance inside HGS.** The literature's most reliable gains come from
  guiding a state-of-the-art solver, but the harness forbids full solver calls inside
  the search, and the method would be tied to routing.
- **A stronger jump or revisit avoidance**: closed in rounds 5 and 9.

## 7. Points for Mahdi beside the choice of direction

1. **Non-learned floors may win.** If `str-m`, `x-rand` or `gls` passes its frame line
   and the oracle adds nothing, the result is a better solver whose gain has no learned
   part. Under the rule to improve the learned modules and not drop them, such an arm is
   a bar and not a change to keep. Whether to keep it anyway would be your call.
2. **Oracle arms read reference routes.** That is allowed for diagnostics only; no
   candidate does it.
3. **The scale check in A changes the playing field.** If headroom appears only at 400
   customers, pursuing it means making claims at larger sizes than the 50 and 100 of
   the main comparison. The budget rule (60 s per 100 customers) covers that, but the
   trained networks do not: they were trained at 100.
4. **Step 0 and all tests need Fir**, so a new login when a direction is chosen.
