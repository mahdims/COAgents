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

| Pick | Best free bound | Where |
|---|---|---|
| Move inside a basin | -0.045 against never calling the network, interval includes 0 | routing, round 10 |
| Leave timing (late descent refunded) | -0.119 | routing, card 0021 |
| Jump for free | -0.113 | routing, card 0021 |
| Best of 4 landings with hindsight | -0.066 | routing, card 0021 |
| Every step-level oracle | tie with uniform random | job shop |
| Move side; landing oracle | fails G2; +0.065 | bin packing, confirmation |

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

Against that, the two largest effects measured in this project both come from **what
gets reopened**, with no learning involved:

- routing: rebuilding three routes of the incumbent against a full heat-map jump,
  1.34 pp (round 5, `nobeam`);
- bin packing: a local kick (the weakest bin plus one or two others) against a random
  20 % kick roughly halved the gap at 20 s (2.17 to 1.08 bins, G0 tuning).

So a learned decision can pay only where three things hold together: the options are
too many or too costly to try out, they differ a lot in outcome, and the information
that separates them is in the search trajectory. Move, leave and landing picks fail the
first condition at 100 customers.

**Size of the prize.** The no-network floor was 1.49 % from the 60 s HGS references at
the full budget on the 600-instance set (plan section 11.1, 2026-12-15). Merges since
then put `main` level with that floor plus the cheaper beam, which suggests a gap of
about 1.1 to 1.2 %. That is an estimate. The measured figure sits in the round 11 run
files on Fir and has not been read out; step 0 does that.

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
- **If the oracle of direction A fails on routing**, at 100 customers and at the larger
  size in its test, I would read that as evidence against the shared-module goal as a
  performance claim. What would remain is a portability claim: one loop and one adapter
  contract across problems, which the code already has.

## 3. Step 0, shared by all directions (no new idea, one small run)

1. **Read out the prize.** The absolute gap of `main` and of the no-network arm to the
   60 s HGS references on gdev2, by stratum, from the round 11 run files (30 s at 50
   customers, 60 s at 100). No run is needed. ALNS at the same budget is the one arm
   missing for the full comparison.
2. **Locate the gap.** Save the final routes of `main` (runs keep costs only today) and
   compare them with the reference routes: the share of edges that differ, and whether
   the difference sits in two or three routes or is spread over the solution. A
   concentrated difference favours direction A; a spread one favours B or C.

## 4. Directions

Each test gives two numbers, kept apart on purpose:

- **frame gain**: the non-learned version against `main`;
- **learning headroom**: an oracle against a control of the same size and price.

Bin packing and job shop failed on the second number. Lines are set before the run. Go
needs a point estimate at or under -0.30 pp, an interval that excludes 0, and the same
sign on CVRP and VRPTW. Kill is anything above -0.15 pp. A frame gain under 0.5 pp that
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
choose 10 of 100 customers. This is the one decision in the loop that cannot be tried
out. NDS, the learned method closest to HGS on routing in the review, learns exactly
this decision.

**Against it.** Random ruin of three routes ties the learned beam (round 5), and the
heat-map carries no detectable information as decoded today. Both are about choosing
routes or decoding edges, not about choosing customers; a reference-informed choice has
never been tried.

**Shared contract.** Elements are whatever the adapter can remove and reinsert:
customers, operations, items, arcs or commodities. The shared module scores elements
from the trajectory (how often an element's neighbours changed across basin minima, how
the stored minima disagree, the learned heat-map where one exists). Repair is the
adapter's, or a frozen public model's. The bin packing kick already has this form.

**Test A1** (one batch, 9 arms, about 3,600 runs, one Fir node for about an hour):

| Arm | Reopened set (m = 10 customers; second size m = 20 for the last three) | Role |
|---|---|---|
| `main`, `never` | as shipped | anchors |
| `rr3` | 3 random routes, no network | existing jump-side bar |
| `rand-m` | m customers uniformly at random, greedy reinsertion, descent | control |
| `str-m` | m customers in spatially adjacent strings (as in SISRs), same repair | non-learned floor |
| `agree-m` | the m customers whose neighbours vary most across stored basin minima | trajectory rule, no network |
| `heat-m` | the m customers with the largest heat-map disagreement (code exists in `problems/vrp/distoryHH.py`, never called) | learned signal, no training |
| `ref-m` | m customers drawn from those whose neighbours differ from the reference solution | oracle, diagnostic only |

- **Frame gain:** the better of `str-m` and `rand-m` against `main`.
- **Learning headroom:** `ref-m` against the better of `str-m` and `rand-m`, same m.
- **Kill:** `ref-m` is within 0.15 pp of that control at both sizes. Then no choice of
  what to reopen is worth learning at 100 customers, and the family closes.
- **Report:** how much of the oracle's margin `agree-m` and `heat-m` recover. If the
  heat-map recovers a good share, the learned jump gains a use without training.
- **Scale check, only if the headroom is between the lines or passes:** `rand-m`,
  `str-m` and `ref-m` on 50 generated instances with 400 customers (no network is
  needed for these arms; references at 240 s). The criterion in section 1 predicts that
  headroom grows with size. If it does, the claim moves to larger instances.

Caveat: several near-optimal solutions exist, so `ref-m` is an informed chooser and not
a strict upper bound. It reads reference routes, which no candidate may do.

Cost: about 120 lines for the removal rules and greedy reinsertion in the tracer; no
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
the solution. Guided local search does this with a fixed rule, and a penalty-based
local search (KGLS) is reported competitive with the best CVRP heuristics using moves
like ours (from memory of the paper, not rechecked for this note).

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
| Largest effect seen so far in this project | 1.3 pp routing, half the gap in bin packing (rules, no learning) | none; nearest result +0.17 | none here; literature only | 0.1 to 0.2 pp by problem |
| Fits the shared-module goal | yes | yes | routing and network design only | yes |
| First test | one batch | free count in A's batch | code reading, then one batch | existing logs |
| Lines before a decision | about 120, tracer only | about 80, tracer only | about 150, touches moves | about 30, analysis only |
| My rough chance of a frame gain at or under -0.30 | 40 % | 20 % | 30 % | 10 % |
| My rough chance of learning headroom on top | 30 % at 100 customers, higher at 400 | 15 % | 20 % | n/a |

**Recommendation: A, with B0 and D0 riding along because they are free.** A is the only
direction where this project has already measured large effects, where the option
space cannot be tried out, and where the contract carries to every problem considered
including the untouched one. Its test is decisive in both directions: if a
reference-informed choice of customers cannot beat a random choice of the same size, the
question of what to reopen is closed at this size. C comes into play only if A's frame
arms fail.

The chances above are judgments, not measurements. The most likely single outcome is
still that a simple non-learned rule takes most of the gain, as on the other sites.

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
3. **Step 0 and all tests need Fir**, so a new login when a direction is chosen.
