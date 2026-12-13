# Bringing job shop scheduling into COAgents: integration and training design

Status: design agreed with Mahdi, 2026-12-13 (decisions in section 9),
revised after an independent review. Companion to [jssp-readiness.md](jssp-readiness.md), which shows that
no JSSP code exists yet. This note follows the three-layer split and the two
invariants of the autoresearch design (`docs/autoresearch/design.md`
section 4, on branch `autoresearch/design`, pending PR, not yet on main).

## 1. Goal and what counts as success

JSSP is the portability check for COAgents. The core is the search-history
graph, the graph layers and history transformer, the node and move heads, and
the main loop. It is meant to work on search trajectories and to carry over to
problems that share nothing with routing. The JSSP port succeeds as an
experiment if:

1. The core code is unchanged apart from reading sizes (feature widths, number
   of moves) and a few loop thresholds from the adapter. Everything
   JSSP-specific sits in a JSSP adapter and a JSSP problem module.
2. With selection heads trained on JSSP data, COAgents beats non-learned
   operator control at equal wall time. The controls are uniform random choice,
   adaptive roulette (the existing `ALNSLocal`), a bandit, and the best single
   move run alone. If it does not, the learned agents add nothing.
3. On Taillard and DMU it is competitive at equal wall time with the learned
   JSSP improvement heuristics (L2S, TBGAT, NeuroLS). Classical tabu search and
   CP-SAT are reported for context, not as a bar to beat (see section 8).

A fourth result, if it holds, is the strongest evidence for the core idea:
**VRP-trained core weights transfer.** The core is started from the released
CVRP checkpoint and only the problem-specific input layers are trained. If
that beats a randomly initialised core trained the same way, the core has
learned something about search trajectories rather than about routes
(section 7, E4).

## 2. Literature that shapes the design

The ten JSSP entries in the paper's bibliography, plus newer work. "Weights"
means trained checkpoints in the public repository, checked on GitHub on
2026-12-13.

| Work | Type | Role here | Code / weights / licence |
|---|---|---|---|
| L2D, Zhang et al., NeurIPS 2020 | Constructive dispatching, GIN on the disjunctive graph, PPO | Secondary jump proposer (section 5) | `zcaicaros/L2D`; weights 6x6 to 30x20; no licence file |
| L2S, Zhang et al., ICLR 2024 (bib keys `JSSP_E2E`, `L2S`) | Improvement: policy picks an N5 swap, GPU message-passing makespan evaluator | Closest published analogue of our move agent; optional frozen move; main learned baseline | `zcaicaros/L2S`; weights for 10x10 and others; no licence file |
| TBGAT, Zhang et al., UAI 2024 | L2S with forward and backward topological-sort attention | Optional frozen encoder; baseline | `zcaicaros/TBGAT`; weights 10x10, 20x10, 20x20; no licence file |
| SLIM (self-labelling), Corsini et al., NeurIPS 2024 | Pointer-network constructive model trained by self-labelling | Primary frozen jump proposer | `AndreaCorsini1/SelfLabelingJobShop`; weights; no licence file |
| NeuroLS, Falkner et al., ECML-PKDD 2022 | RL meta-controller over local search operators and perturbations, on JSSP and CVRP | The nearest competitor in spirit; a required baseline | `jokofa/NeuroLS`, MIT; JSSP checkpoints 15x15, 20x15 |
| Tassel et al., 2021 | RL dispatching environment for JSSP | Related work | not checked |
| Pirnay and Grimm, 2024 | Self-improvement for neural CO, including JSSP | Related work; also an alternative training scheme | not checked |
| ScheduleNet, Park et al., 2021 | Multi-agent constructive scheduling | Background | not checked |
| DANIEL, Wang et al., 2023; FJSP-DRL, Song et al., 2023 | FJSP constructive | Only if we go to FJSP | in the MIT benchmark repository below |
| MIStar, Wang et al., NeurIPS 2025, arXiv 2603.02846 | FJSP improvement heuristic with a memory of past trajectories | The published idea closest to ours (decisions from search history), on FJSP. Must be cited, and compared with if we do FJSP | no public code found |
| `JSSP_PE` (ICMLA 2023) | Positional encodings for graph transformers on JSSP and TSP | Candidate positional part of the per-operation features | not checked |
| Decision Transformer for NLS, 2025; NS4S (LLM neighbourhood search), IJCAI 2025; neural deconstruction search for flexible job scheduling, Machine Learning 2026 | Newer learned search | Positioning. NDS reports new upper bounds on two Taillard instances, so it sets the bar | various |
| GP hyper-heuristics for dispatching rules (Branke, Nguyen, Zhang and others) | Generated rules | Related work on the hyper-heuristic side | — |
| Classical: TSAB and i-TSAB (Nowicki and Smutnicki 1996, 2005); N4 (Dell'Amico and Trubian 1993); N7 tabu search (Zhang et al. 2007, 2008); TS/PR (Peng, Lü, Cheng 2015) | Tabu and path-relinking metaheuristics | The real state of the art on Taillard; at least one is a required baseline | published |
| JSSP benchmark suite, Reijnen et al. 2023 (`benchmark_jssp`) | Environments, instance readers, CP-SAT and GA baselines, L2D, DANIEL, FJSP-DRL | Instance loading and baselines | MIT |
| `job_shop_lib` (Ariño) | Python library: Taillard, DMU, ABZ and other instances, dispatching rules, OR-Tools solver, graph representations | Candidate base for the adapter's instance and solution code | MIT |

On licences: MIT code (`job_shop_lib`, the benchmark suite, NeuroLS) can be
copied in. The four repositories with the trained JSSP models that matter most
(L2D, L2S, TBGAT, SLIM) publish no licence file. Mahdi decided (D3) that this is
not a concern for this open-science project: their weights can be used in all
runs, including published ones, and may be committed. The repository's
lean-repo rule still applies to large files, so large checkpoints are fetched by
a script rather than committed.

The literature also says where JSSP search knowledge lives. Moves are defined
on the critical path (N1, N4, N5, N6, N7), and their strength comes from tabu
search rather than from plain descent. Makespan is a longest path in the
disjunctive graph. Useful per-operation features are the head and tail
(earliest start, and time from the end of the operation to the end of the
schedule) and whether the operation is critical. All of this belongs in the
adapter.

## 3. The interface the core needs

Today the core reads routing data directly. The first build task, before any
JSSP code, is to put an adapter interface in between and make the existing VRP
code its first implementation. Places where routing leaks into the core:

| Leak | Where | Fix |
|---|---|---|
| Size constants | `VRP_MAX_*`, `PARAM_NEDGES_TYPE = 19` in `model/datastructures.py` | read from the adapter |
| Problem-specific global features | `u[1..3]` = routes, customers, capacity over demand (`historyHH.py:36-43`) | move to an adapter-defined block; the core keeps only generic slots |
| Raw cost scale | `u[0]` is the raw cost; `u[5..6]` are raw sums and squared differences. Makespans are about 100 times CVRP costs | normalise the model's input features in the core by one per-instance scale (`cost_scale`, for JSSP the lower bound `max(max job length, max machine load)`), the same for every basin. Raw cost stays in its own field and remains the comparison key for the search (`get_cost`, the best-value checks in `HyperHeuristic.py`), so a normalised feature can never decide which schedule is best. Transfer cannot work without this normalisation |
| Two per-problem move tables | the move head's embedding table, **and** the edge-type embedding `ez` used by the GGCN. The jump is edge type `PARAM_NEDGES_TYPE` | both are sized `n_moves + 1` and both are problem-specific layers |
| Element alignment | the backbone assumes element `i` is the same object across all solutions (customer `i`) | holds for JSSP (operation `i`); state it as part of the contract |
| Solution storage | `t` is a depot-delimited route sequence rebuilt by `get_solution` | adapter `encode` / `decode` |
| Jump interface | `E2ENet` runs on the whole history; the Hellinger rule chooses among per-solution heat-maps before decoding; beam search after iteration 127 | the module receives the history (or the core's per-solution embeddings) and returns candidates. The VRP jump is left as it is behind this interface |
| Initial phase and stopping | `ALNSLocal` warm start; stopping at 0.1 % gap to the best known solution | the warm start becomes a generic adaptive-roulette phase over the adapter's moves. Benchmarks stop on time only, never on the best known solution, so the comparison with L2S stays fair |
| Loop thresholds | stagnation 12, basin size 96, basins 32, tuned for 19 moves | adapter-supplied defaults, tuned per problem in E2 |

Proposed contract:

```
class ProblemAdapter:
    n_moves: int
    element_feature_dim: int        # raw per-element features (v)
    global_feature_dim: int         # problem-specific global features
    loop_defaults: dict             # stagnation, basin size, number of basins

    read_instance(path) -> Instance
    initial_solution(instance, rng) -> Solution
    cost(solution) -> float
    cost_scale(instance) -> float   # used by the core to normalise costs
    apply_move(move_id, solution, rng) -> Solution
        # must return a feasible solution; deterministic given (solution, rng seed)
    element_features(solution), element_positions(solution), global_features(solution)
    distance(a, b) -> float
    encode(solution) -> array ; decode(instance, code) -> Solution

class ProblemModule:                # frozen networks, optional
    propose(instance, history_view, k, rng) -> list[Solution]
    element_embeddings(instance, solution) -> array | None
```

Two semantic rules go in the contract, because the core relies on them:

- **Ties and uphill results.** The core masks children whose cost is at least
  the parent's, and PSG2 drops uphill leaves. Strict descent therefore needs a
  definition of "better" with no ties. For JSSP, "better" is lexicographic:
  makespan first, then a secondary objective that breaks plateaus (number of
  critical operations, or the sum of operation tails). Moves meant to escape,
  such as a tabu walk or a kick, return the best solution they saw, not the
  last one. A kick that comes back worse is recorded and masked as today; that
  is the intended behaviour.
- **Determinism.** The "pair already expanded" mask assumes that applying the
  same move to the same solution gives the same result. Randomised moves take
  a seed derived from the solution's hash and the move id, so the assumption
  holds.

The VRP refactor must keep the VRP trajectory identical (autoresearch class A,
checked by the trajectory-equivalence test). Cost normalisation and the generic
warm start do change the VRP trajectory. They are therefore a separate class B
step, run after the pure refactor and evaluated on VRP like any other change.

## 4. The JSSP adapter

### 4.1 Representation

An instance is `n` jobs on `m` machines, with processing times and a machine
order for each job. A solution is one operation order per machine (an
orientation of the disjunctive graph), stored as an `m x n` integer array.
Makespan is the longest path. One topological pass computes it in O(nm), and
the same pass gives each operation's head and tail.

**Feasibility is guaranteed per move, not assumed.** Swapping adjacent critical
operations (N1, N5) never creates a cycle. Insertion moves (N4, N6, N7) are
feasible only when sufficient conditions on heads and tails hold, and those
conditions are tested for each candidate. Moves that rebuild part of the
schedule (job reinsertion, ruin and recreate) build an active or semi-active
schedule, which is feasible by construction. Machine re-sequencing can create
cycles through other machines unless delayed precedences are taken into
account (Dauzère-Pérès and Lasserre 1993), so it uses them. As a backstop,
every result goes through a cycle check, and a move that fails returns its
input unchanged. A property test runs every move on random instances and
asserts acyclicity and the makespan computation.

### 4.2 Elements and features

There is one element per operation, so `n_elements = n * m`: 100 for 10x10,
400 for 20x20, 2000 for 100x20. Up to 20x20 this is the same order as VRP's N.
At 50x20 and 100x20 the memory limits documented for large-N VRP apply.

Per-element raw features (v):
- solution-independent: processing time, normalised position in the job, job
  and machine identity (fixed random codes, since numbering is arbitrary);
- solution-dependent: head and tail divided by makespan, slack
  (`makespan - head - tail - p`, normalised), critical flag, and whether the
  operation is at the start or end of a critical block.

Positional part: a sinusoidal encoding of the head (start time) plus an
encoding of the rank in the machine sequence. This replaces the cyclic route
encoding. It is the choice the commented-out line in the paper's appendix
pointed at. `JSSP_PE` and TBGAT's topological-sort embeddings are the
alternatives to compare.

Global problem-specific features: `n`, `m`, makespan over the lower bound
`max(max job length, max machine load)`, number of critical blocks, and number
of operations on the critical path.

**Distance** between two solutions: the fraction of same-machine operation
pairs ordered differently. This replaces the edge-adjacency comparison in the
Hellinger jump.

**Initial solution:** the FDD/MWKR dispatching rule, which L2S and TBGAT start
from (their checkpoint names carry `fdd-divide-mwkr`), so the starting points
match.

### 4.3 Low-level moves

On VRP, each of the 19 moves is one operator run to its own local optimum, and
the operators differ in character (intra-route, inter-route, segment, and
route-level moves). On JSSP the critical-path neighbourhoods are nested:
N5 ⊂ N1, N6 ⊂ N7, and critical insertion is roughly N7. Plain descent on them
also stalls quickly on makespan plateaus. A set of 12 near-duplicate descents
would give the move agent nothing to learn. The proposal is instead 9 moves of
clearly different character, built from the well-known JSSP neighbourhoods:

| id | move | character | source |
|---|---|---|---|
| 0 | N7 descent with the lexicographic tie-break | intensify, small steps | Zhang et al. 2007 |
| 1 | N5 tabu walk, short (about 50 iterations), returns the best seen | intensify through plateaus | Nowicki and Smutnicki 1996 (TSAB) |
| 2 | N7 tabu walk, long (about 500 iterations), returns the best seen | deeper intensification, about 10 times the cost of move 1 | Zhang et al. 2008 |
| 3 | N4 descent (moves an operation to the front or back of its block, with Dell'Amico–Trubian conditions) | a different neighbourhood shape | Dell'Amico and Trubian 1993 |
| 4 | Bottleneck machine re-optimisation: solve the one-machine problem with heads, tails and delayed precedences (Carlier's branch and bound, capped) on the most loaded critical machine, then re-optimise the others | large structured change | shifting bottleneck, Adams, Balas and Zawack 1988 (`admas_instance` in the bib) |
| 5 | Job reinsertion: remove all operations of the job with the most critical operations, then reinsert them at their best positions | medium ruin and recreate | — |
| 6 | Time-window ruin and recreate: free all operations that start in a random window of 20 % of the makespan, and rebuild them with FDD/MWKR | medium to large ruin and recreate | — |
| 7 | Machine-block shuffle kick: random feasible swaps on two machines, then N5 descent | diversify | perturbation in iterated local search |
| 8 | Frozen neural move (optional): apply L2S or TBGAT's top-ranked N5 swap repeatedly while it improves | learned intensification | L2S / TBGAT weights |

Moves 0 to 3 need incremental head and tail updates to be fast enough. A
Numba or vectorised NumPy evaluator is part of the adapter work. Move costs
differ by orders of magnitude, so the move labels have to account for time (section 6.3), and
experiments compare at equal wall time.

E2 measures the spread between moves before any training. If one move wins
almost everywhere, the set is revised before training, not after.

## 5. The problem module: the jump, with frozen models

On VRP the jump agent (`E2ENet`) is a trained DACT-based network that outputs
an edge heat-map. It was the slowest part to train. Per invariant 2, the JSSP
version starts with frozen models and no training, and adds training only if
needed. The trained VRP `E2ENet` is not reused: its decoder is a heat-map over
customer edges and has no JSSP meaning.

**Level 0: proposal generator, no training.** As today, the core decides when
to jump and which basins to diversify from. The module returns `k`
candidates. The core keeps the candidate that maximises its diversity
weighting (distance to the best solution of each basin) among those within a
makespan tolerance of the best candidate, falling back to the best candidate if
none qualifies. Proposers:

- *Primary, anchored SLIM.* Keep the schedule of the current best solution up
  to a time `t`, meaning all operations with head < t (a consistent partial
  schedule). Then let SLIM sample completions of the rest. Varying `t` and the
  sampling gives as many candidates as needed. SLIM's samples are much closer
  to optimal than L2D's (L2D greedy is roughly 20 to 30 % above optimal on
  Taillard), so the tolerance filter is rarely empty. This is the JSSP
  counterpart of decoding a heat-map from the best solution, and it stays
  anchored to where the search has been.
- *Secondary, anchored L2D.* Same scheme, used as a cheap source of diversity
  and as a fallback.
- *Unanchored SLIM samples*, for the first jump or when every basin is
  exhausted.

**Level 1: feature extractor (train a projection only).** The frozen TBGAT or
L2S encoder runs on each stored solution's disjunctive graph and returns a
per-operation embedding, which is appended to the raw features through a
linear projection. Solutions never change once stored, so the embeddings are
cached. Only worth doing if the hand-built features leave a gap.

**Level 2: prior plus correction (train a small head).** A light head on the
core's per-solution embedding re-weights SLIM's sampling probabilities during
anchored recreate, steering away from orderings the search has already tried.
This is the closest analogue of the trained heat-map, and is built only if
Level 0 jumps turn out to be the bottleneck.

## 6. Training

### 6.1 What is trained

| Part | Plan | Notes |
|---|---|---|
| Element-feature projection, positional embedding, global-feature projection | trained | problem-specific input layers |
| Move embedding table and edge-type embedding `ez` (9 moves + jump each) | trained | problem-specific |
| GGCN, block transformer, node head, move-scoring head | trained from scratch, or started from the CVRP checkpoint (E4) | the core |
| Jump module | frozen (SLIM, L2D) | no training at Level 0 |

This is the "only the core and small heads train" regime that makes the one
to two hour proxy of autoresearch section 8.2 realistic.

### 6.2 Synthetic instance generator

Taillard's generator: processing times uniform on 1 to 99, and an independent
random permutation of the machines for each job. Implementing Taillard's own
random-number generator (his 1993 paper gives it with the seeds) lets the
generator reproduce the published instances exactly, which is a useful test of
the generator. Training instances use new seeds. Training sizes are 10x10,
15x10, 15x15, 20x10, 20x15 and 20x20, the sizes L2D, L2S and TBGAT train on.
Generated once, stored outside git with a manifest (generator version, seeds,
instance hashes; autoresearch section 8.1). A held-out label set uses
different seeds. DMU-style instances (processing times 1 to 200, and the
"two sets of machines" variants) are generated separately, to test
generalisation rather than for training.

### 6.3 Labels, mirroring the VRP recipe

The VRP selection agents were trained on search graphs grown from perturbed
near-optimal solutions. Each sub-graph has one label set: the solutions on the
shortest path to the basin's local optimum (`g_dst`, `model.py:118-128`), and
the move taken on that path. The JSSP data follows the same recipe, with these
changes:

1. **Start states from three sources**, so training matches what the agent
   sees at run time:
   - reference solutions from OR-Tools CP-SAT, perturbed by random kicks to a
     target gap of 1, 3, 5, 10 or 20 %. CP-SAT is used offline only, to seed
     start states, never inside a COAgents run;
   - FDD/MWKR initial solutions;
   - post-jump solutions from the Level 0 proposer.
2. **Search graphs.** From each start, expand by applying moves from random
   nodes, recording each move's outcome and wall time.
3. **Node label.** As on VRP: on the shortest path to the basin's best
   solution.
4. **Move label.** Multi-hot over the moves that reach the best outcome within
   a tolerance. A one-hot "best move" is ill-defined under ties. How
   "outcome" is measured matters: raw improvement favours the expensive moves
   (2, 4, 8), and improvement per unit of time favours the cheap ones. E3
   compares two labelings: improvement per unit of time, and best result
   reachable within a fixed time budget from that node (repeating cheap moves
   to fill the budget). The labeling that gives better search at equal wall
   time is kept.
5. **Volume.** Moves take milliseconds to a second at 20x20, so a few hundred
   thousand labelled sub-graphs cost CPU-hours on Fir, not days.

This depends on the training pipeline that the autoresearch design lists as a
prerequisite (section 8.1); there is no training script in the repository
today, for VRP either. The generator should be written against the adapter
interface, so the same code later regenerates VRP data.

Losses are the class-rebalanced BCE of the moves model. The proxy budget is
one to two GPU-hours on 15x15 and 20x15, since 10x10 is close to solved by
everything. The full budget is spent only on the configuration that goes into
a paper.

### 6.4 Later alternative: self-improvement on search outcomes

Following SLIM and Pirnay and Grimm: run COAgents with sampled node and move
choices, keep the trajectory that reached the lowest makespan within the
budget, and train the heads to imitate it. The data then comes from the same
distribution the agent meets at test time. Worth trying once the supervised
version works.

## 7. Experiments

**E1. Interface refactor, VRP unchanged.** Adapter interface plus VRP adapter;
trajectory-equivalence test passes. Then cost normalisation and the generic warm
start as a separate class B change, evaluated on VRP.

**E2. JSSP loop without learning.** JSSP adapter, Level 0 jump, and node and
move choice by uniform random, adaptive roulette and a bandit; each move also
run alone as the only operator. Gives the floor, tunes the loop thresholds, and
measures the spread between moves (section 4.3). Property tests for move
feasibility run here.

**E3. Trained selection heads from scratch,** with both move labelings of
section 6.3. Must beat every E2 controller
at equal wall time on held-out instances (success criterion 2). Log how often
the decoder's fallback ladder fires: a model that silently falls back is a
random agent.

**E4. Transfer from VRP.** Same data, same compute, and the same 9-move vocabulary in all
arms. Only the starting point of the core and what is trained differ:

| Arm | Core init | Core trained? |
|---|---|---|
| a | CVRP checkpoint | frozen (GGCN, block transformer, node head and move-scoring head all fixed) |
| b | random | frozen, same parameters fixed as in a |
| c | CVRP checkpoint | fine-tuned |
| d | random | trained (= E3) |
| e | VRPTW checkpoint | fine-tuned |

In the frozen arms a and b only the problem-specific layers train: the
element, positional and global input projections, the move embedding table and
the edge-type embedding `ez`. Arm b is the essential control. Without it, a good result for arm a could just
mean that the input layers and move tables are enough on their own. Learning
curves are reported against compute, with at least two training seeds per
arm, and judged by search performance rather than training loss. The CVRP
checkpoint embodies a week of training and arm d gets a proxy budget, so
arm c is compared with arm d at several budgets, not just one.

**E5. Benchmarks.** Taillard (80 instances, 15x15 to 100x20) as the main set,
then DMU (80), with ABZ and ORB at small sizes. Stopping is on wall time only.

Baselines:
- learned: L2S and TBGAT at their published step counts *and* at equal wall
  time, NeuroLS, SLIM with sampling, L2D greedy;
- classical: an N7 tabu search (Zhang et al. 2008) or TS/PR (Peng et al.
  2015), and CP-SAT at equal wall time.

One COAgents step is a full local-search pass, while one L2S step is a single
swap, so step counts are not comparable. Wall time on the same hardware is the
comparison that counts. Gaps are reported against the best known upper
bounds.

**E6 (if needed).** Level 1 and Level 2 problem modules.

## 8. Risks

- **Large instances.** 100x20 is 2000 elements per solution and 96 solutions
  per basin. The large-N memory work has to land first; until then, results
  cover up to 20x20 and the Taillard sizes that fit.
- **Move speed.** VRP relies on PyVRP's C++ operators. Pure Python
  critical-path moves would make COAgents look slow next to L2S's batched GPU
  evaluator. The evaluator for moves 0 to 3 needs Numba or vectorised NumPy.
- **Little to learn.** If one move dominates everywhere, a learned move agent
  has nothing to choose. E2 checks this before any training cost is spent.
- **Strong classical baselines.** Tabu search with N7 or path relinking is very
  strong on Taillard. Claims should be about learned control of search and
  about transfer, not about beating the best metaheuristics outright.

## 9. Decisions

Mahdi decided all four on 2026-12-13 (recorded in the project's decision log,
outside this repository):

- D1: JSSP first, FJSP later.
- D2: Level 0 (frozen jump) for now. The autoresearch loop should revisit this
  later.
- D3: licences are not a concern. The weights can be used, published with
  and committed.
- D4: the adapter refactor (E1) is built first.

The options as they were put:

- **D1. JSSP or FJSP first.** JSSP has the stronger baselines, public weights
  and well-known bounds, so it is the cleaner portability check. FJSP matters
  more industrially, and MIStar, the closest published idea, works on FJSP but
  has no public code. Proposed: JSSP first, then FJSP as an extension of the
  same adapter (each operation also gets a machine choice).
- **D2. How far into the problem module.** Proposed: Level 0 only, with frozen
  SLIM and L2D and nothing trained, until E3 shows whether the jump or the
  selection is the bottleneck.
- **D3. Unlicensed weights.** Proposed: use L2D, L2S, TBGAT and SLIM weights in
  research runs and never commit or redistribute them. Before publishing
  anything that depends on them, contact the authors or retrain (L2D is cheap
  to retrain).
- **D4. Order relative to the autoresearch loop.** Proposed: build the adapter
  refactor (E1) first, since the autoresearch portability check needs it too.
  The JSSP adapter (E2) then serves both.

## Review log

An independent review of the first draft (2026-12-13) judged it "sound with
fixes". Its main points are folded into this version:
- the nested and plateau-prone move set was replaced by moves of distinct
  character, with tie and uphill rules;
- the feasibility claim was corrected;
- the core leaks were listed (cost scale, `ez`, `u` slots, jump interface,
  stopping rule);
- E4 gained a frozen random-core control;
- labels became multi-hot and time-normalised;
- SLIM became the primary proposer;
- classical tabu baselines were added.

## References

Adams, Balas, Zawack 1988 (shifting bottleneck). Balas, Vazacopoulos 1998
(N6). Carlier 1982 (one-machine problem). Corsini et al., Self-labeling the job
shop scheduling problem, NeurIPS 2024, arXiv 2401.11849. Dauzère-Pérès,
Lasserre 1993 (delayed precedences in shifting bottleneck). Dell'Amico,
Trubian 1993 (N4). Falkner et al., Learning to control local search for
combinatorial optimization, ECML-PKDD 2022 (NeuroLS). van Laarhoven, Aarts,
Lenstra 1992 (N1). Nowicki, Smutnicki 1996 (TSAB, N5) and 2005 (i-TSAB). Peng,
Lü, Cheng 2015 (TS/PR). Pirnay, Grimm 2024 (self-improvement for neural CO).
Reijnen et al. 2023 (JSSP benchmark suite). Taillard 1993 (benchmarks). Tassel
et al. 2021 (RL environment for JSSP). Wang et al., NeurIPS 2025, arXiv
2603.02846 (MIStar). Wang et al., IEEE TNNLS 2023 (DANIEL). Zhang et al.,
NeurIPS 2020 (L2D). Zhang et al., ICLR 2024, arXiv 2211.10936 (L2S). Zhang et
al., UAI 2024, arXiv 2402.17606 (TBGAT). Zhang, Li, Guan, Rao 2007 (N7) and
Zhang et al. 2008 (tabu search with N7).
