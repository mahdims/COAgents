# Bringing job shop scheduling into COAgents: integration and training design

Status: draft for Mahdi's review, 2026-12-13. Companion to
[jssp-readiness.md](jssp-readiness.md), which shows that no JSSP code exists yet.
This note follows the three-layer split and the two invariants of the
autoresearch design (`docs/autoresearch/design.md` section 4, branch
`autoresearch/design`).

## 1. Goal and what counts as success

JSSP is the portability check for COAgents: the core (search-history graph,
graph layers and history transformer, node and move heads, main loop) is meant
to work on search trajectories and to carry over to problems that share nothing
with routing. The JSSP port succeeds as an experiment if:

1. The core code is unchanged apart from reading sizes (feature width, number
   of moves) from the adapter. Everything JSSP-specific sits in a JSSP adapter
   and a JSSP problem module.
2. A COAgents run on JSSP, with selection heads trained only on JSSP proxy
   data, beats the same loop with random node and move choice at equal
   budget. Without this, the learned agents add nothing.
3. It is competitive with learned JSSP improvement heuristics (L2S, TBGAT) at
   matched step and time budgets on Taillard and DMU.

A fourth result, if it holds, is the strongest evidence for the core idea:
**VRP-trained core weights transfer.** The GGCN, the block transformer and the
node head are started from the released CVRP checkpoint, and only the input
projections and move embeddings are trained on JSSP. If that matches training
from scratch for much less compute, the core has learned something about
search trajectories rather than about routes.

## 2. Literature that shapes the design

The ten JSSP entries in the paper's bibliography, plus newer work. "Weights"
means trained checkpoints in the public repository, checked on GitHub on
2026-12-13.

| Work | Type | What it is to us | Code / weights / licence |
|---|---|---|---|
| L2D, Zhang et al., NeurIPS 2020 | Constructive dispatching, GIN on the disjunctive graph, PPO | Frozen jump proposer (section 5) | `zcaicaros/L2D`; weights 6x6 to 30x20; no licence file |
| L2S, Zhang et al., ICLR 2024 (bib keys `JSSP_E2E`, `L2S`) | Improvement: policy picks an N5 swap, GPU message-passing makespan evaluator | Closest published analogue to our move agent; frozen encoder and frozen "neural move"; main baseline | `zcaicaros/L2S`; weights for 10x10 etc.; no licence file |
| TBGAT, Zhang et al., UAI 2024 | L2S with forward and backward topological-sort attention | Better frozen encoder for per-operation features; baseline | `zcaicaros/TBGAT`; weights 10x10, 20x10, 20x20; no licence file |
| SLIM (self-labelling), Corsini et al., NeurIPS 2024 | Pointer-network constructive model trained by self-labelling | Frozen sampler of diverse jump candidates; also its training trick (section 6.4) | `AndreaCorsini1/SelfLabelingJobShop`; weights; no licence file |
| NeuroLS, Falkner et al., 2022 | RL meta-controller over local search operators and perturbations, JSSP and CVRP | Nearest competitor in spirit (operator plus perturbation control); a must-run baseline | `jokofa/NeuroLS`, MIT; JSSP checkpoints 15x15, 20x15 |
| ScheduleNet, Park et al., 2021 | Multi-agent constructive scheduling | Background; not needed | weights not checked |
| DANIEL, Wang et al., 2023; FJSP-DRL, Song et al., 2023 | FJSP constructive | Only if we go to FJSP | in the MIT benchmark repo below |
| MIStar, Wang et al., NeurIPS 2025 | FJSP improvement with a memory of past trajectories, heterogeneous GNN | The most similar idea to ours published so far (decisions from search history), on FJSP. Must be cited and compared if we do FJSP | no public code found |
| JSSP positional encoding (`JSSP_PE`, ICMLA 2023) | Positional encodings for graph transformers on JSSP and TSP | Input to the positional part of the per-operation features | not checked |
| Decision Transformer for NLS, 2025; NS4S (LLM neighbourhood search), IJCAI 2025; neural deconstruction search for FJSP, 2026 | Newer learned local search | Related-work positioning; NDS reports new upper bounds, so it sets the bar | various |
| JSSP benchmark suite, Reijnen et al. 2023 (`benchmark_jssp`) | Environments, instance readers, CP-SAT and GA baselines, L2D/DANIEL/FJSP-DRL | Instance loading and baselines | MIT |
| `job_shop_lib` (Ariño) | Python library: instances (Taillard, DMU, ABZ, ...), dispatching, OR-Tools solver, graph representations | Candidate base for the adapter's instance and solution code | MIT |

Two things follow from the licence column. MIT code (`job_shop_lib`, the
benchmark suite, NeuroLS) can be copied in. The four repositories with
trained JSSP models that matter most (L2D, L2S, TBGAT, SLIM) publish no
licence. Their weights can be downloaded for research runs, but they should not
be committed to this repository or released with it, and anything we publish
should either ask the authors or retrain. This is decision D3.

The literature also tells us what the JSSP-specific search knowledge is:
moves are defined on the critical path (N1 swaps, N5 block-end swaps, N6, N7
insertions), makespan is a longest path in the disjunctive graph, and good
features are the head and tail of each operation (earliest start, time to the
end) and whether it is critical. That knowledge belongs in the adapter.

## 3. The interface the core needs

Today the core reads routing data directly (`VRP_MAX_*` constants,
`embed_sample` reading depots and time windows, `PARAM_NEDGES_TYPE = 19`). The
first build task, before any JSSP code, is to put an adapter interface in
between and make the existing VRP code its first implementation. This is a
class A change in autoresearch terms: the VRP trajectory must stay identical,
checked by the trajectory-equivalence test.

```
class ProblemAdapter:
    # sizes the core reads instead of constants
    n_moves: int                 # 19 for VRP
    element_feature_dim: int     # raw per-element features (v), 6 for VRP
    global_feature_dim: int      # raw problem-specific global features

    read_instance(path) -> Instance
    initial_solution(instance, seed) -> Solution          # savings for VRP
    cost(solution) -> float
    apply_move(move_id, solution, rng) -> Solution        # one move = one local search with one operator, as today
    element_features(solution) -> array[n_elements, element_feature_dim]
    element_positions(solution) -> array[n_elements, pos_dim]   # positional part of v
    global_features(solution) -> array[global_feature_dim]
    distance(a, b) -> float                                # for jump diversity
    encode(solution) / decode(code)                        # what history stores (t today)

class ProblemModule:                                       # frozen network, optional
    propose(instance, anchor_solutions, k, rng) -> list[Solution]          # jump candidates
    element_embeddings(instance, solution) -> array[n_elements, d] | None  # optional extra v features
```

What stays in the core: the generic global features (cost, gap to parent,
children statistics, random-walk positional features on the search graph), the
search graph and basins, both networks' backbone and heads, the masks, the
stagnation rule and the choice of when and from which basin to jump. The core
treats a solution as a cost, a block of per-element features and a parent, a
move id and an outcome, which is exactly the contract in the autoresearch
design.

One change inside the core is needed for transfer: the per-move embedding table
in the move head has `n_moves` rows, so it is per problem. The head itself
(scoring a solution embedding against a move embedding) stays shared. Section 7
uses this to test transfer.

## 4. The JSSP adapter

**Representation.** An instance is `n` jobs by `m` machines with processing
times and machine orders. A solution is one operation order per machine (an
orientation of the disjunctive graph), stored as an `m x n` integer array.
Makespan is the longest path, computed in O(nm) by a topological pass; the
same pass gives each operation's head (earliest start) and tail. A semi-active
schedule is always feasible if the orientation is acyclic, and every move below
keeps it acyclic by construction (the N5 and N7 results), so feasibility is not
an issue the core has to see.

**Elements.** One element per operation, so `n_elements = n * m` (100 for
10x10, 400 for 20x20, 2000 for 100x20). This is the same order as VRP's N,
except for DMU and Taillard 50x20 and 100x20, which hit the memory problems
already documented for large N (see the memory-reduction note).

**Moves.** The VRP move set has 19 operators, each run to its own local
optimum. The JSSP set should have the same character: each id is one
neighbourhood, applied by local search until no improvement, on a copy.
Proposed set of 12:

| id | move | note |
|---|---|---|
| 0 | N1: swap adjacent critical operations on a machine | van Laarhoven et al. 1992 |
| 1 | N5: swap first two or last two operations of a critical block | Nowicki and Smutnicki 1996 |
| 2 | N6: move an operation to the start or end of its critical block | Balas and Vazacopoulos 1998 |
| 3 | N7: N6 plus moves into the block interior | Zhang et al. 2007 |
| 4 | Critical-path insertion to another position on the same machine | |
| 5 | Job reinsertion: remove all operations of one job and reinsert greedily | small ruin and recreate |
| 6 | Machine reoptimisation: re-sequence one bottleneck machine (one-machine problem with heads and tails, Schrage) | shifting-bottleneck step, Adams et al. 1988 (`admas_instance` in the bib) |
| 7 | Time-window ruin and recreate with a dispatching rule (MWKR) | |
| 8 | Same with SPT | |
| 9 | Tabu walk on N5 for k steps (short TSAB-style walk, accepts uphill) | gives the agent an escape move |
| 10 | Random N5 kick (perturbation) | |
| 11 | Frozen neural move: apply L2S or TBGAT's top-ranked N5 swap repeatedly while it improves | a frozen model as a low-level heuristic; optional |

Moves 0 to 4 are first-improvement local searches on the critical path, which
is cheap with incremental head and tail updates. Move 11 is how a frozen
improvement model can be used without letting it make the core's decisions:
the core decides when to call it, from which solution.

**Element features (v, raw).** Processing time; machine index and job index
(as learned embeddings or random fixed codes, sizes vary by instance);
position of the operation in its job (normalised); head and tail normalised by
makespan; slack (`makespan - head - tail - p`); critical flag; whether the
operation is first or last in a critical block. The first four do not depend on
the solution; the rest do.

**Positions.** For VRP the positional part is a cyclic encoding of the position
in the route sequence. For JSSP the natural analogue is a sinusoidal encoding of
the operation's start time (head) plus one of its rank in its machine
sequence. This is the line that was commented out in the paper's appendix
("different approaches are used for VRP and JSSP"), and `JSSP_PE` and TBGAT's
topological-sort embeddings are the two literature choices to compare.

**Global features.** Problem-specific: `n`, `m`, the lower bound
`max(max job length, max machine load)`, makespan over that bound, number of
critical blocks, critical-path length in operations.

**Distance.** Fraction of disjunctive pairs (same machine) ordered differently
in the two solutions. This replaces the edge-adjacency comparison in the
Hellinger jump; it is cheap and well defined.

**Initial solution.** MWKR dispatching, which is what L2S and TBGAT start from,
so step counts are comparable.

## 5. The problem module: the jump, with frozen models

The VRP jump agent (`E2ENet`) is a trained DACT-based network that outputs an
edge heat-map, decoded greedily or by beam search. It was the slowest part to
train. Per invariant 2, the JSSP version starts with frozen models and nothing
trained, and adds training only if needed. Three levels, matching the three
uses in the autoresearch design:

**Level 0, proposal generator (no training).** The core decides that it is time
to jump and which basins to diversify from, as today. The module returns `k`
candidate solutions; the core keeps the one that maximises its existing
diversity weighting (distance to the best solution of each basin) among the
candidates whose makespan is within a tolerance of the best. Two frozen
sources:

- *Anchored ruin and recreate with L2D.* Keep the schedule of the current best
  solution up to a time `t` (all operations with head < t, so the partial
  schedule is consistent), and let L2D dispatch the rest. Varying `t` and
  sampling from L2D's policy instead of taking its argmax gives as many
  candidates as needed. This is the JSSP counterpart of decoding a heat-map from
  the best solution: it is anchored to where the search has been, unlike
  constructing from scratch.
- *Unanchored samples from SLIM.* SLIM is trained to make good solutions by
  sampling; its samples are diverse and often within a few percent of optimal
  on small instances. Useful for the first jump or when every basin is
  exhausted.

**Level 1, feature extractor (train a projection only).** The frozen L2S or
TBGAT encoder runs on each stored solution's disjunctive graph and gives a
per-operation embedding; a linear projection appends it to the raw element
features. This is optional and is only worth it if the hand-built features in
section 4 leave a gap. It costs one forward pass per new solution, which can be
cached because solutions in the history never change.

**Level 2, prior plus correction (train a small head).** A light head on top of
the core's per-solution embedding re-weights L2D's dispatching probabilities
during anchored recreate, so that the jump avoids orderings the search has
already tried. This is the closest JSSP analogue to the trained heat-map and is
only built if Level 0 jumps prove to be the bottleneck.

The trained VRP `E2ENet` is not reused for JSSP at all: its decoder is an edge
heat-map over customers and has no JSSP meaning.

## 6. Training

### 6.1 What is trained

| Part | Level 0 plan | Notes |
|---|---|---|
| Element-feature projection and positional embedding | trained | problem-specific input layer |
| Move embedding table (12 rows) | trained | problem-specific |
| GGCN, block transformer, node head, move scoring head | trained, from scratch **or** from the CVRP checkpoint (section 7) | core |
| Jump module | frozen (L2D, SLIM) | no training |

This is the "only the core and small heads train" regime that makes the one to
two hour proxy realistic.

### 6.2 Data, mirroring the VRP recipe

The VRP selection agents were trained from near-optimal solutions (HGS),
perturbed to controlled gaps, with random improving moves building search
graphs, and sub-graphs labelled with the node on the shortest path to the
local optimum and the best next move. The JSSP version is the same recipe with
the adapter swapped in:

1. **Instances.** Taillard-style random instances (processing times uniform
   1 to 99, random machine orders), sizes 10x10, 15x10, 15x15, 20x10, 20x15,
   20x20, the sizes L2D, L2S and TBGAT train on. Seeds recorded, generated
   once, stored outside git with a manifest (autoresearch section 8.1).
2. **Reference solutions.** OR-Tools CP-SAT with a time limit (optimal for
   10x10 in seconds; near-optimal for 20x20 in minutes). This plays HGS's role.
   CP-SAT is used offline to make labels only, never inside a COAgents run,
   which keeps the "no full calls to a classical solver" rule.
3. **Search graphs.** From each reference solution, perturb with random N5
   kicks to a target gap (1, 3, 5, 10, 20 %), then expand a search graph by
   applying the 12 moves from random nodes. For every node, run each move once
   to know its outcome; the label "best next move" is the move that reaches the
   lowest makespan, and "on the path" is computed from distances to the basin's
   local optimum exactly as in `model.py:118-128`.
4. **Volume.** Each move is milliseconds at 20x20, so a few hundred thousand
   labelled sub-graphs is CPU-hours, not days. Fir CPU allocation is enough.

This depends on the training pipeline the autoresearch design lists as a
prerequisite (section 8.1): there is no training script in the repository
today, for VRP either. The JSSP data generator should be written against the
adapter interface so that the same code later regenerates VRP data.

### 6.3 Losses and budget

Same class-rebalanced BCE losses as the moves model. Proxy budget: one to two
GPU-hours on 10x10 and 15x15, matching autoresearch section 8.2; full budget
afterwards only for the configuration that goes into a paper.

### 6.4 An alternative to labels: self-labelling on search outcomes

If CP-SAT labels for large sizes are too slow, use SLIM's idea on our own
loop: run COAgents with sampling instead of argmax for node and move, keep the
trajectory that reached the lowest makespan within the budget, and train the
heads to imitate its choices. No reference solver needed, and it trains on the
same distribution the agent sees at test time. Worth trying after the
supervised version works, not before.

## 7. Experiments

**E1. Interface refactor, VRP unchanged.** Adapter interface plus VRP adapter;
trajectory-equivalence test passes on the autoresearch validation tier.

**E2. JSSP loop with random agents.** JSSP adapter, Level 0 jump, uniform
random node and move choice. Checks the plumbing and gives the floor. Compare
with each single move run as a plain local search, and with a short tabu
search, at the same time budget.

**E3. Trained selection heads.** Train from scratch on the proxy data. Must
beat E2 at equal budget (success criterion 2).

**E4. Transfer.** Same as E3 but start the core from the released CVRP
checkpoint, in three variants: core frozen (train only input projections and
move embeddings), core fine-tuned, from scratch. Report quality against
training compute. This is the experiment that tests invariant 1 most directly.

**E5. Benchmarks.** Taillard (80 instances, 15x15 to 100x20), DMU (80), ABZ
and ORB for small sizes. Baselines: L2S and TBGAT at 500, 1000, 2000 and 5000
steps (their reported settings), NeuroLS, SLIM with sampling, L2D greedy,
CP-SAT with a time limit, a tabu search. Report gap to the best known upper
bound and wall time on the same hardware, as in autoresearch section 7.

**E6 (if needed). Level 1 and Level 2 problem modules.**

## 8. Risks

- **Large instances.** 100x20 is 2000 elements per solution; with 96 solutions
  per basin the memory issues already documented for large-N VRP appear. Start
  at up to 20x20 and let the memory work land first.
- **Python move speed.** VRP leans on PyVRP's C++ operators. JSSP moves on the
  critical path need incremental head and tail updates to be fast; a pure
  Python version may make COAgents look slow against L2S's GPU evaluator.
  Numba or a vectorised NumPy evaluator is likely needed for moves 0 to 4.
- **The heads learn only "which neighbourhood is good here".** On JSSP, N5 or N7
  may dominate everywhere, and then a learned move agent has little to learn.
  E2 will show the spread between moves; if one move always wins, add moves
  with different character (6, 7, 9) rather than more critical-path variants.
- **Licences of the frozen models** (section 2, decision D3).
- **Baseline fairness.** L2S and TBGAT report results by step counts on a GPU
  with batched evaluation; compare at equal wall time too.

## 9. Decisions for Mahdi

- **D1. JSSP or FJSP first.** JSSP has the stronger baselines, public weights
  and well-known bounds, so it is the cleaner portability check. FJSP is more
  relevant industrially and MIStar is the most similar published idea, but it
  has no public code. Proposed: JSSP first, FJSP later as an extension of the
  same adapter (one more decision per operation: the machine).
- **D2. How far into the problem module.** Proposed: Level 0 only (frozen L2D
  and SLIM, nothing trained) until E3 shows whether the jump or the selection
  is the bottleneck.
- **D3. Unlicensed weights.** Proposed: use L2D, L2S, TBGAT and SLIM weights in
  research runs, never commit or redistribute them, and contact the authors (or
  retrain L2D, which is cheap) before publishing anything that depends on them.
- **D4. Order relative to the autoresearch loop.** Proposed: the adapter
  refactor (E1) is shared with the autoresearch portability check, so build it
  first; the JSSP adapter (E2) then serves both.

## References

Adams, Balas, Zawack 1988 (shifting bottleneck). Balas, Vazacopoulos 1998 (N6).
Corsini et al., Self-labeling the job shop scheduling problem, NeurIPS 2024,
arXiv 2401.11849. Falkner et al., Learning to control local search for
combinatorial optimization, ECML-PKDD 2022 (NeuroLS). van Laarhoven, Aarts,
Lenstra 1992 (N1). Nowicki, Smutnicki 1996 (N5, TSAB). Reijnen et al., Job shop
scheduling benchmark: environments and instances for learning and non-learning
methods, 2023. Taillard 1993 (benchmarks). Wang et al., Learning
memory-enhanced improvement heuristics for flexible job shop scheduling,
NeurIPS 2025, arXiv 2603.02846 (MIStar). Wang et al., Flexible job shop
scheduling via dual attention network-based RL, IEEE TNNLS 2023 (DANIEL).
Zhang et al., Learning to dispatch for job shop scheduling via deep RL, NeurIPS
2020 (L2D). Zhang et al., Deep RL guided improvement heuristic for job shop
scheduling, ICLR 2024, arXiv 2211.10936 (L2S). Zhang et al., Learning
topological representations with bidirectional graph attention network for
solving JSSP, UAI 2024, arXiv 2402.17606 (TBGAT). Zhang, Li, Guan, Rao 2007
(N7).
