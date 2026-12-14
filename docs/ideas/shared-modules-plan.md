# Shared search modules, thin per-problem parts: a plan to get there

Status: proposal (2026-12-14). Nothing here is implemented. Section 9 lists the
decisions that are open.

## 1. The target

COAgents should end up as:

- **shared modules** that learn how to search: the node and move selection policy and
  the jump policy. They read the search trajectory, are pretrained once at high cost,
  and are frozen when a new problem is added;
- **per-problem parts that are small and cheap to train**: an adapter that turns the
  problem's solutions and moves into what the shared modules read, and a connector to
  a frozen, publicly available end-to-end (E2E) model that generates the jump
  candidates;
- adding a problem therefore means writing the adapter code (moves, cost, features),
  picking a public E2E model, and a short fine-tune of the adapter and the connector.

Whether this is reachable is not known. This plan is built so that the answer comes
early and cheaply, from two measurements:

1. on routing, the shared move network must beat a search that does not use it
   (section 3 says why it does not today, section 4 how to change that);
2. on job shop, frozen shared modules plus a trained adapter must come close to
   training everything on job shop from scratch (the transfer cost, section 7).

## 2. Where the code is today

| Part | Today | Distance from the target |
|---|---|---|
| Search loop, history graph | Problem-independent behind `problems/base.py`; runs on CVRP, VRPTW and job shop (PR 33) | None for the loop |
| Move network trunk (3 gated graph layers, 3 block transformers, selection head) | Same architecture for every problem, but one checkpoint per problem (`model/cvrp`, `model/vrptw`). No weights are shared, even between CVRP and VRPTW | Architecture is shared, weights are not |
| Move network input layers | Per-element feature embedding and the two move tables (edge type and head) have problem-specific sizes: 6 + 64 element features and 19 moves on routing, 8 + 16 and 8 moves on job shop | These are the natural adapter, but they are not separated from the trunk |
| What the trunk carries | A vector per element per stored solution (K solutions x N elements x 96) through every layer | Makes each call expensive and ties the trunk to element-level detail |
| Jump on routing | `E2ENet`: the same trunk plus DACT layers, trained from scratch for each problem, slowest part to train | Not a frozen public model; no connector |
| Jump on job shop | Placeholder kick; SLIM and L2D proposers planned, frozen (decision of 2026-12-13) | Matches the target once built |
| Training | `training/core` is problem-agnostic, `training/vrp` generates routing data; 90-minute proxy defined in `docs/autoresearch/design.md` section 8 | No multi-problem training, no adapter-only training mode |

So "shared" currently means shared code. The first structural step is to make the
weights shareable at all (section 5).

## 3. Why the move network does not pay for itself

### 3.1 The evidence

All numbers are from `docs/autoresearch/agent-log.md`, idea card 0001 and
`docs/training/pipeline-design.md` section 8. The search numbers are from 24 development
instances on a loaded Mac, so they rank causes; they do not size effects.

| # | Observation | Source |
|---|---|---|
| E1 | `descend3-nonet` (three first-improvement sweeps over the 19 moves at each jump landing, then jump again, no move network) is 0.62 pp better than the solver at T2, interval [-1.04, -0.25]. `descend1` (one sweep, then the network) is -0.16 [-0.50, +0.17] | card 0001, T2 |
| E2 | One network call costs about 44 ms; one sweep of all 19 moves costs about 65 ms (medians over strata, active basin of about 9 solutions). The 19 operators together are 1 to 7 % of loop CPU, the move network 56 to 71 % | agent log, round 2 |
| E3 | A fresh network pick does not beat a random untried move on the lowest-cost live solution: -0.9 points in new-basin-minimum rate, interval [-2.8, +0.8] | card 0004 gate |
| E4 | 47 to 61 % of the moves the network picks return a solution of equal cost (the operator was already at its local optimum); 44 % of all moves are made after the basin's last improvement | agent log, round 2 |
| E5 | On rebuilt cost labels the released move model has move top-1 accuracy 0.27; always answering with the most frequent label gives 0.42. A 60-minute fine-tune reaches 0.29 | pipeline design, section 8 |
| E6 | Jumps land 24 to 58 % above the incumbent. The network needs about 12 moves to reach what one sweep reaches | card 0001, revision 2 |
| E7 | In `simple_normalized_aggregation` the pooling index is `arange(K).repeat(l)` while rows are ordered solution by solution, so the attention key of "solution k" is an average of rows taken from all solutions. In both released jump checkpoints the attention matrices Q and K are about 5e-40 | `model/layerMaskedBlockTransformer.py:14`; inference-speed notes |
| E8 | Training sub-graphs have about 5 solutions and start 0.1 to 10 % above a reference solution | pipeline design, section 3 |

### 3.2 Causes, in the order the evidence supports them

**C1. The bar is not yet a fair one.** No arm ran three sweeps *with* the network, so
E1 mixes "network or not" with "one sweep or three". The 0.47 pp between
`descend3-nonet` and `descend1` is a difference of two differences with no interval.
Before anything is concluded about what the network is worth, `descend3` with the
network has to run in the same batch as `descend3-nonet` (card M0 below). The rest of
this section holds whatever M0 shows, because E2 to E5 do not depend on it.

**C2. The decision costs as much as trying everything (E2).** One call is priced like
two thirds of a full sweep. On routing an operator pass is so cheap that no choice
among operators can earn back a 44 ms decision; the best possible pick saves at most
the other 18 operator calls, which cost less than the call. Two things follow.

- The network must become much cheaper per decision, or decide much less often.
- This is a property of routing with these operators, not of the idea. On job shop
  the cost ratio is reversed: the long tabu move takes 74 % of CPU in the baselines
  and moves differ by two orders of magnitude in cost
  (`docs/ideas/jssp-e2-baselines.md`). There a good choice saves real time. So the
  price of a move has to be an input of the shared module, not a routing constant.

**C3. The network is trained to answer the question a sweep answers exactly (E3, E5).**
The label is the single best next move by cost. A sweep computes that by brute force.
Where the network could add something a sweep cannot is in decisions whose
consequences are several moves away: which stored solution to continue from, whether
the basin is worth more moves, where to land after a jump. None of these is in the
training target today. The stagnation rule (12 moves) and the choice of jump landing
are fixed rules.

**C4. The picks are often wasted (E4).** Half the chosen moves are no-ops. Whether an
operator is at its local optimum on a given solution is mostly knowable from the
history (it was the last operator applied to an ancestor and nothing changed since
that it touches), but the input has no feature that says so and the label never
punishes a no-op differently from a worse move.

**C5. Training and use do not match (E6, E8).** The network was trained on small
sub-graphs next to a reference solution. It is used on basins that start far above the
incumbent, grow to tens of solutions, and (since PR 29) arrive without the older
basins. The descent part of a basin is exactly where it is weakest and where a sweep is
strongest.

**C6. The trajectory attention may carry little signal (E7).** With the pooling index
as it is, every solution's attention key is close to the same average, so attention
across solutions is close to uniform. In the jump checkpoints training drove those
parameters to zero. For the move checkpoints this is a hypothesis: it has not been
measured how much the output depends on the history at all. If the network mostly
reads the cost of each solution, it is an expensive way to pick the cheapest node.
Fixing the index without retraining gave 3.48 % against 3.76 % on 16 instances, which
is not resolvable; the fix needs retraining to be judged.

**C7. Features.** Costs enter raw (`u[0]`, `u[5]`, `u[6]`), so scale differs by
problem and instance. There is no gap to the incumbent or to the basin's best, no
count of moves since the last improvement, and nothing about the moves themselves
beyond an id: not their price, not how often they changed anything in this run.

**C8. Training budget and the released recipe (E5).** The released labels are not
fully recovered, and warm-started fine-tunes barely move. Further effort to match the
released checkpoint is unlikely to pay: the changes below alter inputs and targets, so
they need training from scratch under the proxy anyway.

**C9. Greedy decoding.** The pick is the argmax of node score times move score, with
no exploration; 86 % of re-used picks go back to the parent that just failed.

### 3.3 What decides between these causes: three checks with no training

| Check | What it does | What it settles |
|---|---|---|
| M0, fair bar | Arm `descend3` with the network beside `descend3-nonet`, `descend1` and base, with a direct arm-against-arm interval, at T2 and on the 600-instance Fir tier | Whether the network adds anything after three sweeps. The winner of `descend3` and `descend3-nonet` is the bar for everything in section 4 |
| M1, input ablation | Replay recorded decisions with parts of the input removed: search-graph edges, the history features `u[4..15]`, the per-element block, everything except cost. Report how often the argmax changes and the new-basin-minimum rate of each variant | C6 and C7: what the network actually uses. Also whether the per-element block can be replaced by one vector per solution (section 5) |
| M2, cost split | Time one call by part: element-row MLPs, graph layers, attention, head, Python overhead; for active basins of 5, 10, 20, 40 | C2: how low the price can go, and by which change |

They need no training and no new harness feature except the arm-against-arm
comparison that card 0001 already asked for.

## 4. Making the move network pay: changes for autoresearch to test

The bar for every card is the better of `descend3-nonet` and `descend3` from M0, at
matched CPU, on both routing problems, with the memory change declared. Classes follow
`docs/autoresearch/design.md`: B changes inference only, C needs training under the
90-minute proxy. Line counts are estimates of net added code.

| Card | Change | Class, layer | Attacks | Prediction | Refuted if | Memory | Lines |
|---|---|---|---|---|---|---|---|
| M3 | **Decide once per stage, not once per move.** Sweeps do the descent. The network is called when a sweep stalls and returns the next few (solution, move) pairs to try, taken in score order without a new call | B, core | C2 | Network calls per basin fall from about 20 to 2 to 4; gap at least equal to the bar | Worse than the bar by more than 0.15 pp at T2 | About the bar's | 40 |
| M4 | **One vector per solution in the trunk.** The adapter encodes a solution's elements once into a fixed-width vector, cached because stored solutions never change; the trunk runs on K vectors, not K x N rows (section 5) | C, core and adapter | C2, and makes weights shareable | Call cost falls to the fixed overhead measured in M2 (expected under 5 ms); label metrics within noise of the per-element trunk trained under the same proxy | Search gap worse than the per-element proxy baseline beyond the margin | Lower: no K x N x width activations | 150 |
| M5 | **Pooling index fixed, trained from scratch.** `repeat_interleave`, both places | C, core | C6 | History ablation (M1) changes the output more than before; label top-1 above the move-prior baseline | No gain in label metrics or search over the unfixed proxy baseline | Same | 2 |
| M6 | **Targets a sweep cannot compute.** Three heads on the trunk, trained on rollout labels (below): (a) value: best cost reachable from a solution after a fixed descent, relative to the incumbent; (b) leave: probability that the basin yields a new incumbent within the next stage, which replaces the fixed stagnation count; (c) effect: probability that a move changes the solution, and its expected gain per unit of its price | C, core | C3, C4 | Share of no-op moves falls from about 50 % to under 25 %; moves after a basin's last improvement fall from 44 % to under 25 %; gap better than the bar by at least 0.3 pp | Gap not better than the bar at T2 | Same | 120 |
| M7 | **Generic trajectory features.** Costs divided by the adapter's `cost_scale`; gap to incumbent and to basin best; depth; moves since last improvement. Per move, as a descriptor next to its id embedding: measured price, share of calls that changed the solution, mean gain, all from the current run | C, core | C7, and transfer: a new problem's moves are described by how they behave, not only by an untrained id | With M6, label metrics improve over M6 alone; the trunk keeps working when move ids are permuted (section 6) | No gain over M6 alone | Same | 60 |
| M8 | **Train on the states the solver visits.** Start states from the solver's own runs (jump landings, sweep end points, warm starts), labelled by rollouts, refreshed once or twice within the proxy budget | C, training | C5 | Larger gain on the search than on the held-out label set of the old distribution | No search gain over the same model trained on the reference-perturbation corpus | None | 80 (training code) |
| M9 | **Sampled decoding.** Top-k or temperature on the pick, never the pair that just failed | B, core | C9 | Small; fewer immediate repeats | No gain | None | 10 |

**Rollout labels (for M6 and M8).** Sweeps make exact multi-step labels cheap: the cost
after three sweeps from any solution takes about 150 ms on routing. For each recorded
state the generator stores, per candidate (solution, move): whether the move changed
the solution, the cost after the move, and the cost after the move followed by a fixed
descent. It uses only `adapter.apply_move` and the search key, so the same generator
labels job shop. This replaces "which single move is best" by "which choice leads
lowest after cheap descent", which is the question the solver actually faces once
sweeps exist.

**Order.** M0 to M2 first (days, no training). Then M3, which needs no training and
may already close the gap on price. Then M4 with M5 as the new proxy baseline, since
every later card is trained on that trunk. Then M6 with M7, then M8. M9 any time.

**If no card beats the bar.** Then on routing with cheap operators the move decision is
not worth learning at these budgets, and the evidence for the shared module has to
come from problems where moves are expensive (job shop) and from the decisions sweeps
cannot make (M6 heads, jump policy). That would narrow the claim; it would not end the
direction.

## 5. Target architecture and interfaces

```
                 per problem, small, trained at adaptation        shared, pretrained, frozen at adaptation
  solution  ->  [ element encoder ] -> one vector per solution ->+
  moves     ->  [ move table: id embedding + behaviour stats ] ->|   [ trunk: graph layers over the
  costs     ->  [ normaliser: cost_scale ] --------------------->+     search graph, attention within
                                                                        a basin ]
                                                                           |
                 +---------------------------------------------------------+------------------+
                 |                               |                         |                  |
           node and move scores          value / leave / effect      jump request       context vector
           (selection policy)            (stage decisions)           (when, from which  (for the connector)
                                                                      solution, how far)
                                                                           |
  per problem:  [ frozen public E2E model ] <- [ connector, small, trained ] <--+
                         |
                 k candidate solutions -> encoded like any solution -> trunk's value head picks one
```

### 5.1 Shared trunk

- Input: one vector per stored solution, generic features per solution (normalised
  cost, gaps, depth, counts, random-walk encodings), the search-graph edges with a
  move vector on each, block sizes.
- Output: node scores, move scores, the M6 heads, and for the jump policy a request
  (which stored solution to start from, how far to move away from it) plus a context
  vector.
- It never sees elements, sizes or ids of a problem. Its parameter count does not
  depend on the problem, so one checkpoint can serve all problems.
- Cost per call depends on K only. Each new solution is encoded once.

### 5.2 Adapter (network part)

Added to the existing `ProblemAdapter` (code) as a small trainable module:

```
class AdapterNet(th.nn.Module):
    token_dim : int                       # fixed by the trunk
    def encode(self, sample) -> Tensor    # [solutions, token_dim], from the adapter's element features
    def move_vectors(self, stats) -> Tensor   # [n_moves + 1, ez_dim]: id embedding + projection of behaviour stats
```

- `encode` is either a small set encoder over the adapter's hand-built element
  features, or a linear projection of a frozen public encoder's embeddings (level 1 of
  the job shop design, section 5).
- New on `ProblemAdapter`: `move_price(move_id)` as a prior before the run has
  measured prices, and `cost_scale()` in use (it exists but is not used yet).
- Size rule: the adapter and the connector together stay under 10 % of the trunk's
  parameters. Adaptation trains only these, under the standard proxy budget.

### 5.3 Jump: shared policy, frozen generator, connector

The jump is split by what is problem-independent:

| Decision | Who | Trained |
|---|---|---|
| When to leave the basin | Trunk (leave head, M6) | Pretraining |
| From which stored solution, and how far from it | Trunk (jump request) | Pretraining |
| Producing k feasible candidates near that request | Frozen public E2E model behind `ProblemModule` | Never |
| Which candidate to continue from | Trunk (value head on the encoded candidates, plus distance to visited basins) | Pretraining |
| Steering the generator away from what the search already tried | Connector: a small head mapping the context vector to a bias on the generator's decision scores | Adaptation, optional |

```
class ProblemModule:
    def propose(self, history_view, anchor_code, strength, k, rng, bias=None) -> list[solution]
```

- `strength` is a number in [0, 1]: the share of the anchor solution that is rebuilt.
  For a constructive model this is how much of the solution is kept before the model
  completes it (anchored SLIM on job shop; partial reconstruction of routes on
  routing).
- With `bias=None` the module is level 0 (nothing trained). The connector is level 2.
- Routing keeps the released `E2ENet` as its frozen generator at first, behind this
  interface, so the shared jump policy can be developed without waiting for a public
  routing model. Replacing it by a public multi-task model (MVMoE or RouteFinder
  family) is then a test of the "frozen public model" claim on the home problem.
- Because sweeps make descent cheap, candidates can be scored after one sweep each.
  That gives the value head an easy job at first and a clear baseline to beat: pick
  the candidate with the lowest cost after one sweep.

## 6. Pretraining mix

**The tension.** Pretraining on routing alone risks a trunk that has learnt routing
habits. Putting job shop into the mix removes the only problem on which transfer can
be measured. Proposed resolution: leave one problem out, in rounds.

| Round | Pretraining mix | Held out, used for the transfer cost |
|---|---|---|
| 1 | CVRP and VRPTW, N = 50 and 100, one shared checkpoint | Job shop |
| 2 | Round 1 plus job shop | The next problem (flexible job shop is the planned one; a problem that is neither routing nor scheduling would be a stronger test) |
| 3 | All so far | The next |

Round 1 also gives a near-transfer number for free: pretrain on CVRP only, adapt to
VRPTW.

**Diversity without a second problem family (round 1).** To keep the trunk from keying
on routing specifics while job shop is held out:

- move ids are permuted per training sample and a random subset of the moves is
  dropped, so the trunk has to read the move descriptors (M7) and cannot memorise
  "move 18 is SwapStar";
- sizes, cost scales and time budgets are varied; costs reach the trunk only
  normalised;
- start states come from several sources (M8), so basin shapes vary.

**Mechanics.**

- Each problem contributes the same share of gradient steps, with its loss normalised
  per problem, so the problem with the most data does not dominate.
- Labels are rollout labels from the shared generator in `training/core`; data
  generation per problem needs only the adapter.
- The per-problem adapters train jointly with the trunk during pretraining. At
  adaptation the trunk is frozen and a fresh adapter trains.
- Budgets follow the existing rungs: 90-minute proxy for decisions inside the loop,
  12 to 24 hours to confirm, a full run at milestones.

## 7. Transfer cost: the metric autoresearch tracks

**Setting.** Target problem P (first: job shop on Taillard-style generated instances,
Taillard benchmark for reporting). All arms get the same adaptation data, the same
adaptation budget (the 90-minute proxy, two training seeds), the same search budget on
one CPU core and the same instances and seeds. The decision is on search gap, never on
label accuracy.

| Arm | Trunk | Trained on P | Role |
|---|---|---|---|
| `frozen` | Pretrained without P, frozen | Adapter and connector | The claim |
| `scratch` | Random, trained | Everything, proxy budget | What the same effort buys without pretraining |
| `scratch-long` | Random, trained | Everything, 12 to 24 hours | Ceiling |
| `random-frozen` | Random, frozen | Adapter and connector | Control: is it the pretraining, or would any fixed trunk do |
| `full-ft` | Pretrained, trained | Everything, proxy budget | Does unfreezing help |
| `floor` | None | Nothing | Best non-learned controller: uniform random move choice (2.21 % on Taillard today) and sweeps with the same jump |

**Reported numbers.**

- **Transfer cost** = gap(`frozen`) - gap(`scratch-long`), in pp with a paired interval.
  Zero or negative means freezing costs nothing.
- **Recovered share** = (gap(`floor`) - gap(`frozen`)) / (gap(`floor`) - gap(`scratch-long`)).
  If `scratch-long` does not beat `floor`, there is no learnable headroom on P at this
  budget and the share is reported as undefined; that is a finding about P, not about
  transfer.
- **Pretraining value** = gap(`random-frozen`) - gap(`frozen`).
- **Adaptation effort**: trainable parameters, GPU-hours, and the gap of `frozen` at a
  quarter and half of the adaptation data.

**Reading it.** The direction holds if the recovered share is at least 0.7 and the
pretraining value is positive with an interval excluding zero. If the pretraining
value is about zero, the trunk's weights carry nothing across problems; what transfers
is then the architecture and the training recipe, and "adapt by fine-tuning a few
parts" would have to become "retrain a small trunk quickly". If `full-ft` is far ahead
of `frozen`, the adapter is too small or the trunk too specific.

**In the loop.** The transfer run is a standing scorecard, not a per-idea test: it
costs about 15 GPU-hours of training plus search evaluation, so it runs when a class C
change to the core is kept on routing and at milestones. A core change that improves
routing but worsens the transfer cost beyond the margin is flagged for a decision
(this is the portability check of `docs/autoresearch/design.md` section 7.7 with a
number attached).

**What has to exist first.** The job shop move set (PR 36) and a real jump generator
(SLIM or L2D proposer); the rollout-label generator written against the adapter; a job
shop training corpus; and the one-vector-per-solution trunk (M4), without which there
is no checkpoint that two problems can share. Until then the metric cannot be
computed.

## 8. Stages

| Stage | Work | Exit test | Rough effort |
|---|---|---|---|
| S0 | M0 fair bar, M1 input ablation, M2 cost split | The bar is fixed; it is known what the network reads and where its time goes | Days, no training |
| S1 | Routing only: M3, then M4 + M5 as the new trained baseline, then M6 + M7, M8 | The solver with the move network beats the bar on both routing problems at the validation tier, memory declared | 1 to 2 weeks of proxy runs |
| S2 | One trunk checkpoint for CVRP and VRPTW with separate adapters; near-transfer number (pretrain CVRP, adapt VRPTW) | Shared checkpoint within the margin of per-problem ones | Days after S1 |
| S3 | Transfer cost on job shop, round 1 of section 6 | The numbers of section 7, with their reading | 1 week once the job shop prerequisites exist |
| S4 | Shared jump policy and connector; routing generator behind `propose`; then a public routing model in its place | Shared jump policy not worse than the fixed rules on routing; job shop jump uses the same policy | 2 weeks |
| S5 | Job shop joins the mix; next held-out problem | Transfer cost on the new problem | Open |

S1 comes before S3 on purpose. If the move network cannot pay on its home problem,
pretraining it harder and measuring its transfer would measure the transfer of
something that does not help. The job shop prerequisites (moves, generator, jump
proposer) are built in parallel by the job shop work, so S3 is not delayed by S1.

Stopping points: after S0 if `descend3` with the network already beats the no-network
arm (then S1 starts from a better place); after S1 as described at the end of section
4; after S3 according to the reading in section 7.

## 9. Open decisions

1. **Hold job shop out of pretraining until the first transfer measurement?**
   Recommended: yes (round 1 of section 6). It is the only clean far-transfer test
   available, and it is used up the moment job shop enters the mix.
2. **Change the trunk to one vector per solution (M4)?** Recommended: yes. It is what
   makes weights shareable and the call cheap. It breaks compatibility with the
   released checkpoints; they stay runnable through the existing flags.
3. **Stop trying to recover the released training recipe and train from scratch on
   rollout labels?** Recommended: yes. The released recipe is not recovered, and M4 to
   M7 change inputs and targets anyway. The released checkpoints remain the published
   reference.
4. **Routing jump generator.** Recommended: keep the released `E2ENet` frozen behind
   the new interface for S1 to S3, and test a public multi-task routing model in S4.

## 10. Risks

- **A solution summarised in one vector may lose what the move choice needs.** M1
  measures this before M4 is built: if removing the per-element block does not change
  the decisions, nothing is lost.
- **Rollout labels inherit the sweep's bias.** A value defined by "after three sweeps"
  favours states that descend well greedily. M8's on-policy refresh and the leave head
  limit this; the search comparison decides.
- **Routing to scheduling may not transfer.** That is what section 7 measures, with a
  control that separates "pretraining helps" from "any trunk works".
- **The 24-instance development numbers behind section 3 are noisy.** M0 on the
  600-instance tier is the first action for that reason.
- **Complexity.** M4 and the jump split add interfaces. Each replaces something (the
  per-element trunk, the per-problem jump network), and the cards state their line
  counts under the simplicity rule.
