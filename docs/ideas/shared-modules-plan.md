# Shared search modules, thin per-problem parts: a plan to get there

Status: proposal (2026-12-14), revised after an independent review (log at the end).
Section 9 records the decisions taken. **Section 11 (2026-12-16) revises sections 6 to 8
after the headroom checks: job shop is no longer the transfer test for the move
network, and a new problem is admitted only through a no-training gate.**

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

Whether this is reachable is not known. The plan is built so that the answer comes
early and cheaply, from three measurements, in this order:

1. **headroom**: once cheap sweeps do the descent, is there anything left for a learned
   choice to win, even a perfect one? (section 3.3, no training);
2. **home problem**: on routing, the solver with the shared move network must beat the
   search that does not use it (section 4);
3. **transfer cost**: on job shop, frozen shared modules plus a trained adapter must
   come close to training everything on job shop from scratch (section 7).

## 2. Where the code is today

| Part | Today | Distance from the target |
|---|---|---|
| Search loop, history graph | Problem-independent behind `problems/base.py`; runs on CVRP, VRPTW and job shop (PR 33) | None for the loop |
| Move network trunk (3 gated graph layers, 3 block transformers, selection head) | Parameter shapes depend only on the internal widths (`model/model.py:86-98`), so the weights can already be loaded for any problem. In practice there is one checkpoint per problem and none is shared, even between CVRP and VRPTW | Shareable in code, never shared or tested shared |
| Move network input layers | Per-element feature embedding and the two move tables are sized by the problem: 6 + 64 element features and 19 moves on routing, 8 + 16 and 8 moves on job shop | These are the adapter. They are not a separate module yet |
| What the trunk carries | A vector per element per stored solution (K x N x 96) through every layer | Makes each call expensive |
| Jump on routing | `E2ENet`: the same trunk plus DACT layers, trained from scratch per problem, the slowest part to train | Not a frozen public model; no connector |
| Jump on job shop | Placeholder kick; SLIM and L2D proposers planned, frozen (decision of 2026-12-13) | Matches the target once built |
| Training | `training/core` is problem-agnostic, `training/vrp` generates routing data; 90-minute proxy defined in `docs/autoresearch/design.md` section 8 | No multi-problem training, no adapter-only mode |

The job shop design already plans the first transfer arm, a frozen CVRP trunk with only
the input layers trained (`jssp-integration-design.md`, section 7). This plan builds on
that and adds what is missing: a trunk worth transferring, the controls, and a number.

## 3. Why the move network does not pay for itself

### 3.1 The evidence

Sources: `docs/autoresearch/agent-log.md` and idea card 0001 (research branch),
`docs/training/pipeline-design.md` section 8. The search numbers are from 24 development
instances on a loaded Mac. They rank causes; they do not size effects.

| # | Observation | Source |
|---|---|---|
| E1 | `descend3-nonet` (three first-improvement sweeps over the 19 moves at each jump landing, then jump again, no move network) is 0.62 pp better than the solver at T2, interval [-1.04, -0.25]. `descend1` (one sweep, then the network) is -0.16 [-0.50, +0.17] | card 0001, T2 |
| E2 | At 5,090 points where a move had just failed, a fresh network pick did not beat a random untried move on the lowest-cost live solution: -0.9 points in new-basin-minimum rate, interval [-2.8, +0.8] | card 0004 gate |
| E3 | The released model gives probability 0 to every solution that already has a child, which is what cost labels teach | pipeline design, section 3 |
| E4 | Jumps land 24 to 58 % above the incumbent. The network needs about 12 moves to reach what one sweep reaches; three sweeps reach +0.8 % in about 150 ms, the network's whole basin +1.4 % in about 1 s | card 0001, revision 2 |
| E5 | Prices: a network forward pass is 14 to 17 ms at N = 50 and 24 to 29 ms at N = 100 (active basin of about 9, loaded machine; 3 to 18 ms of it is a fixed term). A whole network move is 21 to 47 ms. A sweep of all 19 moves is 21 to 83 ms and accepts a median of 8 steps | agent log, round 2; card 0001 |
| E6 | 29 to 61 % of chosen moves, by stratum, return an equal-cost solution. These are not repeats of the parent's move (4.3 % of moves are) | agent log, round 2 |
| E7 | 44 % of moves come after the basin's last improvement. Much of this is the fixed rule (12 moves in basins of 22 to 28). Replaying shorter limits changed new bests per CPU-second by x0.90 to x1.10 | agent log, round 2 |
| E8 | On rebuilt cost labels (VRPTW-100) the released model has move top-1 0.27 against 0.42 for the most frequent label, and 0.29 after a 60-minute fine-tune. The pipeline document says the original label recipe is not recovered, so this shows a label mismatch at least as much as a weak model | pipeline design, section 8 |
| E9 | In `simple_normalized_aggregation` the pooling index is `arange(K).repeat(l)` while rows are ordered solution by solution, so each solution's attention key averages rows from all solutions. Restricting the input to the active basin moves node scores by up to 1.0, so the artefact has a real effect on the move model. In both released jump checkpoints the attention matrices are about 6e-40 | `model/layerMaskedBlockTransformer.py:15`; `docs/results/inference-speed.md` |
| E10 | Training sub-graphs have about 5 solutions and start 0.1 to 10 % above a reference solution | pipeline design, section 3 |

**Caveat on E1.** The bar is not yet fair in two ways. No arm ran three sweeps *with*
the network, so "network or not" is mixed with "one sweep or three". And the
no-network arms jump far more often per CPU-second, so jump rate is mixed in too. The
0.47 pp between `descend3-nonet` and `descend1` is a difference of two differences with
no interval. The 600-instance run of the four existing arms (Fir job
10610078) was still pending when this was written; it lacks the two arms that M0 adds.
The causes below rest on E2 to E10, not on E1.

### 3.2 Causes, in the order the evidence supports them

**C1. The decisions it makes are worth about nothing where measured (E2, E3).** The
node choice has collapsed to "the lowest-cost leaf", and the move choice at failure
points is no better than a random untried move. If a decision carries no value, making
it cheaper does not help. This ranks first.

**C2. It is trained to answer the question a sweep answers exactly (E3, E4, E8).** The
label is the single best next move by cost. A sweep finds an improving move by trying
them all, for about the price of one to three network moves. The descent part of a
basin, where the network spends most of its moves, is where brute force is strongest.

**C3. The decisions where learning could matter are fixed rules.** Which stored
solution to continue from when the best leaf is exhausted, whether a basin deserves
more effort, where to land after a jump and which of several landings to keep: none is
in the training target. E7 warns that at least one of them (when to leave) showed
little headroom in a static replay, so each needs a headroom check before a head is
trained for it (section 3.3).

**C4. Training and use do not match (E4, E10).** The network was trained on small
sub-graphs next to a reference solution and is used on basins that start far above the
incumbent and grow to tens of solutions.

**C5. Price (E5).** A forward pass costs about as much as a sweep at N = 50 and about a
third of one at N = 100. The larger cost is not one call but the 12 or more network
moves per basin, about 0.5 to 1 s, against 150 ms for three sweeps. On job shop the
long tabu move takes most of the CPU of a uniform controller, so move prices differ a
lot there; but controllers that maximise gain per second lost to uniform choice
(`jssp-e2-baselines.md`), so price is something the module should see, not something
to optimise greedily.

**C6. The trajectory attention is corrupted by the pooling index (E9).** For the move
checkpoints the effect is real but its direction is unknown: the weights were trained
with it. The fix can only be judged after retraining.

**C7. Features.** Costs enter raw, so scale differs by problem and instance. There is
no gap to the incumbent or to the basin's best, no count of moves since the last
improvement, and nothing about a move beyond its id.

**C8. Why moves are no-ops is not understood (E6).** A third to a half of picks change
nothing, and the simple explanation (repeating the parent's move) was refuted. Before
a head is trained to predict it, the cause should be found by tracing.

**C9. The released recipe.** It is not recovered and warm-started fine-tunes barely
move. The changes below alter inputs and targets, so they train from scratch under the
proxy anyway.

### 3.3 Stage 0: four checks with no training

| Check | What it does | What it settles |
|---|---|---|
| H0, **oracle headroom** | On the bar solver, at each decision site, replay with a free oracle against the fixed rule: (a) after a sweep stalls, the best (solution, move) by one-sweep lookahead against a random untried move on the best solution; (b) leave the basin with hindsight against the fixed count; (c) of k jump candidates, the best after descent against the first | An upper bound for the heads of section 4 as defined (one-sweep lookahead, hindsight leave, best of k), not for every possible policy. A site where this oracle does not beat the rule, with an interval, at the 600-instance tier, gets no card of that kind; a longer-horizon oracle is tried before the site is given up. **This is the earliest test of the routing half of the plan** |
| M0, fair bar | Arms in one batch: `descend3` with the network, `descend3-nonet`, `descend3` with a random untried move on the best solution, base. Jump rate reported per arm, and one pair matched on it. Direct arm-against-arm intervals, 600-instance tier | What the released network adds after three sweeps. The best non-learned arm is the bar for section 4 |
| M1, input ablation | Replay recorded decisions with parts of the input removed (graph edges, history features, the per-element block, everything except cost) and report how often the argmax changes | What the released checkpoint reads. It is a diagnosis of that checkpoint only and does not license any redesign |
| M2, cost split | Time one call by part (element-row MLPs, graph layers, attention, head, fixed overhead) for active basins of 5 to 40, and trace why moves return equal cost | C5 and C8 |

## 4. Making the move network pay: changes for autoresearch to test

Rules for every card: the bar is the best non-learned arm of M0 at matched CPU on both
routing problems; refutation is stated as an interval at the 600-instance tier, never
as a point threshold on 24 instances; each learned decision has a fixed-rule or
random-pick control arm; the memory change is declared; a card is opened only for a
site where H0 found headroom. Classes follow `docs/autoresearch/design.md` (B inference
only, C trained under the 90-minute proxy). Line counts are estimates of net added
code; gains under 0.5 pp that add more than 30 lines are held for a human decision
under the research rules.

| Card | Change | Class, layer | Attacks | Prediction | Refuted if | Lines |
|---|---|---|---|---|---|---|
| M3 | **Sweeps descend, the network decides only at stalls.** After a sweep stalls, the deterministic moves are no-ops on its end point, so what is left is the choice of solution to branch from and the randomised moves. The network ranks those. This is the successor of card 0004, whose gate failed for the released weights; it is worth running only with a retrained network (M5, M6) or if H0(a) shows headroom | B, core | C2, C5 | Network calls per basin fall from about 20 to 2 to 4; better than the random-pick control | Interval against the random-pick control includes zero | 40 |
| M4 | **One vector per solution in the trunk.** A cost change: the adapter pools a solution's elements once and the trunk runs on K vectors. It gives up element-aligned mixing between solutions (graph messages and attention values are added element by element today), and the cached vector must not depend on the history features, which change as the graph grows | C, core and adapter | C5 | Forward pass falls to the fixed term (3 to 18 ms today, to be reduced in M2); search not worse than the per-element trunk **trained on the same labels and budget** | Worse than that per-element baseline beyond the margin | 150 |
| M5 | **Pooling index fixed, trained from scratch** on the labels of M6 | C, core | C6 | Better label metrics and search than the unfixed trunk under the same proxy | No gain over the unfixed proxy baseline | 2 |
| M6a | **Branch value.** Head that scores (solution, move) by the cost reached after the move and one sweep, relative to the incumbent. Used at stalls (M3). Control: random untried move on the best solution | C, core | C1, C2 | Recovers at least half of the H0(a) oracle's margin | Interval against the control includes zero | 50 |
| M6b | **Leave.** Head that predicts whether the basin yields a new incumbent in its next stage; replaces the fixed count. Control: the fixed count, and the best fixed count from a sweep of values | C, core | C3 | Only opened if H0(b) shows headroom; E7 suggests it may not | Interval against the best fixed count includes zero | 30 |
| M6c | **Candidate choice at jumps.** Head that ranks k jump candidates before any descent. Control: descend each by one sweep and keep the lowest (exact but costs k sweeps), and first candidate | C, core | C3 | Matches the descend-all control at lower CPU | Not better than first candidate | 40 |
| M7 | **Generic trajectory features.** Costs divided by the adapter's `cost_scale`; gap to incumbent and to basin best; depth; moves since last improvement. Per move, next to its id embedding: its price and how often it changed the solution in this run. The id embedding stays, because run statistics start cold and cannot express that a move suits a state | C, core | C7 | Label and search gain over the same heads without the features | No gain | 60 |
| M8 | **Train on the states the solver visits** (jump landings, sweep end points, warm starts), labelled by rollouts. The proxy requires a fixed corpus, so the on-policy corpus is generated once from the bar solver, recorded in the manifest, and its generation time is reported; refreshing it inside a run would be a change of the proxy recipe and is not proposed | C, training | C4 | Larger search gain than the same model on the reference-perturbation corpus | No search gain over that corpus | 80 |
| M9 | **Sampled decoding** (top-k or temperature) | B, core | minor | Small | No gain | 10 |

**Rollout labels (M6, M8).** For a recorded state the generator stores, per candidate
(solution, move), whether the move changed the solution, the cost after it, and the
cost after it plus a descent. "Descent" is an adapter-level notion: by default one
first-improvement sweep over the adapter's moves in a fixed order, which exists for any
problem; a problem may declare a subset of cheap moves for it (on job shop the long
tabu would be excluded). Cost: about 19 candidate moves times one sweep per expanded
solution, measured later at about 2.9 s per solution on routing (the first estimate here was 0.5 to
1.5 s) and tens of seconds for a full
basin. The corpus is therefore sampled (a few solutions per basin), and randomised
moves are labelled with a fixed seed derived from the solution, as the job shop design
already requires. The generator uses only the adapter, so it serves every problem.

**Order.** H0, M0, M2 first. Then M5 with M6a as the new trained baseline, tested
through M3. M7 and M8 on top. M4 once the heads are shown to carry value, since it
only changes price. M6b and M6c only where H0 found headroom.

**If nothing clears the bar.** H0 gives the first signal. If neither the one-sweep
oracle nor a longer-horizon one has headroom over sweeps on routing, then with these
cheap operators the move choice has little to win there. The move network is not
dropped: it stays in the method, and the evidence for the shared module has to come from
problems with expensive, non-redundant moves (job shop, where a uniform mix of moves
beats the best single move) and from the jump-side decisions. That narrows the claim;
it does not end the direction, but it would have to be said plainly in any paper.

## 5. Target architecture and interfaces

```
   per problem, small, trained at adaptation            shared, pretrained, frozen at adaptation
   elements -> [ input layers / element encoder ] ---->+
   moves    -> [ move table: id embedding + stats ] -->|  [ trunk: graph layers over the search
   costs    -> [ normaliser: cost_scale ] ------------>+    graph, attention within a basin ]
                                                                |
                 +-------------------------+--------------------+-----------------+
                 |                         |                    |                 |
          node and move scores      branch value / leave   jump request     candidate ranking
                                                            (when, from
                                                             which solution)
                                                                |
   per problem:  [ frozen public E2E model ] <-- request, optional connector
                         |
                  k candidate solutions --> embedded like any solution --> ranked by the trunk
```

### 5.1 Shared trunk

- Reads solutions through fixed-width inputs, generic features per solution, the
  search-graph edges with a move vector on each, and block sizes. Its parameters do
  not depend on the problem, so one checkpoint serves all problems.
- Outputs node and move scores, the M6 heads, and the jump decisions that are
  problem-independent: when to leave and from which stored solution.
- Whether it carries per-element vectors or one vector per solution is card M4, a
  price question. Sharing does not depend on it.

### 5.2 Adapter (network part)

A small trainable module next to the existing `ProblemAdapter` code:

```
class AdapterNet(th.nn.Module):
    def embed_elements(self, sample) -> Tensor    # raw element features and their positional block -> the trunk's element width
    def embed_globals(self, sample) -> Tensor     # the problem's own global features -> their slots of the trunk's global width
    def move_vectors(self, stats) -> Tensor       # [n_moves + 1, ez_dim]: id embedding + projection of run statistics
```

- Today the positional block enters the trunk raw, 64 wide on routing and 16 on job
  shop, and the global embedding mixes generic and problem-specific slots. Both go
  behind the adapter so that the trunk's input widths are the same for every problem.
  These are the layers the job shop design trains in its frozen arms (its section 7,
  experiment E4): element, positional and global input projections and the two move
  tables. The `frozen` arm of section 7 freezes everything else.

- `embed_elements` is the present input layers, or a linear projection of a frozen
  public encoder's embeddings (level 1 of the job shop design).
- Hand-built features must not contain lookahead (results of moves not yet applied).
  The transfer runs audit the adapter's features for this, because a rich adapter
  could carry the result on its own.
- New on `ProblemAdapter`: `move_price(move_id)` as a prior, `descent_moves()` for the
  rollout generator, and `cost_scale()` in use.
- Size rule: adapter and connector together stay under 10 % of the trunk's parameters.
  Adaptation trains only these, under the standard proxy budget.
- During pretraining the adapters are re-initialised from time to time, so the trunk's
  input space stays one that a fresh adapter can learn to feed.

### 5.3 Jump: shared decisions, frozen generator, optional connector

| Decision | Who | Trained |
|---|---|---|
| When to leave the basin | Trunk (M6b), or the fixed rule if H0 finds no headroom | Pretraining |
| From which stored solution | Trunk | Pretraining |
| Producing k feasible candidates from that solution | Frozen public E2E model behind `ProblemModule` | Never |
| Which candidate to continue from | Trunk (M6c) | Pretraining |
| Steering the generator away from what was tried | Connector, optional | Adaptation |

```
class ProblemModule:
    def propose(self, history_view, anchor_code, k, rng, keep_mask=None, bias=None) -> list[solution]
```

- `keep_mask` (per element, optional) says which part of the anchor to keep; the
  generator rebuilds the rest. This is "where", not only "how much". A module that
  cannot honour it ignores it and says so through a capability flag. Anchored SLIM
  supports it directly (keep operations with head below a time). The released
  routing `E2ENet` does not: it keeps its present behaviour (a heat-map per stored
  solution, greedy decode, beam on three routes) behind `propose` with `keep_mask`
  ignored, which needs no new decoder.
- `bias` (per decision of the generator, optional) is the connector's output. It needs
  element-level information, so the connector reads the adapter's element embeddings
  together with the trunk's vector for the anchor; a trunk that only sees pooled
  solutions cannot produce it alone. Level 0 (`bias=None`) trains nothing and comes
  first. The connector is built only if the generator-alone baseline of section 7
  shows the jump to be the bottleneck.
- The released routing generator is weak on its own labels (successor top-1 0.417
  against 0.406 for copying the input). Replacing it by a public multi-task routing
  model in stage S4 is therefore both a test of the "frozen public model" claim and a
  likely improvement.

## 6. Pretraining mix

*The held-out problem in the table below is changed by section 11.*

**The tension.** Pretraining on routing alone risks a trunk that has learnt routing
habits. Putting job shop into the mix removes the problem on which transfer is
measured. Resolution: leave one problem out, in rounds, and keep one further problem
untouched.

| Round | Pretraining mix | Held out for the transfer cost | Untouched |
|---|---|---|---|
| 1 | CVRP and VRPTW, N = 50 and 100, one shared checkpoint | Job shop | A third problem outside routing and scheduling, not looked at |
| 2 | Round 1 plus job shop | The third problem | A fourth |

A transfer number that is tracked run after run becomes a tuning target: changes get
kept because they help job shop. The untouched problem is measured only at milestones
and is what a paper would report. It will be a problem that is neither routing nor scheduling (decision 4), so flexible
job shop, if added, is an ordinary member of the mix and not the final test.

A near-transfer number (pretrain on CVRP only, adapt to VRPTW) costs one extra
pretraining run and is worth having as the easy end of the scale.

**Diversity inside round 1.** Sizes, cost scales and time budgets are varied; costs
reach the trunk only normalised; start states come from several sources (M8). Move ids
are permuted and random subsets dropped per training sample, so the trunk cannot rely
on a fixed move set. That is a regulariser, not evidence of transfer.

**Mechanics.** Each problem gets the same share of gradient steps with its loss
normalised per problem. Labels come from the shared rollout generator. Adapters train
jointly with the trunk in pretraining; at adaptation the trunk is frozen and a fresh
adapter trains. Budgets follow the existing rungs (90-minute proxy, 12 to 24 hours to
confirm, a full run at milestones).

## 7. Transfer cost: the metric autoresearch tracks

*The first target problem named below is changed by section 11; the arms, the headroom
step and the reported numbers stand.*

**Setting.** Target problem P (first: job shop, generated Taillard-style instances for
decisions, the Taillard benchmark for reporting). All arms get the same adaptation
data, the same adaptation budget (the 90-minute proxy, two training seeds), the same
search budget on one CPU core, the same jump, instances and seeds. Decisions are on
search gap at matched CPU, never on label accuracy.

| Arm | Trunk | Trained on P | Role |
|---|---|---|---|
| `frozen` | Pretrained without P, frozen | Adapter (and connector) | The claim |
| `scratch` | Random, trained | Everything, proxy budget | What the same effort buys without pretraining |
| `scratch-long` | Random, trained | Everything, 12 to 24 hours | Ceiling |
| `random-frozen` | Random, frozen | Adapter (and connector) | Control: pretraining, or any fixed trunk? |
| `full-ft` | Pretrained, trained | Everything, proxy budget | Does unfreezing help |
| `floor` | None | Nothing | The best non-learned controller with the same jump: uniform random (2.21 % on Taillard today), adaptive roulette, bandit, sweeps |
| `generator` | None | Nothing | The frozen E2E model alone at the same budget (required by the autoresearch design, section 7.7) |

**Step 1, headroom.** gap(`floor`) - gap(`scratch-long`) must be positive with an
interval excluding zero and at least 0.3 pp. If not, P has no learnable headroom at
this budget; that is a finding about P and the transfer numbers are not computed.

**Step 2, reported numbers.**

- **Transfer cost** = gap(`frozen`) - gap(`scratch-long`), in pp, paired interval.
- **Recovered share** = (gap(`floor`) - gap(`frozen`)) / (gap(`floor`) - gap(`scratch-long`)),
  with a bootstrap interval over instances.
- **Pretraining value** = gap(`random-frozen`) - gap(`frozen`).
- **Adaptation effort**: trainable parameters, GPU-hours, and gap(`frozen`) at a quarter
  and half of the adaptation data.

**Reading it.** The direction holds if the recovered share is at least 0.7 and the
pretraining value is positive with an interval excluding zero. If the pretraining
value is about zero, the trunk's weights carry nothing across problems; what transfers
is then the architecture and the recipe, and "fine-tune a few parts" would have to
become "retrain a small trunk quickly". If `full-ft` is far ahead of `frozen`, the
adapter is too small or the trunk too specific.

**In the loop.** A standing scorecard, not a per-idea test. `scratch-long` depends on
the core code, so it is rerun when a class C core change is kept: one scorecard is
about 15 GPU-hours for the proxy arms plus 12 to 24 for `scratch-long`, plus search
evaluation. It therefore runs at kept core changes and milestones. A core change that
improves routing but worsens the transfer cost beyond the margin is flagged for a
decision.

**What has to exist first.** The job shop move set (PR 36) and a real jump generator
(SLIM or L2D proposer); the rollout-label generator; a job shop corpus; the adapter as
a separate module with adapter-only training. A first version can run with today's
trunk and the released CVRP checkpoint as `frozen` (the job shop design's arms), in
parallel with stage S1. It will mostly test the pipeline, since that checkpoint's
decisions carry little value at home (C1), and it is repeated once S1 has produced a
trunk that beats the bar.

## 8. Stages

| Stage | Work | Exit test | Rough effort |
|---|---|---|---|
| S0 | H0 oracle headroom, M0 fair bar, M1, M2 | The bar is fixed; the decision sites with headroom are known | Days, no training |
| S1 | Routing: M5 + M6a through M3, then M7, M8, M4; M6b and M6c where H0 allows | The solver with the move network beats the bar on both routing problems, interval excluding zero, memory declared | 1 to 2 weeks of proxy runs |
| S1' (parallel) | Adapter as a module, adapter-only training, rollout generator on job shop, first transfer scorecard with today's trunk | The scorecard runs end to end | Shared with the job shop work |
| S2 | One trunk checkpoint for CVRP and VRPTW with separate adapters; near-transfer number | Shared checkpoint within the margin of per-problem ones | Days after S1 |
| S3 | Transfer cost on job shop with the S1 trunk | The numbers of section 7 and their reading | 1 week |
| S4 | Jump: trunk decisions (from where, which candidate), generators behind `propose`, a public routing model in place of `E2ENet`, connector if the generator baseline calls for it | Not worse than the fixed rules on routing; job shop uses the same decisions | 2 weeks |
| S5 | Job shop joins the mix; transfer cost on the third problem | Section 7 on the new problem | Open |

Stopping points: after S0 if H0 finds no headroom anywhere on routing (then the
routing claim narrows as in section 4, and S1' and S3 carry the direction); after S1;
after S3 by the reading in section 7.

## 9. Decisions

Decided by Mahdi on 2026-12-14:

1. **Job shop is held out of pretraining until the first transfer measurement.** It
   joins the mix in round 2 (section 6).
2. **The released training recipe is no longer pursued.** The shared modules are
   trained from scratch on rollout labels. The released checkpoints stay the published
   reference and stay runnable.
3. **Routing jump generator.** The released `E2ENet` stays frozen behind the new
   interface through S3; a public multi-task routing model is tested in its place in
   S4.
4. **The untouched problem is neither routing nor scheduling.** Candidates are
   two-dimensional bin packing and a network design problem such as multicommodity
   capacitated network design. The choice is made later; until then no such problem is
   used for any tuning.

5. **(2026-12-16) Two-dimensional bin packing is tried first as the transfer problem.**
   It goes through the admission gate of section 11.3 before anything is trained.

Proposed and not yet decided (section 11.2): job shop's new role, network design as
the untouched problem, the fallback if bin packing fails the gate.

## 10. Risks

- **No headroom once sweeps exist.** The most likely way the routing half of this plan
  fails. H0 tests it first and without training.
- **Rollout labels inherit the sweep's bias** toward states that descend well greedily.
  The control arms and the search comparison decide.
- **Routing to scheduling may not transfer.** Section 7 measures it, with a control
  separating "pretraining helps" from "any trunk works".
- **The 24-instance numbers behind section 3 are noisy**, which is why S0 runs on the
  600-instance tier.
- **Complexity.** The adapter module, the heads and the `propose` contract add
  interfaces. Cards state their line counts and fall under the simplicity rule.

## 11. Revision of 2026-12-16: what the headroom checks changed

### 11.1 Results since the plan was written

Routing numbers are gaps in pp on the 600-instance generated set unless stated;
"bar" is three sweeps per basin and no move network (1.49 %).

| Check | Result | Source |
|---|---|---|
| Fair bar (M0) | Released network on its usual path: +0.30 against the bar (CVRP +0.20; used only at stalls, CVRP +0.43). Random untried move at stalls: +0.41 | training-pipeline notes, `2026-12-15_routing-h0a-result.md` |
| Move choice at stalls, free oracle, H0(a) | One-sweep lookahead -0.23 against the bar, full descent -0.32; CVRP -0.34 and -0.39, VRPTW -0.12 and -0.24 with zero inside or near the interval. Gated oracles, which isolate the move choice from leave timing, give -0.07 and -0.12. Charged with its own lookahead CPU the oracle loses by more than 1.5 | same |
| Same oracle with a stand-in for a learned head (18 ms per decision, pick among its top 3) | CVRP -0.14 ± 0.10, VRPTW +0.21 ± 0.14 | same |
| A head actually trained for it (M6a, CVRP only, 3 h from scratch on stall states) | +0.41 ± 0.11 against the bar, worse than random untried; 54 ms per call; held-out move top-1 0.55 against 0.63 for the most frequent label. Move head on routing stopped | `2026-12-15_m6a-cvrp-result.md` |
| "Is a network call worth making here" oracle at the call sites of the shipped solver | Charged oracle against never calling: +0.06 and +0.10; free: tie. No training | autoresearch round 7 |
| Network only on fresh solutions (idea 0009, on `main`) | -0.5 against the previous solver on two runs, level with the no-network bar, about 30 % less memory than it | PR 59 |
| Job shop, all step-level oracles (move, solution, both, move plus descent, jump timing) | Tie with uniform random at 10 s on 15x15 to 30x15. The long tabu takes 70 to 90 % of CPU. Splitting it creates headroom only by weakening the floor | `docs/ideas/jssp-e2-baselines.md` |
| Landing choice, H0(c): best of 4 landings after descent against the first | +4.2 points in the share of jumps that give a new best (from 1.4 %), per jump, 24 development instances, open loop, uncharged. Returns to the incumbent and repeated minima rise too, the pattern that did not convert to gap before. Picking by landing cost gets +0.9 and was stopped. Closed-loop check running | autoresearch round 9 handoff of 2026-12-16 |

Reading:

- **On routing, the home problem, the move choice does not pay.** A free oracle has
  0.2 to 0.3 pp over the bar, a realistically priced one half of that on CVRP and less
  than nothing on VRPTW, and the one head trained for it lost. The shipped solver
  keeps the released network on fresh solutions, where it is level with the bar and
  cheaper in memory; that is its measured value today.
- **Why.** Where local search is cheap, trying moves beats choosing them. Where one
  move is a complete local search (the job shop long tabu), there is nothing to
  choose. A move controller needs moves that are cheap, partial and complementary,
  and more options than the budget can try.
- **The jump side is the open question.** H0(c) is a large effect per jump but is not
  in the same unit as the rows above and has not been shown in closed loop.

### 11.2 What changes in the plan

Decided (section 9, item 5): two-dimensional bin packing is tried first as the
transfer problem, through the gate below.

Proposed, for Mahdi to confirm:

1. **Job shop** stays as the portability test of the loop and the adapter contract
   and as a target for the jump side. It is not the transfer test of the move network,
   so holding it out of pretraining (decision 1) no longer matters for that.
2. **A problem becomes a transfer target only after passing the admission gate**
   (11.3), which needs a minimal adapter and no training. This is step 1 of section 7
   moved in front of all adapter-network, corpus and training work.
3. **Network design stays the untouched problem.**
4. **If the closed-loop H0(c) check on routing passes**, card M6c (ranking jump
   landings) moves ahead of the move-side cards, and the jump-side oracles are run on
   job shop and bin packing so that the jump decisions get their own cross-problem
   table. If it does not pass, no part of the shared module has shown headroom on
   routing beyond what is shipped, and the plan is re-examined before any training.
5. **Fallback.** If bin packing fails the gate for the move choice, the search for a
   far-transfer problem for the move network stops. The network stays in the method
   on routing, shared across the routing family, and the cross-problem claim rests on
   the loop, the adapter contract and any jump decision that passes its gate.

### 11.3 Admission gate for a new problem

Everything runs on generated development instances with fresh seeds, on one CPU core,
with paired intervals clustered by instance. Published benchmarks are report-only,
except for the one comparison in G1.

**P0. Room at all (before any move is written).** Generator, solution decoder, a
strong lower bound and multi-start constructive heuristics only. Per class and size,
count the instances where the best constructive solution is above the bound by at
least one unit of the objective. If few have room, stop here.

**G0. Resolution and pre-registration.** An A/A run of the floor (same code,
different seeds) fixes the smallest difference the instance set can resolve. Every
effect in the gate is a paired difference of the primary metric, which is a mean
relative gap in percentage points (pp), with a 95 % interval clustered by instance.
"The threshold" below is the larger of 0.3 pp and twice the A/A half-width in that
unit. Before any
oracle runs, the following are written down and not changed afterwards: the primary
metric, the instance classes and sizes, two budgets taken from the floor's anytime
curve, and one pooled primary comparison per decision site.

**G1. Sound floor.** The floor is the best of: uniform random move choice, adaptive
roulette, repeated first-improvement sweeps in a fixed order, and the best static mix
(move frequencies tuned once on separate instances), all with the same jump. Two
references guard against a weak floor: a multi-start randomised constructive
heuristic at equal CPU, which the floor must beat, and one published metaheuristic
for the problem, against which the floor's distance is reported on the published
benchmark. A change to the move set is allowed only if the new floor is not worse
than the old one by more than half the threshold.

**G2. No move is the whole search.** Tested with only-this-move and
without-this-move arms: no single move alone comes within the threshold of the floor,
and removing any one move costs less than the floor's whole margin over the
constructive reference. A move that takes more than half of the floor's CPU is
flagged and examined; CPU share alone does not fail the gate.

**G3. Free oracles, against the right control.** Decision sites: next move, solution
to branch from, both, move plus descent, when to leave; for the jump: which stored
solution, best of k landings after descent. Where moves are randomised, an oracle
that keeps the best of several trials also gets free resampling, so each oracle is
compared with a control that keeps the best of the same number of draws of one random
choice. All metrics are minimised, so headroom is the control's value minus the
oracle's (positive means the oracle is better), as in section 7. A site passes when
the lower end of the interval of its headroom is at least the threshold, at both
budgets.

**G4. Worth more than time.** The headroom of a passing site is expressed as a CPU
multiple on the floor's anytime curve. Below 1.5 the site is not worth a network.

**G5. Price.** The oracle is rerun as a stand-in for a learned head: each decision is
charged the measured cost of a network call on routing (54 ms on one core, not the
18 ms first assumed), also at three times that, and the pick is drawn from the top
third of the options by oracle rank instead of the exact best. The charge is reported
as a multiple of the median move cost, so that slow moves do not make it look small.
Routing showed that this stand-in is optimistic (it predicted -0.14, the trained head
got +0.41), so the site is admitted only if at least the threshold survives at the
higher charge.

**Confirmation.** A site that passes G3 to G5 is rerun once, closed loop, on fresh
seeds before it counts.

A problem is a transfer target for the move network if a move-side site is admitted,
and for the jump decisions if a jump-side site is. Only then are the adapter network,
the corpus and the scorecard of section 7 built for it.

**The gate applied to the two problems with known answers** (from existing runs; "not
tested" means the arm does not exist yet):

| | Routing, move side | Job shop, move side |
|---|---|---|
| G0 | Not run in this form; 0.3 pp taken from earlier A/A runs | Not run in this form (the existing A/A reused seeds) |
| G1 | Not tested as written: no roulette or static-mix arm; the floor (three sweeps and jump) is 1.49 % from HGS at the same budget | Not tested as written: uniform random leads roulette and bandit on 30 benchmark runs; no sweep arm, no reference |
| G2 | Not tested: no single-operator arms | Long tabu alone is 0.61 pp from the floor; without it the floor loses 2.08 pp; it takes 70 % of CPU. Flagged: one move carries the search |
| G3 | Fails as now written: headroom of the free oracles 0.23 and 0.32 ± 0.08 pp over the bar, lower end below 0.3; gated oracles 0.07 and 0.12; no resampling control was run | Fails: all oracles tie with random |
| G4 | Not computed | Ten times the CPU buys 0.43 pp; nothing to compare |
| G5 | Fails: headroom 0.14 pp on CVRP and -0.21 on VRPTW at 18 ms | Not reached |
| Outcome | Not admitted; the trained head confirmed it (+0.41) | Not admitted |

The home problem does not clear the gate on the move side. The cells marked "not
tested" are cheap and are filled by whoever builds the gate tooling, so that the
1.5 multiple in G4 and the thresholds have a reference point. The jump-side column
for routing is filled when the closed-loop H0(c) result arrives.

### 11.4 Bin packing: what the gate needs

- **Problem.** Oriented two-dimensional bin packing: rectangles, no rotation, identical
  bins, minimise the number of bins.
- **Instances.** The ten standard classes (Berkey and Wang 1 to 6, Martello and Vigo 7
  to 10) from their generators with fresh seeds, at 100, 200 and 500 items. Classes
  of small items give few bins and costly packing even at 500 items and are expected
  to drop out at P0.
- **Bound.** The continuous bound is loose when items are large, which would show
  room that is not there. P0 uses the Martello and Vigo bounds (or dual feasible
  functions), and a long run of the floor as a second reference.
- **Solution.** The assignment of items to bins **and** the item order inside each
  bin. One deterministic placement rule (bottom-left fill) turns an ordered bin into
  a layout and decides feasibility. Its cost is part of every move and is charged;
  results for (bin content, order) pairs may be cached, and the cache is charged as
  it would be in a real run.
- **Search key.** Number of bins plus a tie-break in [0, 1) so that plateaus have a
  direction. Candidates: the fill of the weakest bin, or one minus the normalised sum
  of squared fills, which also moves when the weakest bin is not touched. Chosen at
  P0 by which gives the stronger floor.
- **Primary metric and effect size.** The metric is the relative excess of bins over
  the lower bound, 100 x (bins - bound) / bound, averaged over the pre-registered
  instances. It is built from bin counts only; the fractional key is never part of
  it. An effect is the paired difference of that mean between two arms, in pp, with a
  95 % bootstrap interval clustered by instance, and it is this number that is
  compared with the threshold of G0. Because the per-instance differences are whole
  bins and mostly zero, a sign test on the instances where the arms differ is
  reported beside every effect; a site passes only if the interval clears the
  threshold and the sign test agrees in direction at the 5 % level. G0's A/A gives
  the half-width in pp for this set; if twice that exceeds 1 pp, the set is enlarged
  before any oracle runs.
- **References for G1.** Multi-start randomised constructive heuristics at equal CPU
  (finite first fit, finite best strip, bottom-left fill with random orders); and one
  published metaheuristic on the published 500 instances (the tabu search of Lodi,
  Martello and Vigo, or a later set-covering or GRASP method), by its reported bin
  counts.
- **Moves**, each run to its own local optimum on the key, as on routing: (1) move one
  item to another bin; (2) swap two items between bins; (3) swap one item against
  two; (4) empty the weakest bin into the others; (5) reorder the items of one bin;
  (6) exchange a block of small items for one large item; (7) merge two bins and
  split them again; (8) ruin and recreate two or three bins. Moves 4, 7 and 8 run to
  a local optimum may each be close to a complete search; G2 tests this, and if so
  they are bounded to one application per call.
- **Jump.** A kick (ruin and recreate on a random share of the bins) as the level-zero
  generator, producing k candidates so that the jump-side oracles can run, with a
  "lowest landing key" arm beside the best-after-descent oracle.
- **What this test does not cover.** No public pretrained model for offline
  two-dimensional bin packing was found (published learned packers are mostly online
  or three-dimensional, with code but no confirmed weights). The gate tests the shared
  decisions only. The "connector to a frozen public model" half of the target stays
  tested on job shop and routing. The gate also does not test choices inside a move
  (which bin, which items), which is where a learned component might matter most on
  this problem.
- **Expectation, stated in advance.** The reviewer's prior is about one in three that
  a move-side site passes G3 and under one in five that it is admitted through G5,
  for the same reason as on routing: with cheap item moves, trying beats choosing.
  The test is still worth its cost because P0 and the gate need no training and
  settle the question either way.

## Review log

2026-12-14, independent review of the first draft: sound with changes. Adopted: the
price figures corrected (forward pass, not whole move); decision value ranked above
price; the no-op and stagnation evidence restated with what was refuted; the collapsed
node policy and the jump-rate confound added; the label-accuracy evidence qualified;
M4 repositioned as a price change, since trunk weights are already shareable; M3 tied
to card 0004 with a random-pick control; M6 split into three heads with controls and
label cost; `propose` given a keep mask and an honest account of what `E2ENet`
supports; generator-alone and bandit floors, a headroom step, a bootstrap interval and
an untouched problem added to the transfer metric; M8 made compatible with the fixed
corpus rule; the oracle headroom check H0 added as the first experiment.

2026-12-16, independent review of sections 11.3 and 11.4: sound with changes. Adopted:
the calibration table marks what was never tested instead of "passes"; the oracle is
compared with a resampling control; static-mix and fixed-order floors; G2 by
only-one and leave-one-out arms; G5 at the measured call cost with a sensitivity run
and a rank-fraction pick; pre-registration and closed-loop confirmation; for bin
packing, a stronger bound, real references, bins as the only metric, item order as
part of the solution, and the P0 pre-check before any move is written.
