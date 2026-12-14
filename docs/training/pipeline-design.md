# Training pipeline: design

Status: implemented in `training/` (2026-12-13); reviewed, fixes from the review are folded in below. Rebuilds data generation and training for the node and
move selection model (`HeuristicNet`) and the jump model (`E2ENet`), which were not
released. Sources: the paper (method section 3.5 and appendices E and F), the label code
that did ship in `model/model.py`, `model/layerLossBCE.py`, `model/layerE2E.py`, and the
optimiser and scheduler state stored in the released checkpoints.

## 1. What the released code and checkpoints fix

| Fact | Where it comes from | Consequence |
|---|---|---|
| A training batch is one `Sample` made of several blocks (sub-graphs); `n` holds block sizes | `HeuristicNet.forward`, block attention mask | A training sample is a list of sub-graphs of one instance, as in Fig. 6 of the paper |
| Node label = the node(s) with the smallest `g_dst` in its block; move label = one-hot of `m_bst` on those nodes only | `HeuristicNet.forward` | `g_dst` is an integer distance to the reference solution, given for every node; `m_bst` only matters on the positive node |
| Every block must have exactly one positive node and one positive move | `LossBCELayer` weights divide by the per-block label sums (0 gives inf, then NaN) | Sub-graphs whose closest node is not unique, or has no unique best move, are discarded (the paper says the same) |
| Class weights: positives weighted (negatives / positives) per block; node loss scaled by 19 | `LossBCELayer` | Kept as is |
| Jump loss: `BCEWithLogitsLoss(pos_weight=60)` on an `l x l` arc matrix per solution, target in `batch.t` | `E2ENet.forward` | Target arc matrices are built from reference solutions; the closest of K references is picked per solution (paper eq. for `k*`; the commented code in `E2ENet.forward` does the same) |
| Arc matrix indexing: row/column = node id, depot = 0, depot-to-depot pairs excluded | `predictJump` (Hellinger references) | Same encoding for targets |
| Optimiser Adam(lr 1e-4, weight decay 1e-5); StepLR(step_size 100, gamma 0.998) | checkpoint `optimizer_state_dict`, `scheduler_state_dict` | Same |
| The checkpoint `epoch` is 100 x the scheduler's `last_epoch`; Adam has taken 7.7 (VRPTW moves) to 28 (CVRP jump) steps per epoch | checkpoint state | One epoch = a fixed number of optimiser steps; the scheduler steps once per 100 epochs, when a checkpoint is written. The paper's "50K / 25K iterations" are these epochs (released: 47,100 and 19,300 for VRPTW) |
| Weights saved from `DataParallel` (`module.` prefix); file name `checkpoint_epoch_<epoch>.pth` with keys `epoch`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict` | checkpoints, `inferance.load_model_weight` | Written the same way, so `RunHH.py` loads a fine-tuned model unchanged |
| Features are built by `embed_sample` and `HistoryHH.update` | `historyHH.py` | Training blocks are built by replaying each sub-graph through `HistoryHH.update`, so features and random-walk encodings are computed by the inference code itself |

## 2. Layout

```
training/
  core/            problem-agnostic: corpus format, sampling into batches, trainer
    corpus.py      sharded HDF5 corpus + JSON manifest (generator version, seeds, hashes)
    trainer.py     loop: warm start, wall-clock budget, seeds, checkpoints, metrics log
    sampling.py    sub-graph sampling and label derivation
    tasks.py       the move and jump tasks: batches, losses, metrics
    checkpoint.py  checkpoints in the released layout
  vrp/             problem module for CVRP and VRPTW
    instances.py   generators: Kool et al. CVRP, MVMoE VRPTW (Learning-to-Delegate time windows)
    reference.py   HGS reference solutions (PyVRP)
    psg_moves.py   perturb-and-improve search graphs, sub-graph sampling, labels
    psg_jump.py    ALNS trajectories, reference sets, jump samples
    adapter.py     builds model inputs with embed_sample / HistoryHH
    family.py      registry entry: generator options, record builder, input widths, released checkpoints
  registry.py      --problem name -> family module, imported lazily
  paths.py         repository root and the inference folders on sys.path
  models.py        the two networks with the released hyper-parameters, sized by the problem; --train-only
  gen_data.py      CLI: one shard of instances -> corpus shard (one Slurm array task)
  train.py         CLI: train or fine-tune either model
  eval_labels.py   CLI: label-fidelity check
scripts/fir/       gen_data.sbatch, train.sbatch, eval_ab.sbatch
```

The core knows a search graph only as solutions in creation order with a parent, an
edge type, a distance to the reference and optional outcome arrays, plus opaque
`payload` and `solution` encodings. The problem module (`training/vrp/adapter.py`)
supplies `instance(payload)`, `block(instance, solutions, parents, moves) -> Sample`,
`concat(blocks)`, `decisions(instance, solution) -> [l, l]` and `n_moves`; data
generation is problem-specific and lives in the family module. The training core and
the CLIs import nothing from `vrp/`: `gen_data.py`, `train.py` and `eval_labels.py`
take `--problem` from `registry.py`, which imports `training/<family>/family.py` only
when one of its problems is asked for. A new problem adds a family module with
`PROBLEMS`, `adapter(problem)`, `add_gen_args(parser)`, `instance_name(problem, args, seed)`,
`make_record(args, adapter, seed, name, banned)`, `model_dims(problem)` (input widths and
move count), `released(kind, problem)` and `ADAPTER_PREFIXES`, and one line in
`registry.FAMILIES`. `jssp` is registered and waits for `training/jssp/family.py`.

## 3. Node and move data (appendix E)

Per training instance:

1. **Reference** `s*`: PyVRP HGS with a fixed time limit (default 30 s for N = 100)
   and a recorded seed. At 10 s it reproduces the bundled best-known cost of MVMoE
   instance 0 exactly.
2. **Perturb**: for each target gap g in {0.1, 1, 2, 3, 4, 5, 10} % and R repeats
   (default 3), start from `s*`, put the large-penalty mechanism of
   `Solution.addPenalizedEdges` on one more arc of `s*` at a time and apply a random move,
   until the true cost is at least `(1 + g) cost(s*)`; accepted if the gap is at most
   `max(2g, g + 0.5 %)`, else retried. Only moves 0 to 6 honour the arc penalty (the PyVRP
   moves 7 to 18 use their own cost evaluator), so perturbation draws from those, except intra-route 2-opt (move 2), which can cycle
   forever under the arc penalty (it hung 13 % of instances in the first Fir run).
3. **Improve**: remove the penalty and grow a search graph from the perturbed solution.
   At each expanded node all 19 moves are applied, each with its own seed (moves 0 to 6
   are randomised); every improving, new result becomes a child, linked by an edge of
   that move type. The walk continues from a random improving child until no move
   improves. Side children are leaves.
4. **Stored per node** (corpus `extra/`): cost; directed and undirected distance to `s*`
   (reference arcs / edges missing); for expanded nodes the cost change and both distances
   of every move's result. Labels are derived from these at training time, so label
   variants need no regeneration.
5. **Labels**, for a variant "closest = smallest d": positive nodes = smallest `d` in the
   block; best move of a node = the unique improving move whose result has the smallest
   `d` (none on ties). Variants: `cost` (d = objective; best move = largest improvement),
   `directed`, `undirected`.

**Which variant the released weights were trained on.** First local check (3 held-out
VRPTW instances, 30 samples): only `cost` labels fit the released node/move model
(loss per block 344 against 3,900 to 4,400 for the arc-distance variants; move top-1
0.37 against 0.09 to 0.15). The released model also gives probability 0 to every node
that already has a child in its block, which is what cost labels teach (a parent always
costs more than its improving child). The paper's wording supports this: "tie for the
best improvement". `cost` is therefore the default. It does not yet fit fully: the
released model is still below the move-frequency baseline and above a random model's
loss, so part of the original recipe (probably how many children a node had, or how
sub-graphs were cut) is still different. This is measured at scale on Fir before any
fine-tune is trusted.

Sub-graph sampling: a connected piece of one graph grown along child edges from a
random expanded node, size from N(5, 2) (`PARAM_SUBGRAPH_SAMPLE_MU`, `SIGMA` in
`datastructures.py`), clipped to [2, 24]. Kept if at least one positive node has a
best-move label (a block without one makes the loss weights divide by zero); positive
ties are kept, as the loss allows several positive nodes. A training sample is 1 to 32
sub-graphs, each from a different graph of one instance, at most 1,024 solutions
(`VRP_MAX_SUBGRAPHS`, `VRP_MAX_SAMPLE_SSIZE`). Each block is replayed through a fresh
`HistoryHH` in creation order (reusing one history would purge the previous block).

## 4. Jump data (appendix E)

Per training instance: M runs (default 8) of `ALNSLocal` (the same ALNS used in the
warm start) from random starts (`perturbSolution` on the savings solution), each until
no improvement for a fixed number of iterations. Each run is recorded as a chain
exactly as `HyperHeuristic.intialPhase` records the warm start (edge type = the
improvement move index). A jump sample is 1 to 32 sub-graphs (runs of consecutive
solutions) from different runs of one instance.

Reference set (K up to 4 stored): `s*` plus distinct solutions reached by perturbing
`s*` to 0.1 % and improving back to within 0.1 % of `s*`. Training uses K = 1 (`s*`) by
default, like the live code (`self.loss(comp, batch.t)`); with `--k-refs` > 1 the target
of each solution is the reference closest in L1 to the predicted probabilities. First
local check: the released jump model is far better than a random one on these labels
(successor top-1 0.43 against 0.06) but only slightly better than copying the input
solution (0.41).

## 5. Training

`python -m training.train --model {moves,jump} --problem {vrptw,cvrp}`:

- `--init {released,scratch,PATH}`; warm start loads weights, optimiser and scheduler
  state. `--reset-optim` keeps only the weights, `--warmup-steps` ramps the learning rate,
  `--lr` overrides it (the three warm-start arms: full state, reset with warm-up, low LR).
- Clock: the optimiser step, stored as `global_step` in the checkpoint. An epoch is
  `--steps-per-epoch` steps (default 8 / 25, near the released ratios of 7.7 to 28);
  the scheduler steps when the epoch count reaches a multiple of 100.
- One forward pass per sample; a step accumulates gradients over `--batch-size` samples
  (48 / 16). The pooling-index bug in the GGCN aggregation mixes blocks of one forward
  pass, so samples of different instances are never packed together.
- `--budget-minutes`, `--max-epochs`; a checkpoint is always written at the end, in
  `<run-dir>/checkpoints/` in the released layout. The files under `model/` are never
  written.
- `--train-only {all,adapter,PREFIXES}` trains a subset and freezes the rest: `adapter`
  is the problem's declared input layers (`ADAPTER_PREFIXES`; on routing the cyclic
  positional embedding and the graph embedding, 11,104 of 7.9 M parameters), or give
  comma-separated name prefixes or globs. Frozen parameters stay out of the optimiser,
  batch-norm layers with only frozen parameters stay in eval mode (running statistics
  unchanged), and the optimiser starts fresh. The counts of trainable and total
  parameters are logged. Default `all`, which is the previous behaviour.
- `--seed` seeds Python, NumPy, torch and the sample stream (fixed given the number of
  data-loader workers); logged with the corpus manifest hash, commit and initial
  checkpoint hash in `<run-dir>/log.jsonl`.
- Held-out label metrics at start, every `--eval-every` epochs and at the end.

`python -m training.eval_labels` scores checkpoints on a held-out corpus under every
label variant, with baselines: lowest-cost node, chance, most frequent move label;
for the jump model, copying the input solution.

## 6. Instances and leakage

- VRPTW: the MVMoE generator (uniform coordinates, demands 1..9 over capacity 50,
  service 0.2, depot horizon [0, 3], Learning-to-Delegate time windows), written in the
  repository's text format.
- CVRP: the Kool et al. generator (uniform, demands 1..9, capacity 50 at N = 100).
- Training seeds are drawn from a range disjoint from 1234 (the NeuOpt test seed); every
  generated instance is hashed and checked against all bundled test sets.

## 7. Acceptance tests (autoresearch design, section 8.1)

1. **Label fidelity**: on a held-out label set, the released checkpoints must beat the
   trivial baselines clearly (node: lowest cost, chance; move: at least 3x chance and
   above the most frequent label; jump: above copying the input), and score best on one
   label variant. If not, the rebuilt labels differ from the originals.
2. **No degradation**: a short fine-tune from the released checkpoints, compared with
   the released checkpoints on the same test instances, seeds and iteration budget
   (paired), stays within a non-inferiority margin stated before the run; reported with
   the agreement of its decisions with the released model's, so that "no change" is not
   read as "no harm". Early warnings: training loss should not drop fast in the first
   ~50 steps (fast drop = different labels), and a zero-LR round trip must reproduce
   search results exactly.

## 8. First Fir results (2026-12-14, commit 69262a6e)

Corpus: VRPTW-100, 360 training seeds (10000000+) and 48 held-out seeds (20000000+), HGS 30 s.
45 instances hit the 600 s per-instance limit (a 2-opt cycle in perturbation, fixed in 69262a6e
for later runs), leaving 303 usable.

Label check, 400 held-out samples on one H100 (released vs untrained model):

| Labels | Released loss/block | Released move top-1 | Move-prior baseline | Untrained loss/block |
|---|---|---|---|---|
| cost | 419 | 0.27 | 0.42 | 194 |
| directed arcs | 4,584 | 0.10 | 0.28 | 168 |
| undirected arcs | 4,457 | 0.11 | 0.29 | 165 |

Jump model (K=1): released successor top-1 0.417 vs copy-input 0.406 and untrained 0.061.
The cost labels are the closest match, but the released move model is still below the move-prior
baseline, so the original label recipe is not fully recovered.

Fine-tunes from the released weights, 60 min on one H100, seed 1: the move model went from
held-out move top-1 0.27 to 0.29 (2,968 steps); the jump model kept successor top-1 at 0.42
(8,775 steps) while its held-out loss rose from 0.71 to 1.55, so it is overfitting the 303 instances.

Paired search on the 200 MVMoE VRPTW-100 test instances, 200 iterations, one CPU core, seed fixed
(gap to MVMoE BKS; margin 0.2 points, 95 % bootstrap CI):

| Arm | Mean gap | Diff vs released | 95 % CI | Better / worse | Non-inferior |
|---|---|---|---|---|---|
| released | 6.05 % | | | | |
| fine-tuned moves | 5.98 % | -0.07 pts | [-0.31, +0.15] | 105 / 92 | yes |
| fine-tuned jump | 6.03 % | -0.03 pts | [-0.26, +0.20] | 97 / 100 | yes |

So a short fine-tune does not degrade search; neither arm shows a significant gain.

Caveat on the jump results above: that corpus was built before a fix to `psg_jump.alns_chain`
(06f98029). ALNSLocal keeps a reference to the initial solution and copies each improvement into it,
so the root of every chain was the final best solution rather than the start. The move labels do not
use ALNS chains and are not affected.

Rerun on a corpus regenerated with both fixes (v3: 360 training + 48 held-out seeds, none hit the
600 s limit), same settings, seed 1:

- Jump label check, released model: successor top-1 0.419 vs copy-input 0.403, untrained 0.065.
- Jump fine-tune, 60 min, 9,025 steps: held-out successor top-1 0.421 -> 0.421, held-out loss
  0.71 -> 1.45. The chain-root bug was not the main cause of the overfitting.
- Paired search, same 200 instances: fine-tuned jump 5.96 % vs released 6.05 %,
  diff -0.09 pts, 95 % CI [-0.34, +0.15], better / worse 101 / 93. Non-inferior.

## 9. Rollout labels (`training/core/rollout.py`)

The single label generator for the shared modules (plan `docs/ideas/shared-modules-plan.md`
section 4; schema owned by shared-modules, handoff 2026-12-14). It calls only the problem
adapter of `problems/base.py` (`new_solution`, `set_rng`, `copy_into`, `apply_move`, `embed`,
and `search_key`, `descent_moves`, `cost_scale` when present) and imports nothing problem-specific.

- `State`: one basin prefix at one moment of a run: source tag (`jump_landing`, `sweep_end`,
  `warm_start`, `perturbed_reference`), incumbent key, run id, position, and the basin's
  solutions with parent and move.
- `label_state` expands a connected set: the newest solution (the stall state the solver
  decides at), the best-key one (the M6a control acts on it), the whole tree path between them
  through their common ancestor whatever its length, then further ancestors of the newest up to
  `expand` solutions. It returns a corpus `Graph` of kind `rollout`: `dist` is the search key, and `extra`
  holds, per solution and move, `changed`, `key_after_move`, `key_after_descent`, `price` and
  `seed`; per solution `expanded`, `key_after_sweep` (one sweep with no move first),
  `moves_to_basin_min`; and per state `basin_final_min`, `incumbent_key`, `cost_scale`,
  `run_id`, `position`, `source` (index into `SOURCES`).
- Move label (`best_moves`): among changed moves whose key after move plus sweep is strictly
  below the sweep alone, the lowest; ties go to the smallest stored seed (a fixed pseudo-random
  order per solution, not the lowest move id). No label where no move qualifies. Without the
  sweep bar, a no-op move ties with the sweep and the label was mostly move 0.
- Seed of a (solution, move) pair: 63 bits of BLAKE2b over the solution code and the move id.
  The move runs with that seed for the solution's generator and NumPy's global one, so labels
  are reproducible (checked: two runs give identical arrays apart from `price`).
- Descent: one first-improvement sweep over `adapter.descent_moves()` in the order given,
  default every move in id order. `descent_spec(adapter)` returns what goes in the manifest.
  The job shop adapter declares `(0, 3, 4, 1, 6, 5)` (no long tabu, no kick); routing declares
  none yet and descends over all 19 moves.
- Leave label: by default the basin's final minimum is taken from the recorded prefix; pass
  `basin_final_min` and `final_min_position` when the basin's continuation is known.

- Storage: `dist` of a rollout graph is the float64 search key (integer distances of the other
  graph kinds stay int32).
- Training: `MovesTask` reads `rollout` graphs next to `moves` graphs through `tasks.rollout_view`.
  Sub-graphs are grown over expanded solutions only (`rollout_children`), so every node and move
  label in a block is real. The positive node is the solution whose labelled move reaches the
  lowest key; keys become integer ranks, since the loss only compares them with the block minimum.
  The unchanged HeuristicNet loss on this view is a pipeline test, not a baseline: the plan's
  first trained baseline is M5 with the M6a head, an autoresearch card.
- Routing states (`training/vrp/psg_rollout.py`, `gen_data --kinds rollout`): basins grown by
  descent from reference-perturbed solutions (gaps 0.1, 1 and 5 %, two each) and two from the
  warm-start trajectory; a random prefix of each is the state. These do not depend on the bar
  solver; the on-policy states of card M8 come after stage 0.
- Local pilot, three VRPTW-100 instances: 62 expanded solutions, 20 with a move that beats the
  sweep alone (move labels spread over 10 move ids). About 25 s of labelling per instance.

Measured on one core (seven-solution basins, two solutions expanded): VRPTW-100 about 0.75 s per
expanded solution after reusing solution objects and reading key and code directly (2.9 s before; 19 moves, each followed by a 19-move sweep), job shop 10x5 about 0.15 s.
Routing is now within the plan's 0.5 to 1.5 s estimate. The state sampler (which run, which
moments) is not part of this module; it comes with the on-policy corpus (card M8).
