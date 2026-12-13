# Reducing COAgents memory: what dominates and what to do about it

Date: 2026-12-13. Scope: inference memory (and the inference time that goes with it) of
the code on `main`. Inputs: the literature review in
[`docs/literature/large-n-memory-review.md`](../literature/large-n-memory-review.md), the
code, and measurements made with
[`scripts/profiling/memory_probe.py`](../../scripts/profiling/memory_probe.py).

## 1. Summary

1. **The N^2 memory is real, but almost all of it is avoidable without touching the
   method.** The jump model builds two N x N attention maps per layer and an N x N x 8
   decoder tensor for **every** solution in the history. In the `simple` and beam jumps one
   heat-map is used, and those were 41 of the 48 jump-model calls in a traced run. Running
   the per-solution part (DACT encoder and decoder) on that one solution gives the same
   heat-map (max difference 2.4e-6, identical decoded routes on 48 of 48 recorded calls) and cuts the peak of that call from 3.2 GB to 0.64 GB at N = 101
   with 700 stored solutions. The saving grows with N^2: at N = 1001 the stock call would
   need tens of GB, the restricted one was measured at 0.9 GB (100 solutions). The other 7
   calls (Hellinger jumps) need all heat-maps as candidates; computing them one at a time
   gives the same pick and was measured at 1.1 GB for the same size.
2. **The Hellinger jump has a second, host-side blow-up** that the paper and the review do
   not list: a NumPy broadcast of size S x B x N^2 (0.93 GB at N = 101, S = 700; about
   32 GB at N = 1000 with a realistic history). Written as two matrix products it needs
   55 MB and is 20x faster.
3. **Once those are fixed, what is left is linear, not quadratic:** every network call
   carries an N-row feature matrix for every stored solution through wide MLPs, about
   1.3 MB per stored solution at N = 101 and about 8 MB at N = 1001. The move model pays
   this on every iteration, for all basins, although only the active basin's outputs are
   used. This is the term the literature ideas should target.
4. **The settings are less of a problem than they look.** The 96-solutions-per-basin cap
   (paper: 64) never bound in a 1000-iteration run: the active basin peaked at 43
   solutions and purged basins kept 6 solutions on average. The history held at most 239
   solutions, far below the 3072 cap. What drives the size is the 32 kept basins, and the
   fact that both networks see all of them.
5. Attention across solutions (the dense S x S matrix) is not a memory driver at realistic
   history sizes: 16 x 239^2 x 4 B = 3.7 MB per layer.

Recommended order: A1 to A4 (exact, no retraining), then B1/B2 (active basin only,
needs an A/B on quality). The literature ideas (Section 5) come after a run at N of 1000
or more shows what is left. Details and ranking are in Section 6.

## 2. What dominates memory now

### 2.1 How this was measured

- Machine: Apple Silicon Mac, CPU, torch 2.4.1, released VRPTW checkpoints.
- **Peak per call:** one forward pass on a synthetic history with S solutions of N nodes
  in B = 32 basins, in a fresh process. The number reported is the peak resident memory
  added on top of the loaded models. On a GPU the same tensors live in device memory; the
  allocator differs, so treat the figures as accurate to tens of percent, not exact.
- **Real history size:** one 1000-iteration solve of `MVMoE_data/instance_0` (N = 101) with
  early stopping off, logging basins and solutions at every network call. One instance and
  one seed: the history shape should be confirmed on a few more before it is relied on.
- **Equivalence:** the 48 history samples seen by the jump model in that run were saved
  and replayed through the stock and the modified inference.
- Timings are single-threaded. The baseline is a lifetime peak, so the added-MB figures
  are biased slightly low; the slopes are not affected.
- Not measured: GPU device memory, training memory (no training code in the repo), and
  real runs above N = 101 (no larger dataset or checkpoint).

### 2.2 Real history size (N = 101, 1000 iterations, 43 jumps)

| Quantity | Value |
|---|---|
| Basins kept | 33 (the limit check allows 32 + 1) |
| Solutions in history, S | mean 140, max 239 |
| Purged basin length (root-to-best path) | mean 6.3, max 11 |
| Active basin when a jump fires | mean 23, max 43 (cap 96 never reached) |
| Active basin as seen by the move model (PSG2) | mean 7, max 23 |
| Move-model calls / jump-model calls | 957 / 48 |
| Jump-model calls by use | 34 beam steps and 2 simple jumps (one heat-map used); 5 failed beam steps (one heat-map used, result discarded); 7 Hellinger jumps (all heat-maps are candidates) |
| Time in move-model calls / jump-model calls | 351 s / 46 s of 411 s |
| Peak process memory | 2.4 GB |

Jumps are triggered by 12 iterations without improvement, not by the basin cap. So
S is about 32 x 6 + 40, roughly 240, and the review's working figure of 700 is an upper
scenario. The move model is called with about 200 solutions of which about 7 are in the
active basin, and its cost per call grows from 0.07 s early to 0.53 s late in the run.

### 2.3 Peak memory per call

Added peak memory in MB. "Row" and "chunk" are the exact variants described in Section 3.

| N | S | move model | jump model, stock | jump, one row (A1) | jump, chunked (A2) |
|---|---|---|---|---|---|
| 101 | 100 | 161 | 508 | 107 | 195 |
| 101 | 200 | 292 | 992 | 226 | 314 |
| 101 | 400 | 527 | 1857 | 369 | 572 |
| 101 | 700 | 919 | 3184 | 636 | 805 |
| 201 | 100 | 347 | 1777 | 239 | 452 |
| 401 | 100 | 508 | 4362 | 372 | 1458 |
| 1001 | 100 | 1294 | not run (est. 25 to 35 GB) | 889 | 6151 |
| 1001 | 700 | 5750 | not run (est. 170 to 250 GB) | 5196 | 7594 |

Hellinger selection on the host (NumPy), B = 32 references:

| N | S | stock broadcast | two matrix products (A3) |
|---|---|---|---|
| 101 | 700 | 926 MB, 0.88 s | 55 MB, 0.04 s |
| 401 | 100 | 2091 MB, 1.45 s | 147 MB, 0.18 s |

Time for the jump call at N = 101, S = 700: stock 5.6 s, one row 2.2 s, chunked 5.5 s.
The chunked column used 16 solutions per chunk; at large N the chunk should be 1 or 2
(the N = 1001 figures are dominated by 16 simultaneous N^2 blocks). With one solution per
chunk, N = 1001 and S = 100 took 1075 MB and 22 s instead of 6151 MB and 33 s.

### 2.4 The terms, with measured rates

| Term | Where | Size | Measured rate |
|---|---|---|---|
| Per-solution N^2 in the jump model | `model/layer_DACT.py`: attention scores and softmax for two aspects x 4 heads x 3 layers; decoder `compatibility` (8 channels) plus the two 32-channel MLP outputs alive at once | up to S x N^2 x (16 + 72) floats | 250 to 360 B per (solution, node pair): 3.6 MB per solution at N = 101, about 300 MB at N = 1001 |
| Returned heat-maps | `E2E_model_inference` returns all S maps to NumPy, after a sigmoid copy | S x N^2 x 4 B, twice | 29 MB at S = 700, N = 101; 1 GB at S = 240, N = 1001 |
| Hellinger broadcast (host) | `HyperHeuristic.py:408-409` | S x B x N^2 x 4 B, built twice in sequence | matches: 926 MB at S = 700, B = 32, N = 101 |
| Per-solution, per-node features (both models) | row-wise MLPs of width 320 to 448 in `layerGatedGCN.py`, `layerMaskedBlockTransformer.py`, `layerLossBCE.py`, with several temporaries alive | S x N x about 2000 to 3000 floats | 1.3 MB per solution at N = 101, 7 to 8 MB at N = 1001 |
| Attention across solutions | `layerMaskedBlockTransformer.py:81-94`, dense then masked | 16 x S^2 x 4 B per layer | 3.7 MB at S = 239; 31 MB at S = 700 |

Three corrections to the review's Section 2 table:

- The decoder peak is about 9x the `compatibility` tensor alone, because the value MLP
  expands 8 channels to 32 twice while the input is still alive.
- "Only one output row is used" holds for `simple` jumps and the beam step. In `hellinger`
  mode (third jump onwards, when the beam step is not yet active or fails) all S
  heat-maps are candidates.
- The history is much smaller in practice than S = 700 (Section 2.2), so at N = 101 the
  stock code peaks near 1 GB per jump call, consistent with the 2.4 GB process peak.

### 2.5 Projection to N = 1001 with the measured history shape (S = 240, B = 33)

| Call | Stock | After A1 to A4 | After B1/B2 as well (active basin only, 40 solutions) |
|---|---|---|---|
| Jump model, simple / beam | 60 to 90 GB | about 2 GB (240 x 7.4 MB, plus 0.3 GB for one heat-map) | about 0.6 GB |
| Jump model, Hellinger | 60 to 90 GB, plus 32 GB host for the broadcast | about 2.5 GB with one solution per chunk | about 0.6 GB |
| Move model, every iteration | about 1.6 GB | about 1.6 GB | about 0.1 to 0.3 GB |

These are extrapolations from the per-solution rates in Section 2.4, not runs.

## 3. Tier A: exact fixes, no retraining, no change to the method

Status: A1, A2 and A4 are implemented (`E2ENet.forward_backbone` / `forward_rows`,
`E2E_heatmap_function` in `model/inferance.py`, used by `predictBeam` and `predictJump`).
For A3 the code keeps the original broadcast formula and applies it to one chunk of
candidates at a time. That bounds the host memory in the same way without changing the
summation order; the matrix-product form flipped near-tied picks and remains an option
if its speed is wanted. Heat-maps computed a few at a time differ from the full-batch
ones by up to 2.4e-6, and seeded solves are identical step for step on CPU
(`scripts/profiling/compare_trajectory.py`).

These change how the same numbers are computed. A1 to A3 were checked against the stock
code on the 48 histories the jump model received in the traced run.

**A1. Run the DACT encoder and decoder only on the solution whose heat-map is used.**
In `E2ENet.forward` only the GGCN and the block transformer mix information between
solutions. The DACT layers and the decoder treat each solution as a batch element. So:
run the backbone on the whole history as now, keep the three transformer outputs, then run
DACT + decoder on the selected row (`local_area + sol_id`) for `simple` jumps and
`predictBeam`. Result: max abs difference 2.4e-6, identical routes on 48/48. Memory
3184 to 636 MB and time 5.6 to 2.2 s at N = 101, S = 700. This removes the factor S from
every N^2 term. `jump_backbone` / `jump_rows` in the probe script are a working version.

**A2. Hellinger jumps: compute heat-maps in chunks and keep a running best.** All S
heat-maps are candidates, but only the winner is decoded. Compute DACT + decoder for a
few solutions at a time, score them, keep the best heat-map. Same pick and identical
routes on 48/48. Memory 3184 to 805 MB at N = 101, S = 700 with chunks of 16; no time
saving. The chunk size should shrink as N grows (1.1 GB at N = 1001, S = 100 with one
solution per chunk). Only 7 of 48 calls took this path in the trace.

**A3. Write the Hellinger distance as two matrix products.**
`(1 - sqrt(P)) @ R.T` and `(1 - sqrt(1 - P)) @ (~R).T` replace the S x B x N^2
broadcast. 926 to 55 MB and 0.88 to 0.04 s. Summation order changes, so the distances
differ by about 4e-5 relative; with NumPy this flipped the pick on 2 of 48 jumps, with
the float32 torch version inside A2 on 0 of 48. Ties this close are noise, but it is not
bit-exact.

**A4. Do not return S heat-maps to the host.** With A1/A2 only one heat-map leaves the
device. Today all S are copied (sigmoid on device, then NumPy), about 1 GB at N = 1001.

**A5. Chunk the row-wise MLPs of the backbone over solutions.** The wide MLPs
(`Z`, `F`, `U`, `V`, loss-layer MLP) act on each (solution, node) row independently, and
batch norm in eval mode is row-wise too. Applying them in slices bounds the temporaries
that make up most of the 1.3 MB per solution. Not prototyped; expected to cut the linear
term by 2 to 4x. Lower priority than B1/B2, which remove most of the rows instead.

**A6. Small items.** `th.inference_mode()` instead of `no_grad`; drop the `.copy()` before
`from_numpy` in both inference wrappers; reuse the concatenated history between
iterations instead of rebuilding it in `history.sample()`. These are tens of MB and some
time, not GB.

Settings, for the record: lowering `maxPSGsolutions` from 96 to the paper's 64 would have
changed nothing in the traced run. `maxPSGsamples` (32) is what sets S. The limit check
at `historyHH.py:272` runs before the append, so 33 basins are kept.

## 4. Tier B: behaviour changes that need no retraining

Each changes what the networks see or how a jump is chosen, so each needs an A/B on
solution quality before it is adopted. Several are already being tested by the
inference-speed work (Section 7).

One fact lowers the risk of B1 and B2. By design, old basins do not inform the networks'
outputs for the active basin: the transformer mask is within a basin, search-graph edges
never cross basins, and the GGCN pooling is per solution. The only cross-basin path in
the code is the pooling index in `simple_normalized_aggregation`
(`layerMaskedBlockTransformer.py:14`), which averages rows taken from different
solutions. So running the networks on all basins is, apart from that artifact, compute
whose result is thrown away. What old basins really supply is outside the networks: the
Hellinger reference set (from stored routes) and extra candidate heat-maps.

| # | Change | Memory effect | Risk |
|---|---|---|---|
| B1 | Move model sees only the active basin. Its predictions for old basins are zeroed anyway (`predictMove`). | S from about 200 to about 7 to 40 on every iteration: 5x to 20x on the dominant per-iteration term, and the same on time | Not output-identical with the released weights because of the pooling index above. Under test in inference-speed's `ab_moves_input.py`. |
| B2 | Jump backbone sees only the active basin (simple/beam), or the last k basins via the existing `history.sample(n_samples)` argument. | Removes the remaining S x N x width term from jump calls | Same caveat as B1. |
| B3 | Hellinger candidates limited to the active basin, or to the best solution of each basin. | Candidates from S to about 40 | Changes which heat-map is picked. Replaying the stock rule on the 46 recorded histories with at least 3 basins, its pick was in the active basin on 24. |
| B4 | Fix the reference inversion in the Hellinger selector. After the cast to `uint8` (`HyperHeuristic.py:397`), `~reference_solutions` is 254/255, not 0/1, so the second term ignores the references. Replayed on the same 46 recorded histories, the stock pick equals "the heat-map with the largest total mass" on 46; a boolean NOT would pick a different heat-map on 26. (The run itself used this selector 7 times.) | None | Not a memory item, but it decides what B3 should preserve. The current selector does not measure diversity as intended; fixing it may help or hurt quality and needs its own A/B. Low urgency for memory, since the beam step replaces most Hellinger jumps after iteration 127. |
| B5 | Fix the pooling index (`repeat` to `repeat_interleave`). | None directly; it makes basins independent, which makes B1/B2 exact and allows caching the outputs of purged basins. | The checkpoints were presumably trained with the current index. Under test in inference-speed. |
| B6 | Keep fewer basins (`maxPSGsamples` 32 to 8 or 16). | Linear in S | Changes the Hellinger reference set and the model input. |
| B7 | Half precision (bf16/fp16 autocast) on GPU. | About 2x on every term | Small numeric drift; the argmax decoders are tolerant, the Hellinger near-ties are not. |
| B8 | Sparse heat-map: evaluate the decoder only on candidate pairs. The decoder score of pair (i, j) depends only on the embeddings of i and j, so any subset of pairs can be scored exactly with the released weights. For the greedy decode, rows can even be computed on demand (exact, O(N) memory at a time). | N^2 x 72 floats to k x N x 72 | Only matters after A1 and above N of a few thousand: one full heat-map at N = 1001 is 0.3 GB. For VRPTW the candidate set must respect time windows, not just distance. |

## 5. Tier C: ideas from the literature that need retraining

After Tiers A and B the picture at large N is: one solution's N^2 (cheap up to a few
thousand nodes), plus the per-solution, per-node feature rows of whatever history the
networks still see. The ideas below are ranked against that residual.

**C1. Let the history inform the networks through compact records (MARCO, MIStar,
MEMENTO).** The memory-augmented peers store a fixed-size record per visited solution and
retrieve the top-k similar ones. In COAgents the networks do not use old basins at all
(Section 4), so this would add a mechanism, not compress one: each purged basin is reduced
once to a pooled vector (or its best route's adjacency), and the active basin attends to
the k most similar records. Cost: S x w for the records plus A x N x w for the active
basin, the same footprint as B1/B2. It is the literature-backed way to give the move and
jump agents a view of earlier basins if the A/B shows that seeing only the active basin
loses quality, or if cross-basin context is wanted as a method improvement. Saving: none
beyond B1/B2; it avoids going back to S x N. Effort: medium, retraining of both models.
Risk: medium.

**C2. Top-k retrieval of basins for the jump selector (MIStar).** The Hellinger step
compares against the best route of every kept basin. Retrieving the k most similar or
most recent basins, with MIStar's adjacency-overlap similarity, bounds the reference set
and the candidate set. Saving: small after A2/A3. Effort: low. Risk: low to medium.

**C3. Encode only what changed (L2Seg, DRHG, recurrent state encoders).** Consecutive
solutions in a basin differ by one operator pass. The 6 raw node features are identical
across all solutions; only the 64-d positional part differs, and only on the touched
routes. A delta encoding (shared static node embedding + per-solution embedding of the
changed segments) shrinks the per-solution footprint from N rows to the size of the
change, and reuses embeddings between iterations. Saving: large at large N. Effort:
high (new input representation, retraining). Risk: medium to high; L2Seg reports it on
VRPTW but for a different architecture.

**C4. Sparse candidate-graph heat-map with matching training (DIFUSCO, UDC, LSSL,
UNiCS).** B8 with the loss also restricted to candidate edges, which removes N^2 from
training too. Saving: N/k on the output term. Effort: medium. Risk: low for CVRP,
medium for VRPTW (candidate definition under time windows is open, review Section 7).

**C5. Destroy-set output instead of a full heat-map (NDS, DRHG).** The beam step already
rebuilds only 3 routes, and `predictdistroy` exists but is unused. A jump that outputs
which customers to remove has output size O(N) and NDS reports +23% memory from 100 to
1000 customers. Saving: removes the N x N output. Effort: high. Risk: high, since the
jump agent is the source of the ablation gain in the paper.

**C6. Linear or clustered attention in the DACT encoder (SIL, GELD, SEAFormer).** After
A1 the encoder's N^2 for one solution is 64 MB per layer at N = 1001, so this only pays
off above roughly N = 5000. SEAFormer's polar clusters are the variant tested with time
windows. Saving: small until then. Effort: high. Risk: medium.

**C7. Size-independent solution encoding (NICO).** Not a memory idea, but the likely
real blocker at large N: the models are trained at N = 100 with cyclic positional
encodings, which NICO identifies as what prevents size transfer. Memory fixes make
N = 1000 runnable; they do not make the N = 100 checkpoints good there.

**Training memory.** A1/A2 do not carry over as they are, because the loss supervises all
S heat-maps. The same split does allow supervising a random subset of rows per history
sample (backbone on all, DACT + decoder + loss on r rows), which bounds the N^2 training
term by r instead of S. Mixed precision and activation checkpointing are the standard
additions. Unmeasured: the repo has no training code.

## 6. Ranking

Saving is for peak memory at N = 101 / at N = 1000, relative to stock.

| # | Idea | Saving (N = 101 / N = 1000) | Effort | Quality risk | Retrain |
|---|---|---|---|---|---|
| A1 | DACT + decoder on the used row | 5x on jump calls / over 30x | low (prototype exists) | none (verified) | no |
| A2 | Chunked Hellinger candidates | 4x / over 20x (1.1 GB measured at S = 100) | low (prototype exists) | none (verified) | no |
| A3 | Hellinger as matrix products | 17x host / removes about 32 GB | trivial | none beyond float ties | no |
| A4 | Return one heat-map | small / about 1 GB | trivial with A1 | none | no |
| B1 | Move model on active basin | 5x to 20x per iteration, similar on time | low | needs A/B (in progress) | no |
| B2 | Jump backbone on active basin | 3x to 6x on what A1 leaves | low | needs A/B | no |
| B5 | Pooling index fix | enables exact B1/B2 and caching | trivial | unknown, needs A/B | maybe |
| A5 | Chunk row-wise MLPs | 2x to 4x on the linear term | medium | none | no |
| B7 | Half precision on GPU | 2x | low | low | no |
| B3/B4 | Hellinger candidate set and inversion fix | candidates S to 40 | low | changes jump choice, needs A/B | no |
| B6 | Fewer basins | linear | trivial | medium | no |
| C1 | Compact history records for cross-basin context | none beyond B1/B2 | medium | medium | yes |
| C2 | Top-k basin retrieval in the jump selector | small after A2/A3 | low | low to medium | no |
| B8/C4 | Sparse heat-map | none / matters above N of a few thousand | medium | low (CVRP), medium (VRPTW) | no / yes |
| C3 | Delta encoding of solutions | large at large N | high | medium to high | yes |
| C5 | Destroy-set jump | removes N x N output | high | high | yes |
| C6 | Linear attention in DACT | only above N of about 5000 | high | medium | yes |

Suggested sequence:

1. A1 to A4 as one change to `predictJump`, `predictBeam` and `E2E_model_inference`.
   Exact, measured, and it removes the N^2-times-S terms that cause the blow-up.
2. Decide B1/B2 from the quality A/B. With them, both networks run on tens of solutions
   and N = 1000 fits in about 1 GB per call.
3. If the A/B shows that the networks need more than the active basin, add cross-basin
   context through compact records (C1), not by feeding whole old basins again.
4. Leave C3 to C6 until a run at N of 1000 or more shows what remains. Treat C7 as a
   separate question about solution quality at that size.

## 7. Overlap with the inference-speed work

- B1 (active-basin move model), B5 (pooling index) and caching of purged basins are being
  tested there (`scripts/profiling/ab_moves_input.py`, `check_block_independence.py` on
  branch `inference-speed/profiling`, not yet on `main`). This document only adds their
  memory effect.
- A1 to A4 touch `predictJump`, `predictBeam` and `E2E_model_inference`, which a
  heat-map cache would also touch. Because of the pooling index, cached heat-maps of old
  basins are not exact with the released weights, whereas A1/A2 are. The two changes
  should be made by one owner or in sequence.
- B4 (Hellinger inversion) is new and affects any speed work on the jump selector.

## 8. Reproducing the numbers

From the repo root, with the project environment:

```
python scripts/profiling/memory_probe.py trace --iters 1000 -d dataset/MVMoE_data -i instance_0 \
    --out trace.jsonl --save_jumps jumps/
python scripts/profiling/memory_probe.py check --samples jumps/ -d dataset/MVMoE_data -i instance_0
python scripts/profiling/memory_probe.py sweep --S 100 200 400 700 --N 101
python scripts/profiling/memory_probe.py sweep --variants moves jump jump_row jump_chunk --S 100 --N 201 401
python scripts/profiling/memory_probe.py sweep --variants moves jump_row jump_chunk --S 100 700 --N 1001
```

The trace takes about 7 minutes on CPU. Do not run the stock `jump` variant above
N = 401 on a 48 GB machine.
