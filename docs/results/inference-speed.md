# Inference speed: where the time goes and how to cut it

Scope: VRPTW-100, released checkpoints, method unchanged. Measured on an Apple M5 Pro,
CPU, one torch thread, machine under load (absolute times inflated; ratios are reliable).
No CUDA measurement yet. Scripts: `scripts/profiling/profile_inference.py`,
`check_block_independence.py`, `ab_moves_input.py`; GPU job: `scripts/fir/profile_inference.sbatch`.

## Where the time goes (5 instances x 1000 iterations, 1522 s)

| Stage | Share |
|---|---|
| Node + move network forward | 85.9% |
| Jump network forward | 10.3% |
| 19 low-level heuristics | 1.0% |
| embed_sample | 0.8% |
| history sample / PSG2 / update | 0.5% |
| ALNS warm start | 0.2% |
| Beam search | 0.1% |

The forward time grows linearly with the number of solutions K in the history
(about 50 ms at K<50, 430 ms at K 200-400). The active basin is about 5% of the input;
the other 95% are historical basins whose predictions are masked out afterwards.
The Python heuristics are not the bottleneck on CPU. On a GPU the split is probably closer
to even; one CUDA profile is needed before keeping that explanation in the paper.

## Measured speedups (16 instances, 1000 iterations, same seeds, no early stop)

| Variant | Mean gap | Wall per instance | Move net | Jump net |
|---|---|---|---|---|
| stock | 3.76% | 407 s | 353 s | 43 s |
| move network sees active basin only | 3.82% | 76 s | 25 s | 41 s |
| + jump network cached per basin | 3.82% | 30 s | 16 s | 6 s |
| pooling index fixed, full history | 3.48% | 392 s | 343 s | 37 s |
| pooling index fixed, active basin only | 3.48% | 75 s | 27 s | 39 s |
| + jump network cached per basin | 3.48% | 32 s | 18 s | 6 s |

- Paired gap difference to stock: active only +0.06 pp (se 0.40), fixed index -0.28 pp (se 0.35).
  Neither is distinguishable from zero at n=16; several hundred instances are needed to resolve 0.1-0.2 pp.
- The jump cache is exact: final costs identical on 16 of 16 instances with and without it.
- With the pooling index fixed, active-only is exact (identical costs 16 of 16).

## Findings that constrain what is exact

1. `simple_normalized_aggregation` (`model/layerMaskedBlockTransformer.py`) pools rows with
   `arange(K).repeat(l)` while rows are ordered solution by solution. Each solution's pooled
   vector therefore mixes rows of all solutions in the input. Consequence: the move network's
   output for the active basin depends on the other basins (differences up to ~1.0), so active-only
   input, caching and cross-instance batching are not output-identical with the released weights.
2. The jump network is basin-independent (difference 1.7e-5). In both jump checkpoints the
   attention parameters Q, K and Z.linear2 of all three transformer layers are ~6e-40, so its
   cross-solution attention is a plain basin mean.
3. The Hellinger selector inverts a uint8 array with `~` (254/255 instead of 0/1), so its
   score is dominated by a reference-free term.

## Options, ranked

Exact with the released weights:
1. Jump network: compute only new or changed basins and cache the rest (measured 41 s -> 6 s);
   reuse the heat-map when the beam fails (5 of 46 forwards are repeats).
2. Run several workers per GPU / CPU workers and report per-instance time. The 5.3 h figure is
   1000 x 19 s solved serially; the MVMoE baselines solve 32 instances in parallel on 32 cores.
3. Move network, dead-computation removal and layer-0 caching for historical basins:
   1.3-1.5x measured on the forward, about 2x estimated.
4. Python side: cache constant features in `embed_sample`, reuse `Solution`, cache
   `compute_neighbours`, keep the history on the device. About 5 ms per iteration; small on CPU,
   an estimated 15-25% on GPU.

Behaviour-changing (needs a larger A/B or retraining):
5. Move network on the active basin only: 5.4x per instance alone, about 13x with item 1.
6. Fix the pooling index and retrain: makes item 5 exact and enables simple batching and padding.

Not worth doing: fp16 (outputs move by 0.13-0.16), torch.compile (slower, K changes every call),
porting heuristics to C++/Numba (they are 1% of time), beam search tuning.

## Open

- CUDA profile on an H100 (job script ready).
- A/B of item 5 on several hundred instances.
- Whether the zeroed jump attention and the Hellinger inversion are intended.
