# Inference speed: where the time goes and how to cut it

Scope: VRPTW-100, released checkpoints, method unchanged. Measured on an Apple M5 Pro
(CPU, one torch thread, machine under load, so absolute times are inflated and ratios are
reliable) and on one Fir H100 node (Slurm job 10421760, 4 CPU cores). Scripts: `scripts/profiling/profile_inference.py`,
`check_block_independence.py`, `ab_moves_input.py`; GPU job: `scripts/fir/profile_inference.sbatch`.

## Where the time goes on an H100 (5 instances x 1000 iterations)

19.4 s per instance, which matches the paper's 19 s. On the GPU the networks are no longer
the main cost; the Python side is.

| Stage | Share | ms per call |
|---|---|---|
| Node + move network forward | 28.6% | 5.8 |
| embed_sample | 18.3% | 3.5 |
| 19 low-level heuristics | 17.8% | 3.6 |
| ALNS warm start | 5.5% | 1070 per instance |
| predictMove outside the forward (masks, PSG2, copies) | 7.4% | 1.5 |
| Host to device copies | 2.6% | |
| Jump network forward | 2.8% | 11.7 |
| Beam search | 2.4% | 12 |
| history sample / PSG2 / update | 4.2% | |

The GPU is busy for roughly a third of the wall time, so it is idle most of the time.
The same node's 4 CPU cores need 232 s per instance (network forwards 94%).

## Where the time goes on the Mac CPU (5 instances x 1000 iterations, 1522 s)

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
The Python heuristics are not the bottleneck on CPU. On the H100 they are, together with
`embed_sample` and the warm start, so the paper's limitations paragraph holds for GPU runs.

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
- Jump cache: final costs identical on 16 of 16 instances with and without it. It is not
  bit-identical in general, since cached heat-maps of old basins depend on the pooling index
  (see docs/ideas/memory-reduction.md, section 7).
- With the pooling index fixed, active-only gave identical costs on 16 of 16.
- All rows of this table were measured at commit 423641ae, before the heat-map row path of
  PR #12 reached main. The jump cache variant has since been removed from the A/B script,
  because that path already removes most of the jump cost.

## Move network on the active basin only: 1000-instance test (Fir H100 slices)

Setup: all 1000 VRPTW-100 instances (MVMoE_data), 2 seeds each, stock vs active, 1000 iterations,
no early stop, cuda on H100 1g.10gb slices with 4 cores (Slurm array 10430773, 4000 solves).
Code: branch inference-speed/active-basin-ab at 5d4a20b5 with the PR #12 head (b0d0b93c) merged,
i.e. main's search code before PR #16. Test fixed before running: non-inferiority
with a 0.15 pp margin, per-instance mean over seeds. Analysis: `scripts/profiling/ab_analyze.py`.

| | stock | active only |
|---|---|---|
| Mean gap to best known (array 10430773) | 3.704% | 3.654% |
| Wall per solve (timing rerun 10448006) | 31.9 s | 17.8 s (1.79x) |
| Move network per solve (timing rerun) | 17.6 s | 4.2 s (4.2x) |
| Jump network per solve (timing rerun) | 1.06 s | 1.06 s |
| Heuristics per solve (timing rerun) | 3.6 s | 3.6 s |

Timings come only from the rerun: in array 10430773 the jobs were sharded so that stock and active
never shared a GPU slice, so its times are not compared. The rerun (array
10448006: instances 0-199, 1 seed, current main with PR #16) runs both variants of each instance in
the same task on the same slice, in alternating order.

- Difference active - stock: -0.049 pp (se 0.032), two-sided 95% CI [-0.112, +0.013] pp.
  One-sided 95% upper bound +0.003 pp (t and bootstrap): non-inferior at the 0.15 pp margin.
  Same result with the 16 pilot instances (100-115) left out: -0.052 pp, upper bound +0.001 pp.
- The difference behaves like a new trajectory draw. The spread of active - stock (sd 1.45 pp) equals
  the spread between two stock seeds (1.46 pp). Active is worse by more than 1 pp on 12.9% of
  instances and better by more than 1 pp on 16.4%.
- From the best-cost trajectories of array 10430773: after 100, 250 and 500 stored solutions the
  differences are +0.012, -0.002 and -0.028 pp (se about 0.035).
- At equal wall time (stock stopped at active's time, both clocks from solve entry, timing rerun)
  active is 0.48 pp better (se 0.11). The 200-instance rerun is not powered for the gap test itself
  (diff +0.034 pp, se 0.100); the gap result above comes from the 1000-instance run.
- cuda runs are not repeatable with the same seed. Re-running stock with the same seed on 20
  instances (job 10430774) gave the same final cost on 3 of 20, with a gap difference sd of 1.32 pp.
  MPS behaves the same way. Pairing runs by seed therefore controls nothing on GPU; the instance is
  the unit of analysis.
- Jump timings are missing from this run: its A/B script still hooked the old jump function.

Adopted: since 2026-12-14 the solver feeds the move network the active basin by default
(`HyperHeuristic.activeBasinOnly`). `RunHH.py --full_history` restores the released behaviour.
With the same seed on CPU, the default reproduces the tested `active` variant exactly (3 of 3
instances, 300 iterations).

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

## Options, ranked for GPU runs

Exact with the released weights:
1. Several workers per GPU. The GPU is idle about two thirds of the time and a run needs about
   1.4 GB, so 4-8 processes per H100 should give close to that many times the throughput.
   The 5.3 h figure is 1000 x 19 s solved serially; the MVMoE baselines solve 32 instances in
   parallel on 32 CPU cores. Report per-instance time and worker count.
2. Python side, about 40% of GPU wall time: cache the constant customer features in
   `embed_sample` (3.5 ms -> about 0.3 ms per call), reuse one `Solution` instead of rebuilding
   it, cache `compute_neighbours` per instance, keep the history on the device. Estimated
   1.3-1.5x per instance on GPU.
3. Port the slow in-house operators (shift 10 ms, cross-exchange 14 ms, path relocation 8 ms,
   2-opt* 5 ms per call) to Numba with the same scan order. Estimated another 10-15% on GPU.
   Effort is high; worth it only after items 1 and 2.
4. Jump network: computing only new or changed basins and caching the rest took the jump net
   from 41 s to 6 s per instance on CPU, with final costs identical on 16 of 16 (measured at
   423641ae, before PR #12). Main now has the heat-map row path from PR #12 instead: on CPU,
   300 iterations of instance_0 spend 1.45 s in the jump net (backbone 0.91 s, rows 0.54 s)
   out of 19 s, so a per-basin cache is no longer a priority.
5. Move network, dead-computation removal and layer-0 caching for historical basins:
   1.3-1.5x measured on the CPU forward. On GPU the forward is 29%, so about 10% per instance.

Behaviour-changing (needs a larger A/B or retraining):
6. Move network on the active basin only: 5.4x per instance on CPU, about 13x with item 4.
   On GPU it removes most of the 29% forward share, so about 1.3x per instance.
7. Fix the pooling index and retrain: makes item 6 exact and allows padding and batching
   several instances into one forward.

On CPU-only machines the ranking is different: items 4 and 6 come first, item 2 matters little.

Not worth doing: fp16 (outputs move by 0.13-0.16), torch.compile (slower, K changes every call),
porting heuristics to C++/Numba (they are 1% of time), beam search tuning.

## Open

- Whether the zeroed jump attention and the Hellinger inversion are intended.
